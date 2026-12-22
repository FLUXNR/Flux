import AppKit
import Carbon.HIToolbox

/// Borderless, click-through panel that never takes focus: the remote play app underneath keeps the keyboard and
/// controller. Never key, never main, never activates Flux.
final class OverlayPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

/// Moves the DisplayView into an OverlayPanel placed exactly over the source window, or over its whole display, and hides
/// the main window meanwhile. hide() puts the view back where it was. Main thread only.
final class OverlayController {
    var onExitRequest: (() -> Void)?
    private(set) var isShown = false

    private var panel: OverlayPanel?
    private weak var view: NSView?
    private weak var homeSuperview: NSView?
    private var homeFrame = NSRect.zero
    private var homeMask: NSView.AutoresizingMask = []
    private weak var mainWindow: NSWindow?
    private var hotKey: GlobalHotKey?
    private var healTimer: Timer?
    private var lastRect = CGRect.null

    /// Non-opaque by default so macOS doesn't count the source window as covered: an "occluded" window gets throttled
    /// (Chrome/Edge/Electron stop painting it, App Nap kicks in) and the capture would freeze. Set the "overlayOpaque"
    /// default to true to trade that safety for cheaper compositing.
    private var opaque: Bool { UserDefaults.standard.bool(forKey: "overlayOpaque") }

    private func makePanel() -> OverlayPanel {
        let p = OverlayPanel(contentRect: NSRect(x: 0, y: 0, width: 640, height: 360),
                             styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        p.isFloatingPanel = true
        p.hidesOnDeactivate = false                 // Flux is never the active app while the overlay is up
        p.ignoresMouseEvents = true                 // clicks and scrolls go straight through to the game
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        p.hasShadow = false
        p.isReleasedWhenClosed = false
        p.animationBehavior = .none
        p.sharingType = .none                       // keep it out of screen capture (the SCK filters exclude Flux too)
        p.isMovable = false
        p.title = "Flux Overlay"
        let content = NSView(frame: p.contentLayoutRect)
        content.wantsLayer = true
        content.layer?.backgroundColor = NSColor.clear.cgColor
        content.autoresizingMask = [.width, .height]
        p.contentView = content
        return p
    }

    func show(view: NSView, level: NSWindow.Level) {
        let p = panel ?? makePanel()
        panel = p
        p.level = level
        p.isOpaque = opaque
        p.backgroundColor = opaque ? .black : .clear
        guard !isShown else { return }
        isShown = true
        self.view = view
        mainWindow = view.window
        grab()
        mainWindow?.orderOut(nil)
        hotKey = GlobalHotKey(keyCode: UInt32(kVK_ANSI_F), modifiers: UInt32(cmdKey | optionKey)) { [weak self] in
            self?.onExitRequest?()
        }
        if hotKey == nil { vlog("overlay: couldn't register ⌥⌘F (taken by another app?) — use the Dock icon or overlay=0") }
        // SwiftUI may re-insert the represented DisplayView into its own hierarchy (e.g. if ContentView rebuilds it);
        // take it back if that happens.
        healTimer?.invalidate()
        healTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let self, self.isShown, let v = self.view, let c = self.panel?.contentView, v.superview !== c else { return }
            vlog("overlay: display view was moved back into the main window — taking it again")
            self.grab()
        }
        vlog("overlay: on (level \(level.rawValue), opaque \(opaque))")
    }

    private func grab() {
        guard let v = view, let c = panel?.contentView else { return }
        if let sv = v.superview, sv !== c { homeSuperview = sv; homeFrame = v.frame; homeMask = v.autoresizingMask }
        v.removeFromSuperview()
        v.frame = c.bounds
        v.autoresizingMask = [.width, .height]
        c.addSubview(v)
        v.needsLayout = true
    }

    /// `rect` in Cocoa screen coordinates. Hidden (ordered out) when `visible` is false.
    func place(_ rect: CGRect, visible: Bool) {
        guard isShown, let p = panel else { return }
        guard visible else {
            if p.isVisible { p.orderOut(nil) }
            return
        }
        let r = rect.integral
        if r != lastRect {
            p.setFrame(r, display: true)
            lastRect = r
        }
        if !p.isVisible { p.orderFrontRegardless() }
    }

    func hide() {
        guard isShown else { return }
        isShown = false
        healTimer?.invalidate(); healTimer = nil
        hotKey = nil
        panel?.orderOut(nil)
        lastRect = .null
        if let v = view {
            v.removeFromSuperview()
            if let home = homeSuperview {
                v.frame = homeFrame.width > 0 ? homeFrame : home.bounds
                v.autoresizingMask = homeMask
                home.addSubview(v)
                v.needsLayout = true
            }
        }
        mainWindow?.makeKeyAndOrderFront(nil)
        NSApp.activate()
        vlog("overlay: off")
    }
}

/// System-wide hot key through Carbon's RegisterEventHotKey: works while Flux is in the background and, unlike an
/// NSEvent global key monitor, needs no Accessibility / Input Monitoring permission. (macOS 15+ refuses hot keys whose
/// only modifiers are ⌥ or ⌥⇧; ⌥⌘ is fine.) Lives while the overlay is up.
final class GlobalHotKey {
    private var ref: EventHotKeyRef?
    private var handler: EventHandlerRef?
    private let action: () -> Void

    init?(keyCode: UInt32, modifiers: UInt32, action: @escaping () -> Void) {
        self.action = action
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let me = Unmanaged.passUnretained(self).toOpaque()
        let st = InstallEventHandler(GetApplicationEventTarget(), { (_: EventHandlerCallRef?, _: EventRef?, user: UnsafeMutableRawPointer?) -> OSStatus in
            guard let user else { return OSStatus(eventNotHandledErr) }
            let hk = Unmanaged<GlobalHotKey>.fromOpaque(user).takeUnretainedValue()
            DispatchQueue.main.async { hk.action() }
            return noErr
        }, 1, &spec, me, &handler)
        guard st == noErr else { return nil }
        let id = EventHotKeyID(signature: OSType(0x464C_5558), id: 1)      // 'FLUX'
        let r = RegisterEventHotKey(keyCode, modifiers, id, GetApplicationEventTarget(), 0, &ref)
        guard r == noErr else {
            if let h = handler { RemoveEventHandler(h); handler = nil }
            return nil
        }
    }

    deinit {
        if let ref { UnregisterEventHotKey(ref) }
        if let handler { RemoveEventHandler(handler) }
    }
}
