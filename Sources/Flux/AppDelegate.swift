import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    var window: NSWindow!
    let state = AppState()
    var pipeline: Pipeline!
    private var hideTimer: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        if let icon = Branding.appIcon { NSApp.applicationIconImage = icon }
        vlog("didFinishLaunching")
        buildMenu()

        let displayView = DisplayView(frame: NSRect(x: 0, y: 0, width: 1280, height: 720))
        vlog("display view made")
        pipeline = Pipeline(state: state, displayView: displayView)

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 760),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.title = Branding.name
        window.titlebarAppearsTransparent = true
        window.backgroundColor = .black
        window.collectionBehavior = [.fullScreenPrimary]
        window.acceptsMouseMovedEvents = true
        window.delegate = self
        window.contentView = NSHostingView(rootView: ContentView(state: state, pipeline: pipeline, displayView: displayView))
        vlog("hosting view set")
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        installEventMonitors()
        observeFullScreen()
        vlog("starting pipeline")
        pipeline.start()
        vlog("pipeline started")
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    /// Clicking Flux in the Dock while the overlay is up brings the normal window back.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if state.overlayMode { pipeline.setOverlayMode(false); return false }
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        Log.event("terminate")
        pipeline?.recorder.finishBlocking(timeout: 3)     // finish the file so a running recording stays playable
        pipeline?.stop()
    }

    // MARK: Keyboard shortcuts and auto-hiding controls

    private func installEventMonitors() {
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            if self.state.zoneEditor.editing { return event }
            if self.window.firstResponder is NSText { return event }          // typing in a text field (source search)
            if event.keyCode == 53, SourcePickerModel.shared.shown { SourcePickerModel.shared.close(); return nil }
            if event.modifierFlags.intersection([.command, .control, .option]).isEmpty,
               let key = event.charactersIgnoringModifiers?.lowercased() {
                switch key {
                case "h": self.state.showControls.toggle(); return nil
                case "s": self.state.showStats.toggle(); return nil
                case "f": self.window.toggleFullScreen(nil); return nil
                case "g": self.pipeline.cycleFrameGen(); return nil
                case "a": self.pipeline.cycleScaling(); return nil
                case "c": self.pipeline.setCleanView(!self.state.cleanView); return nil
                case "r": self.pipeline.toggleRecording(); return nil
                case "p": self.pipeline.takeScreenshot(); return nil
                case "b": self.pipeline.saveReplay(); return nil
                case "?", "/": self.state.showHelp.toggle(); return nil
                case ",": self.state.showSettings.toggle(); return nil
                default: break
                }
            }
            if event.keyCode == 53, self.state.overlayMode {                            // Esc leaves the window overlay
                self.pipeline.setOverlayMode(false); return nil
            }
            if event.keyCode == 53, self.state.showHelp || self.state.showSettings {   // Esc closes overlays first
                self.state.showHelp = false; self.state.showSettings = false; return nil
            }
            if event.keyCode == 53, self.window.styleMask.contains(.fullScreen) {   // Esc leaves full screen
                self.window.toggleFullScreen(nil); return nil
            }
            return event
        }
        NSEvent.addLocalMonitorForEvents(matching: [.mouseMoved, .leftMouseDown, .leftMouseDragged]) { [weak self] event in
            self?.pokeControls()
            return event
        }
        pokeControls()
    }

    private var isFullScreen: Bool { window?.styleMask.contains(.fullScreen) ?? false }

    /// Windowed: controls show on any mouse movement and hide after a few idle seconds.
    /// Full screen: controls stay hidden and slide in only while the pointer is near the top edge.
    private func pokeControls() {
        hideTimer?.invalidate()
        if state.zoneEditor.editing { if state.showControls { state.showControls = false }; return }
        guard let w = window, let content = w.contentView else { return }
        let p = content.convert(w.mouseLocationOutsideOfEventStream, from: nil)
        let fromTop = content.bounds.height - p.y
        let overBar = fromTop < 130 && content.bounds.contains(p)
        let overPanel = state.showSettings && p.x > content.bounds.width - 360 && fromTop < content.bounds.height

        if isFullScreen {
            // The hover poller owns the bar in full screen; here we only manage the cursor.
            if hoverTimer == nil || !(hoverTimer!.isValid) { startHoverPolling() }
            if !(overBar || overPanel) { scheduleCursorHide() }
            return
        }

        if !state.showControls { state.showControls = true }
        hideTimer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: false) { [weak self] _ in
            guard let self else { return }
            let q = content.convert(w.mouseLocationOutsideOfEventStream, from: nil)
            let stillOver = (content.bounds.height - q.y < 130 && content.bounds.contains(q)) || self.state.showSettings
            if stillOver { self.pokeControls(); return }
            self.state.showControls = false
        }
    }

    private var cursorTimer: Timer?
    private func scheduleCursorHide() {
        cursorTimer?.invalidate()
        cursorTimer = Timer.scheduledTimer(withTimeInterval: 1.5, repeats: false) { [weak self] _ in
            guard let self, self.isFullScreen, !self.state.showControls else { return }
            NSCursor.setHiddenUntilMouseMoves(true)
        }
    }

    /// In full screen keep macOS's menu bar and Dock out of the way so our bar owns the top edge.
    func window(_ window: NSWindow, willUseFullScreenPresentationOptions proposedOptions: NSApplication.PresentationOptions = []) -> NSApplication.PresentationOptions {
        [.fullScreen, .hideDock, .hideMenuBar]
    }

    /// Full screen: poll the pointer (works even while it's hidden or events go elsewhere) and slide the bar in
    /// whenever it's near the top edge.
    private var hoverTimer: Timer?
    private var awayTicks = 0
    private func startHoverPolling() {
        hoverTimer?.invalidate()
        defer { hoverTimer?.tolerance = 0.03 }        // let macOS coalesce the wakeups
        hoverTimer = Timer.scheduledTimer(withTimeInterval: 0.06, repeats: true) { [weak self] _ in
            guard let self, self.isFullScreen, let screen = self.window.screen else { return }
            if self.state.zoneEditor.editing { return }
            let m = NSEvent.mouseLocation
            let fromTop = screen.frame.maxY - m.y
            let overPanel = self.state.showSettings && m.x > screen.frame.maxX - 380
            let near = fromTop < 110 || overPanel || self.state.showHelp
            if near {
                awayTicks = 0
                if !self.state.showControls { self.state.showControls = true }
            } else if self.state.showControls {
                awayTicks += 1
                if awayTicks > 12 {          // ~0.7 s grace
                    self.state.showControls = false
                    if self.state.showSettings && !overPanel { self.state.showSettings = false }
                    awayTicks = 0
                }
            }
        }
    }

    private func observeFullScreen() {
        NotificationCenter.default.addObserver(forName: NSWindow.didEnterFullScreenNotification, object: window, queue: .main) { [weak self] _ in
            guard let self else { return }
            self.state.showSettings = false
            self.state.showControls = false
            self.scheduleCursorHide()
            self.startHoverPolling()
        }
        NotificationCenter.default.addObserver(forName: NSWindow.didExitFullScreenNotification, object: window, queue: .main) { [weak self] _ in
            self?.cursorTimer?.invalidate()
            self?.hoverTimer?.invalidate()
            self?.pokeControls()
        }
    }

    private func buildMenu() {
        let main = NSMenu()

        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About Flux", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide Flux", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(withTitle: "Quit Flux", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        main.addItem(appItem)

        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "View")
        let fs = NSMenuItem(title: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        fs.keyEquivalentModifierMask = [.command, .control]
        viewMenu.addItem(fs)
        viewItem.submenu = viewMenu
        main.addItem(viewItem)

        NSApp.mainMenu = main
    }
}
