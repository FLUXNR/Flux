import AppKit
import CoreMedia
import ScreenCaptureKit

/// Switches the pipeline's video source between the capture card and a window / display on this Mac
/// (ScreenCaptureKit). Main thread, except `isScreenActive` and `statsLine` (any queue).
final class SourceManager {
    /// What the pipeline lends us (closures so its private state stays private).
    struct Hooks {
        var stopCard: () -> Void                    // stop the AVCaptureSession (inputs kept for switching back)
        var startCard: () -> Void                   // re-select the capture card (restarts session + display clock)
        var screenClockStart: () -> Void            // reset the stream, run the display on the host clock
        var resetStream: () -> Void
        var video: (CMSampleBuffer) -> Void         // on the pipeline queue
        var audio: (CMSampleBuffer) -> Void         // any queue: recorder + instant replay
    }

    private var state: AppState?
    private var hooks: Hooks?
    private var videoQueue: DispatchQueue?
    private weak var displayView: DisplayView?
    let overlay = OverlayController()
    private let stats = CaptureStats()

    private struct Current {
        var kind: SourceKind
        var id: UInt32
        var bundleID: String
        var title: String
        var appName: String
        var pid: pid_t
        var label: String
        var frame: CGRect          // window: live bounds (CG coords, points); display: its bounds
        var crop: CGFloat          // points cut off the top (title bar)
    }
    private var current: Current?
    private var capture: WindowCapture?
    private var tracker: Timer?
    private var trackerFast = false
    private var retryTimer: Timer?
    private var pendingFrame: CGRect?
    private var pendingSince: Double = 0
    private var selecting = false
    private var overlayWanted: Bool?
    private var permissionPoll: Timer?
    private var permissionPollCount = 0
    private var observers: [NSObjectProtocol] = []

    private let lock = NSLock()
    private var _active = false
    private var _label = ""
    private var _size = ""
    /// True while a window/display is the source: the capture card's frames are ignored and its session stays stopped.
    var isScreenActive: Bool { lock.lock(); defer { lock.unlock() }; return _active }
    private func setActive(_ on: Bool) { lock.lock(); _active = on; lock.unlock() }
    private func setLabel(_ l: String, _ size: String) { lock.lock(); _label = l; _size = size; lock.unlock() }

    // MARK: Settings (UserDefaults)
    private let d = UserDefaults.standard
    /// Record the source app's audio into clips / instant replay (it is never played back: the app plays it itself).
    var captureAudio: Bool {
        get { d.object(forKey: "winAudio") as? Bool ?? true }
        set { d.set(newValue, forKey: "winAudio") }
    }
    /// Cap on the captured height in pixels (0 = native backing size). Default 2160.
    var maxHeight: Int {
        get { d.object(forKey: "winMaxHeight") as? Int ?? 2160 }
        set { d.set(max(0, newValue), forKey: "winMaxHeight") }
    }
    /// Overlay covers the whole display instead of just the source window.
    var overlayCoversDisplay: Bool {
        get { d.bool(forKey: "overlayCover") }
        set { d.set(newValue, forKey: "overlayCover") }
    }
    private func cropOverride(_ bundle: String) -> CGFloat? {
        (d.object(forKey: "winCrop." + bundle) as? Double).map { CGFloat($0) }
    }

    // MARK: Setup

    func attach(state: AppState, displayView: DisplayView, videoQueue: DispatchQueue, hooks: Hooks) {
        self.state = state
        self.displayView = displayView
        self.videoQueue = videoQueue
        self.hooks = hooks
        overlay.onExitRequest = { [weak self] in self?.setOverlay(false) }
        let ws = NSWorkspace.shared.notificationCenter
        observers.append(ws.addObserver(forName: NSWorkspace.didTerminateApplicationNotification, object: nil, queue: .main) { [weak self] n in
            guard let self, let app = n.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
            if let cur = self.current, cur.kind == .window, cur.pid == app.processIdentifier, self.capture != nil {
                self.sourceLost("quit")
            }
            if !(self.state?.windowSources.isEmpty ?? true) { self.refresh() }
        })
        observers.append(ws.addObserver(forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: .main) { [weak self] _ in
            guard let self, !(self.state?.windowSources.isEmpty ?? true) else { return }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { self.refresh() }     // give it time to open a window
        })
        observers.append(ws.addObserver(forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main) { [weak self] _ in
            self?.tick()                                                                   // overlay follows the game's focus at once
        })
        // Pick up last session's window/display source (only if permission is already there: never prompt at launch).
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in self?.restoreLastSource() }
    }

    // MARK: Listing

    /// Fills `state.windowSources` (main). `done` gets the raw content (nil on failure / no permission).
    func refresh(_ done: ((SCShareableContent?) -> Void)? = nil) {
        guard let state else { done?(nil); return }
        guard ScreenPermission.granted else {
            state.screenPermission = false
            state.windowSources = []
            done?(nil)
            return
        }
        state.screenPermission = true
        SCShareableContent.getExcludingDesktopWindows(true, onScreenWindowsOnly: false) { [weak self] content, error in
            DispatchQueue.main.async {
                guard let self, let state = self.state else { return }
                if let error {
                    vlog("sck: shareable content failed: \(error.localizedDescription)")
                    if ScreenPermission.isPermissionError(error) { state.screenPermission = false; state.windowSources = [] }
                    done?(nil)
                    return
                }
                guard let content else { done?(nil); return }
                var list = Self.infos(from: content)
                // Keep the selected source in the list (the top bar looks it up by id) even if it is offscreen right now.
                if let cur = self.current, !list.contains(where: { $0.id == cur.id }), let old = state.windowSources.first(where: { $0.id == cur.id }) {
                    list.append(old)
                }
                if list != state.windowSources { state.windowSources = list }
                done?(content)
            }
        }
    }

    private static func usable(_ w: SCWindow) -> Bool {
        guard let app = w.owningApplication else { return false }
        if app.processID == getpid() || app.bundleIdentifier == Bundle.main.bundleIdentifier { return false }   // never Flux itself
        guard w.windowLayer == 0, w.frame.width >= 200, w.frame.height >= 150 else { return false }
        let title = w.title ?? ""
        if RemotePlayCatalog.classify(bundleID: app.bundleIdentifier, appName: app.applicationName, title: title) != nil { return true }
        // Ordinary windows: on screen, titled, not a system UI process.
        return w.isOnScreen && !title.isEmpty && !RemotePlayCatalog.systemApps.contains(app.bundleIdentifier)
    }

    static func infos(from c: SCShareableContent) -> [WindowSourceInfo] {
        var remote: [(WindowSourceInfo, CGFloat)] = [], other: [(WindowSourceInfo, CGFloat)] = []
        for w in c.windows where usable(w) {
            guard let app = w.owningApplication else { continue }
            let title = w.title ?? ""
            let rp = RemotePlayCatalog.classify(bundleID: app.bundleIdentifier, appName: app.applicationName, title: title)
            let scale = ScreenGeometry.screen(containingCG: w.frame)?.backingScaleFactor ?? 2
            let info = WindowSourceInfo(id: w.windowID, title: title.isEmpty ? app.applicationName : title,
                                        appName: app.applicationName, bundleID: app.bundleIdentifier, kind: .window, remotePlay: rp,
                                        size: CGSize(width: (w.frame.width * scale).rounded(), height: (w.frame.height * scale).rounded()))
            let area = w.frame.width * w.frame.height
            if rp != nil { remote.append((info, area)) } else { other.append((info, area)) }
        }
        let displays = c.displays.map { dsp -> WindowSourceInfo in
            let name = ScreenGeometry.screen(forDisplay: dsp.displayID)?.localizedName ?? "Display \(dsp.displayID)"
            return WindowSourceInfo(id: dsp.displayID, title: name, appName: "Display", bundleID: "", kind: .display,
                                    remotePlay: nil, size: ScreenGeometry.pixelSize(display: dsp.displayID))
        }
        let r: [WindowSourceInfo] = remote.sorted { $0.1 > $1.1 }.map { $0.0 }
        let o: [WindowSourceInfo] = other.sorted { $0.1 > $1.1 }.map { $0.0 }
        return r + o + displays
    }

    /// Best window of an app: exact title, then on screen, then largest.
    private static func bestWindow(in c: SCShareableContent, bundle: String, title: String?) -> SCWindow? {
        let ws = c.windows.filter { $0.owningApplication?.bundleIdentifier == bundle && usable($0) }
        if let t = title, !t.isEmpty, let exact = ws.first(where: { $0.title == t }) { return exact }
        return ws.max { a, b in
            let ka = (a.isOnScreen ? 1e12 : 0) + Double(a.frame.width * a.frame.height)
            let kb = (b.isOnScreen ? 1e12 : 0) + Double(b.frame.width * b.frame.height)
            return ka < kb
        }
    }

    // MARK: Selecting

    /// Window or display by id (the UI passes `WindowSourceInfo.id`). Window IDs win if a display has the same number.
    func select(id: UInt32, preferDisplay: Bool = false) {
        let kindHint = state?.windowSources.first(where: { $0.id == id })?.kind
        withContent { [weak self] c in
            guard let self else { return }
            let wantDisplay = preferDisplay || (kindHint == .display && !c.windows.contains { $0.windowID == id && Self.usable($0) })
            if !wantDisplay, let w = c.windows.first(where: { $0.windowID == id }) { self.start(window: w, content: c) }
            else if let dsp = c.displays.first(where: { $0.displayID == id }) { self.start(display: dsp, content: c) }
            else { self.selectFailed("That window has closed. Refresh the list and pick again.") }
        }
    }

    private func withContent(_ body: @escaping (SCShareableContent) -> Void) {
        guard ensurePermission() else { return }
        selecting = true
        refresh { [weak self] c in
            guard let self else { return }
            guard let c else { self.selectFailed(ScreenPermission.granted ? "Couldn't list windows." : ScreenPermission.deniedMessage); return }
            body(c)
        }
    }

    private func selectFailed(_ msg: String) {
        selecting = false
        if overlayWanted == true { state?.overlayMode = overlay.isShown }
        overlayWanted = nil
        state?.statusMessage = msg
    }

    private func ensurePermission() -> Bool {
        if ScreenPermission.granted { state?.screenPermission = true; return true }
        requestPermission()
        return false
    }

    func requestPermission() {
        guard let state else { return }
        if ScreenPermission.granted { state.screenPermission = true; refresh(); return }
        let asked = d.bool(forKey: "screenPermissionAsked")
        d.set(true, forKey: "screenPermissionAsked")
        let ok = ScreenPermission.request()          // first time: system prompt; later: no prompt, returns false
        state.screenPermission = ok
        if ok { refresh(); return }
        if asked { ScreenPermission.openSettings() }  // already answered once: take them to the switch
        state.statusMessage = ScreenPermission.deniedMessage
        // Watch for the switch being turned on (newer macOS reports it without a relaunch; older ones need one).
        permissionPoll?.invalidate()
        permissionPollCount = 0
        permissionPoll = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] t in
            guard let self else { t.invalidate(); return }
            self.permissionPollCount += 1
            if ScreenPermission.granted {
                t.invalidate()
                self.state?.screenPermission = true
                self.state?.statusMessage = "Screen recording is on. Pick a window."
                self.refresh()
            } else if self.permissionPollCount > 120 { t.invalidate() }
        }
    }

    private func start(window w: SCWindow, content c: SCShareableContent) {
        guard let state else { return }
        let app = w.owningApplication
        let bundle = app?.bundleIdentifier ?? ""
        let title = w.title ?? ""
        let appName = app?.applicationName ?? "Window"
        let rp = RemotePlayCatalog.classify(bundleID: bundle, appName: appName, title: title)
        let frame = ScreenGeometry.windowBounds(w.windowID)?.frame ?? w.frame
        let crop = cropFor(bundle: bundle, appName: appName, frame: frame)
        let filter = SCContentFilter(desktopIndependentWindow: w)
        let pps = CGFloat(filter.pointPixelScale)
        let scale = pps > 0 ? pps : (ScreenGeometry.screen(containingCG: frame)?.backingScaleFactor ?? 2)
        let geo = windowGeometry(frame: frame, crop: crop, scale: scale)
        current = Current(kind: .window, id: w.windowID, bundleID: bundle, title: title, appName: appName,
                          pid: app?.processID ?? 0, label: rp ?? appName, frame: frame, crop: crop)
        state.sourceKind = .window
        state.selectedWindowID = w.windowID
        d.set("window", forKey: "lastSourceKind"); d.set(bundle, forKey: "lastSourceBundle"); d.set(title, forKey: "lastSourceTitle")
        begin(filter: filter, geometry: geo)
    }

    private func start(display dsp: SCDisplay, content c: SCShareableContent) {
        guard let state else { return }
        let mine = c.applications.filter { $0.processID == getpid() }      // excludes every Flux window, the overlay included
        let filter = SCContentFilter(display: dsp, excludingApplications: mine, exceptingWindows: [])
        let px = ScreenGeometry.pixelSize(display: dsp.displayID)
        let geo = displayGeometry(px: px, fps: ScreenGeometry.screen(forDisplay: dsp.displayID)?.maximumFramesPerSecond ?? 60)
        let name = ScreenGeometry.screen(forDisplay: dsp.displayID)?.localizedName ?? "Display \(dsp.displayID)"
        current = Current(kind: .display, id: dsp.displayID, bundleID: "", title: name, appName: "Display", pid: 0,
                          label: name, frame: dsp.frame, crop: 0)
        state.sourceKind = .display
        state.selectedWindowID = dsp.displayID
        d.set("display", forKey: "lastSourceKind"); d.set(Int(dsp.displayID), forKey: "lastSourceDisplay")
        begin(filter: filter, geometry: geo)
    }

    private func begin(filter: SCContentFilter, geometry geo: WindowCapture.Geometry) {
        guard let hooks, let vq = videoQueue, let cur = current else { return }
        stopRetry()
        capture?.stop(); capture = nil
        let wasActive = isScreenActive
        setActive(true)                       // from here the card's frames are dropped
        if !wasActive { hooks.stopCard() }
        hooks.screenClockStart()              // queued before the first SCK frame: display runs on the host clock
        let cap = WindowCapture(kind: cur.kind, videoQueue: vq, stats: stats, geometry: geo)
        cap.onVideo = hooks.video
        if captureAudio { cap.onAudio = hooks.audio }
        cap.onStopped = { [weak self, weak cap] reason in
            guard let self, let cap, cap === self.capture else { return }
            self.sourceLost(reason)
        }
        capture = cap
        setLabel(cur.label, "\(geo.width)×\(geo.height)")
        _ = stats.drain()
        cap.start(filter: filter, audio: captureAudio) { [weak self, weak cap] err in
            guard let self, let cap, cap === self.capture else { return }
            self.selecting = false
            if let err {
                vlog("sck: start failed: \((err as NSError).domain) \((err as NSError).code) \(err.localizedDescription)")
                let perm = ScreenPermission.isPermissionError(err)
                if perm { self.state?.screenPermission = false }
                let msg = perm ? ScreenPermission.deniedMessage : "Couldn't capture \(cur.label): \(err.localizedDescription)"
                self.overlayWanted = nil
                self.selectCaptureCard()
                self.state?.statusMessage = msg
                return
            }
            Log.event("source: \(cur.kind == .window ? "window" : "display") \(cur.label) [\(cur.bundleID)] \(geo.width)x\(geo.height) ≤\(geo.fps) fps crop \(Int(cur.crop)) pt")
            self.state?.statusMessage = "Playing \(cur.label) · \(geo.width)×\(geo.height)"
            self.startTracker()
            if let want = self.overlayWanted { self.overlayWanted = nil; self.setOverlay(want) }
        }
    }

    func selectCaptureCard() {
        guard let state else { return }
        selecting = false; overlayWanted = nil
        stopRetry(); stopTracker()
        if overlay.isShown || state.overlayMode { setOverlay(false) }
        let was = isScreenActive
        capture?.stop(); capture = nil
        current = nil
        setActive(false)
        setLabel("", "")
        state.sourceKind = .captureCard
        state.selectedWindowID = nil
        d.set("card", forKey: "lastSourceKind")
        if was { hooks?.startCard() }
    }

    private func restoreLastSource() {
        guard let state, state.sourceKind == .captureCard, !isScreenActive, ScreenPermission.granted else { return }
        switch d.string(forKey: "lastSourceKind") {
        case "window":
            guard let bundle = d.string(forKey: "lastSourceBundle"), !bundle.isEmpty else { return }
            let title = d.string(forKey: "lastSourceTitle")
            refresh { [weak self] c in
                guard let self, let c, let w = Self.bestWindow(in: c, bundle: bundle, title: title) else { return }
                vlog("source: restoring last window \(bundle) '\(w.title ?? "")'")
                self.start(window: w, content: c)
            }
        case "display":
            let id = UInt32(d.integer(forKey: "lastSourceDisplay"))
            refresh { [weak self] c in
                guard let self, let c, let dsp = c.displays.first(where: { $0.displayID == id }) else { return }
                self.start(display: dsp, content: c)
            }
        default: break
        }
    }

    // MARK: Geometry

    private func cropFor(bundle: String, appName: String, frame: CGRect) -> CGFloat {
        if ScreenGeometry.isFullScreen(frame) { return 0 }
        if let o = cropOverride(bundle), o >= 0 { return o }
        return RemotePlayCatalog.defaultTitleBar(bundleID: bundle, appName: appName)
    }

    private static func even(_ v: CGFloat) -> Int { max(2, Int(v.rounded()) & ~1) }

    private func windowGeometry(frame: CGRect, crop: CGFloat, scale: CGFloat) -> WindowCapture.Geometry {
        let c = max(0, min(crop, frame.height - 100))
        let src = CGRect(x: 0, y: c, width: frame.width, height: frame.height - c)
        var w = src.width * scale, h = src.height * scale
        let cap = CGFloat(maxHeight)
        if cap > 0 && h > cap { w *= cap / h; h = cap }
        return .init(sourceRect: src, width: Self.even(w), height: Self.even(h), fps: ScreenGeometry.refreshRate(forCG: frame))
    }

    private func displayGeometry(px: CGSize, fps: Int) -> WindowCapture.Geometry {
        var w = px.width, h = px.height
        let cap = CGFloat(maxHeight)
        if cap > 0 && h > cap { w *= cap / h; h = cap }
        return .init(sourceRect: nil, width: Self.even(w), height: Self.even(h), fps: max(30, min(120, fps)))
    }

    // MARK: Tracking (resize, move, close, overlay placement)

    private func startTracker() {
        let fast = overlay.isShown
        if tracker != nil && trackerFast == fast { return }
        tracker?.invalidate()
        trackerFast = fast
        let t = Timer(timeInterval: fast ? 0.1 : 0.3, repeats: true) { [weak self] _ in self?.tick() }
        t.tolerance = fast ? 0.01 : 0.05
        RunLoop.main.add(t, forMode: .common)
        tracker = t
    }

    private func stopTracker() { tracker?.invalidate(); tracker = nil; pendingFrame = nil }

    private func tick() {
        guard var cur = current, let cap = capture else { return }
        let now = CACurrentMediaTime()
        switch cur.kind {
        case .window:
            guard let b = ScreenGeometry.windowBounds(cur.id) else { sourceLost("closed"); return }
            let sizeChanged = abs(b.frame.width - cur.frame.width) > 1 || abs(b.frame.height - cur.frame.height) > 1
                || ScreenGeometry.refreshRate(forCG: b.frame) != cap.geometry.fps
            if sizeChanged {
                if pendingFrame != b.frame { pendingFrame = b.frame; pendingSince = now }
                else if now - pendingSince > 0.35 { pendingFrame = nil; reconfigure(window: b.frame) }
            } else {
                pendingFrame = nil
                if b.frame.origin != cur.frame.origin { cur.frame.origin = b.frame.origin; current = cur }
            }
            placeOverlay(onScreen: b.onScreen)
        case .display:
            guard CGDisplayIsOnline(cur.id) != 0, ScreenGeometry.screen(forDisplay: cur.id) != nil else { sourceLost("disconnected"); return }
            let px = ScreenGeometry.pixelSize(display: cur.id)
            let g = displayGeometry(px: px, fps: ScreenGeometry.screen(forDisplay: cur.id)?.maximumFramesPerSecond ?? 60)
            if g != cap.geometry {
                cap.update(g) { [weak self] err in
                    if let err { self?.restartCurrent(err) } else { self?.hooks?.resetStream() }
                }
                setLabel(cur.label, "\(g.width)×\(g.height)")
            }
            placeOverlay(onScreen: true)
        default: break
        }
    }

    private func reconfigure(window f: CGRect) {
        guard var cur = current, let cap = capture else { return }
        let crop = cropFor(bundle: cur.bundleID, appName: cur.appName, frame: f)
        let scale = ScreenGeometry.screen(containingCG: f)?.backingScaleFactor ?? 2
        let g = windowGeometry(frame: f, crop: crop, scale: scale)
        cur.frame = f; cur.crop = crop
        current = cur
        setLabel(cur.label, "\(g.width)×\(g.height)")
        guard g != cap.geometry else { return }
        cap.update(g) { [weak self] err in
            guard let self else { return }
            if let err { self.restartCurrent(err); return }
            self.hooks?.resetStream()              // new frame size: drop the old pair / pools
            vlog("source: window resized → \(g.width)x\(g.height) crop \(Int(crop)) pt")
        }
    }

    /// updateConfiguration failed: start the same source again from scratch.
    private func restartCurrent(_ err: Error) {
        guard let cur = current else { return }
        vlog("sck: reconfigure failed (\(err.localizedDescription)) — restarting capture")
        refresh { [weak self] c in
            guard let self, let c, self.current?.id == cur.id else { return }
            if cur.kind == .window, let w = c.windows.first(where: { $0.windowID == cur.id }) { self.start(window: w, content: c) }
            else if cur.kind == .display, let dsp = c.displays.first(where: { $0.displayID == cur.id }) { self.start(display: dsp, content: c) }
            else { self.sourceLost("closed") }
        }
    }

    // MARK: Lost source: window closed, app quit, display unplugged, stream stopped by the system

    private func sourceLost(_ reason: String) {
        guard let cur = current else { return }
        capture?.stop(); capture = nil
        stopTracker()
        if overlay.isShown { setOverlay(false) }
        if reason == "permission" {
            state?.screenPermission = false
            selectCaptureCard()
            state?.statusMessage = ScreenPermission.deniedMessage
            return
        }
        let what: String
        switch reason {
        case "quit": what = "\(cur.label) quit"
        case "closed": what = "\(cur.label) window closed"
        case "disconnected": what = "\(cur.label) disconnected"
        default: what = "\(cur.label) stopped (\(reason))"
        }
        Log.event("source lost: \(what)")
        state?.statusMessage = "\(what). Flux will reconnect when it's back."
        startRetry()
    }

    private func startRetry() {
        retryTimer?.invalidate()
        retryTimer = Timer.scheduledTimer(withTimeInterval: 1.5, repeats: true) { [weak self] _ in self?.retry() }
    }

    private func stopRetry() { retryTimer?.invalidate(); retryTimer = nil }

    private func retry() {
        guard let cur = current, capture == nil, isScreenActive else { stopRetry(); return }
        refresh { [weak self] c in
            guard let self, let c, self.capture == nil, let now = self.current, now.id == cur.id || now.bundleID == cur.bundleID else { return }
            switch cur.kind {
            case .window:
                if let w = Self.bestWindow(in: c, bundle: cur.bundleID, title: cur.title), w.isOnScreen || w.windowID == cur.id {
                    vlog("source: \(cur.label) is back (window \(w.windowID))")
                    self.start(window: w, content: c)
                }
            case .display:
                if let dsp = c.displays.first(where: { $0.displayID == cur.id }) { self.start(display: dsp, content: c) }
            default: break
            }
        }
    }

    // MARK: Overlay

    func setOverlay(_ on: Bool) {
        guard let state else { return }
        if selecting {                                   // UI calls select…() then setOverlayMode() back to back
            overlayWanted = on
            state.overlayMode = on
            if !on && overlay.isShown { overlay.hide(); startTracker() }
            return
        }
        if on {
            guard isScreenActive, let cur = current, capture != nil, let v = displayView else {
                state.overlayMode = false
                state.statusMessage = "Overlay works with a window or display. Pick one first."
                return
            }
            overlay.show(view: v, level: (overlayCoversDisplay || cur.kind == .display) ? .screenSaver : .floating)
            state.overlayMode = true
            startTracker()
            tick()
            if cur.kind == .window, cur.pid > 0, let app = NSRunningApplication(processIdentifier: cur.pid) {
                app.activate()                           // keyboard / controller go back to the remote play app
            } else {
                NSApp.deactivate()
            }
            state.statusMessage = "Overlay on. Press ⌥⌘F or click Flux in the Dock to leave it."
        } else {
            overlay.hide()
            state.overlayMode = false
            if current != nil { startTracker() }
        }
    }

    func setOverlayCoversDisplay(_ on: Bool) {
        overlayCoversDisplay = on
        if overlay.isShown { setOverlay(false); setOverlay(true) }
    }

    private func placeOverlay(onScreen: Bool) {
        guard overlay.isShown, let cur = current else { return }
        var rect: CGRect
        var visible = onScreen
        if cur.kind == .display {
            rect = ScreenGeometry.screen(forDisplay: cur.id)?.frame ?? .zero
        } else {
            let content = CGRect(x: cur.frame.minX, y: cur.frame.minY + cur.crop, width: cur.frame.width, height: cur.frame.height - cur.crop)
            rect = ScreenGeometry.cocoa(fromCG: content)
            if overlayCoversDisplay, let s = ScreenGeometry.screen(containingCG: cur.frame) { rect = s.frame }
            // Only cover the game while it is in front (or Flux is); otherwise other apps' windows stay visible.
            let front = NSWorkspace.shared.frontmostApplication?.processIdentifier
            visible = visible && (front == cur.pid || front == getpid())
        }
        overlay.place(rect, visible: visible && rect.width > 1)
    }

    // MARK: Stats (pipeline queue)

    /// One stats line; nil when the card is the source. `presentDelayMs` = the display delay (capture→present for
    /// frame-gen modes), -1 in Direct mode (then capture→present ≈ arrival + one draw).
    func statsLine(arrivalMs: Double, presentDelayMs: Double) -> String? {
        lock.lock(); let active = _active, label = _label, size = _size; lock.unlock()
        guard active else { return nil }
        let s = stats.drain()
        let c2p: String
        if presentDelayMs >= 0 { c2p = String(format: "%.0f ms", presentDelayMs) }
        else if arrivalMs >= 0 { c2p = String(format: "%.0f ms + draw", arrivalMs) }
        else { c2p = "-" }
        return String(format: "src %@ %@  sck %.1f fps (idle %d blank %d other %d)  sck→queue %.1f/%.1f ms  capture→present %@",
                      label, size, s.fps, s.idle, s.blank, s.other, s.latencyMs, s.latencyMaxMs, c2p)
    }
}

// MARK: - Pipeline API for the UI

extension Pipeline {
    /// Fills `state.windowSources` on main (needs Screen Recording; sets `state.screenPermission`).
    func refreshWindowSources() { sources.refresh() }
    /// Window (CGWindowID) or display (CGDirectDisplayID) from `state.windowSources`.
    func selectWindowSource(_ id: UInt32) { closeVideoFile(); sources.select(id: id) }
    func selectCaptureCard() { closeVideoFile(); sources.selectCaptureCard() }
    func setOverlayMode(_ on: Bool) { sources.setOverlay(on) }
    func requestScreenPermission() { sources.requestPermission() }
    /// Overlay covers the whole display instead of the window.
    func setOverlayCoversDisplay(_ on: Bool) { sources.setOverlayCoversDisplay(on) }
}
