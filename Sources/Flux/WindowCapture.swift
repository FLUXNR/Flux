import AppKit
import CoreMedia
import CoreVideo
import ScreenCaptureKit

// MARK: - Source types

enum SourceKind: Equatable { case captureCard, window, display, file }

struct WindowSourceInfo: Identifiable, Equatable {
    let id: UInt32            // CGWindowID (or CGDirectDisplayID for displays)
    let title: String          // window title or display name
    let appName: String
    let bundleID: String
    let kind: SourceKind       // .window or .display
    let remotePlay: String?    // e.g. "PS Remote Play", "chiaki-ng", "Moonlight", "Xbox (browser)", "Greenlight", "Steam Link"; nil for other windows
    let size: CGSize           // pixels
}

// MARK: - Known remote play / streaming apps

enum RemotePlayCatalog {
    struct App {
        let label: String
        let bundleIDs: [String]
        let nameHints: [String]       // lower-case substrings of the app name (fallback when the bundle ID differs)
        let titleBar: CGFloat         // points to crop off the top when the window is not full screen
    }

    /// Steam Link, GeForce NOW and Parsec bundle IDs are best-known values; the name hints catch them if an ID is wrong.
    static let apps: [App] = [
        App(label: "PS Remote Play", bundleIDs: ["com.playstation.RemotePlay"], nameHints: ["ps remote play", "ps4 remote play", "remoteplay"], titleBar: 28),
        App(label: "chiaki-ng", bundleIDs: ["org.streetpea.chiaking", "com.metallic.chiaki"], nameHints: ["chiaki"], titleBar: 28),
        App(label: "Moonlight", bundleIDs: ["com.moonlight-stream.Moonlight"], nameHints: ["moonlight"], titleBar: 28),
        App(label: "Greenlight", bundleIDs: ["com.unknownskl.greenlight"], nameHints: ["greenlight"], titleBar: 0),   // frameless Electron window
        App(label: "Steam Link", bundleIDs: ["com.valvesoftware.SteamLink"], nameHints: ["steam link"], titleBar: 28),
        App(label: "GeForce NOW", bundleIDs: ["com.nvidia.gfnpc.mall"], nameHints: ["geforcenow", "geforce now"], titleBar: 0),
        App(label: "Parsec", bundleIDs: ["tv.parsec.www"], nameHints: ["parsec"], titleBar: 28),
        App(label: "OneCast (Xbox)", bundleIDs: [], nameHints: ["onecast"], titleBar: 28),
    ]

    static let browsers: Set<String> = [
        "com.apple.Safari", "com.apple.SafariTechnologyPreview", "com.google.Chrome", "com.google.Chrome.beta",
        "com.google.Chrome.canary", "org.chromium.Chromium", "com.microsoft.edgemac", "com.microsoft.edgemac.Beta",
        "com.microsoft.edgemac.Dev", "org.mozilla.firefox", "company.thebrowser.Browser", "com.brave.Browser",
        "com.operasoftware.Opera", "com.vivaldi.Vivaldi",
    ]

    /// System processes whose windows are never a sensible source.
    static let systemApps: Set<String> = [
        "com.apple.dock", "com.apple.controlcenter", "com.apple.notificationcenterui", "com.apple.systemuiserver",
        "com.apple.WindowManager", "com.apple.Spotlight", "com.apple.loginwindow", "com.apple.screencaptureui",
        "com.apple.wallpaper.agent", "com.apple.TextInputMenuAgent",
    ]

    static func app(bundleID: String, appName: String) -> App? {
        let n = appName.lowercased()
        return apps.first { $0.bundleIDs.contains(bundleID) } ?? apps.first { a in a.nameHints.contains { n.contains($0) } }
    }

    /// Label for the UI, or nil for an ordinary window.
    static func classify(bundleID: String, appName: String, title: String) -> String? {
        if let a = app(bundleID: bundleID, appName: appName) { return a.label }
        guard browsers.contains(bundleID) else { return nil }
        let t = title.lowercased()
        // xbox.com/play: "Xbox Cloud Gaming (Beta) on Xbox.com", remote play from a console: "… | Xbox" / "Remote Play".
        if t.contains("xbox") { return "Xbox (browser)" }
        if t.contains("geforce now") { return "GeForce NOW (browser)" }
        return nil
    }

    /// Points to crop off the top of a windowed (not full-screen) source.
    static func defaultTitleBar(bundleID: String, appName: String) -> CGFloat {
        app(bundleID: bundleID, appName: appName)?.titleBar ?? 0
    }
}

// MARK: - Screen geometry helpers (main thread)

enum ScreenGeometry {
    /// CoreGraphics global rect (top-left origin, used by SCWindow / CGWindowList) → Cocoa global rect (bottom-left).
    static func cocoa(fromCG r: CGRect) -> CGRect {
        let h = NSScreen.screens.first?.frame.height ?? 0
        return CGRect(x: r.minX, y: h - r.maxY, width: r.width, height: r.height)
    }

    static func screen(containingCG r: CGRect) -> NSScreen? {
        let c = cocoa(fromCG: r)
        var best: (s: NSScreen, a: CGFloat)?
        for s in NSScreen.screens {
            let i = s.frame.intersection(c)
            let a = i.isNull ? 0 : i.width * i.height
            if best == nil || a > best!.a { best = (s, a) }
        }
        return best?.s
    }

    static func displayID(of s: NSScreen) -> CGDirectDisplayID? {
        (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
    }

    static func screen(forDisplay id: CGDirectDisplayID) -> NSScreen? {
        NSScreen.screens.first { displayID(of: $0) == id }
    }

    /// True when the window covers a whole screen (full-screen Space or a borderless full-screen window).
    static func isFullScreen(_ cg: CGRect) -> Bool {
        let f = cocoa(fromCG: cg)
        return NSScreen.screens.contains { s in
            abs(f.minX - s.frame.minX) < 2 && abs(f.minY - s.frame.minY) < 2
                && abs(f.width - s.frame.width) < 2 && abs(f.height - s.frame.height) < 2
        }
    }

    /// Live bounds (CG coordinates, points) and on-screen flag of a window; nil once the window no longer exists.
    static func windowBounds(_ id: CGWindowID) -> (frame: CGRect, onScreen: Bool)? {
        guard let list = CGWindowListCopyWindowInfo([.optionIncludingWindow], id) as? [[String: Any]],
              let d = list.first,
              let b = d[kCGWindowBounds as String] as? NSDictionary,
              let r = CGRect(dictionaryRepresentation: b as CFDictionary) else { return nil }
        return (r, (d[kCGWindowIsOnscreen as String] as? Bool) ?? false)
    }

    static func refreshRate(forCG r: CGRect) -> Int {
        max(30, min(120, screen(containingCG: r)?.maximumFramesPerSecond ?? 60))
    }

    static func pixelSize(display id: CGDirectDisplayID) -> CGSize {
        if let m = CGDisplayCopyDisplayMode(id) { return CGSize(width: m.pixelWidth, height: m.pixelHeight) }
        return CGSize(width: CGDisplayPixelsWide(id), height: CGDisplayPixelsHigh(id))
    }
}

// MARK: - Screen Recording permission

enum ScreenPermission {
    static var granted: Bool { CGPreflightScreenCaptureAccess() }
    /// Shows the system prompt the first time; afterwards returns false straight away (System Settings decides).
    @discardableResult static func request() -> Bool { CGRequestScreenCaptureAccess() }
    static func openSettings() {
        if let u = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(u)
        }
    }
    static let deniedMessage = "Flux needs screen recording permission.\nTurn it on in System Settings › Privacy & Security › Screen & System Audio Recording, then reopen Flux."

    static func isPermissionError(_ e: Error) -> Bool {
        let ns = e as NSError
        return ns.domain == SCStreamErrorDomain && ns.code == SCStreamError.Code.userDeclined.rawValue
    }
}

// MARK: - Capture statistics (written on the capture queues, read by the stats tick)

final class CaptureStats {
    private let lock = NSLock()
    private var complete = 0, idle = 0, blank = 0, other = 0
    private var latSum = 0.0, latN = 0, latMax = 0.0
    private var since = CACurrentMediaTime()

    func noteComplete(latencyMs: Double?) {
        lock.lock()
        complete += 1
        if let l = latencyMs, l > -5, l < 500 { latSum += l; latN += 1; latMax = max(latMax, l) }
        lock.unlock()
    }
    func note(_ s: SCFrameStatus) {
        lock.lock()
        switch s {
        case .idle: idle += 1
        case .blank: blank += 1
        default: other += 1
        }
        lock.unlock()
    }
    struct Snapshot { var fps = 0.0, idle = 0, blank = 0, other = 0, latencyMs = 0.0, latencyMaxMs = 0.0 }
    func drain() -> Snapshot {
        lock.lock(); defer { lock.unlock() }
        let now = CACurrentMediaTime(), dt = max(now - since, 0.001)
        let s = Snapshot(fps: Double(complete) / dt, idle: idle, blank: blank, other: other,
                         latencyMs: latN > 0 ? latSum / Double(latN) : 0, latencyMaxMs: latMax)
        complete = 0; idle = 0; blank = 0; other = 0; latSum = 0; latN = 0; latMax = 0; since = now
        return s
    }
}

// MARK: - One ScreenCaptureKit stream (window or display). Create a new instance per capture.

final class WindowCapture: NSObject, SCStreamOutput, SCStreamDelegate {
    struct Geometry: Equatable {
        var sourceRect: CGRect?      // window-local points (title-bar crop); nil for displays
        var width: Int               // output pixels
        var height: Int
        var fps: Int
    }

    let kind: SourceKind
    /// Called on `videoQueue` (the pipeline's queue) with `.complete` frames only. Set before start().
    var onVideo: ((CMSampleBuffer) -> Void)?
    /// Called on the capture audio queue. Set before start().
    var onAudio: ((CMSampleBuffer) -> Void)?
    /// Called once on main when the stream ends by itself (window closed, app quit, display gone, system stop).
    var onStopped: ((String) -> Void)?
    private(set) var geometry: Geometry

    private let videoQueue: DispatchQueue
    private let audioQueue = DispatchQueue(label: "flux.sck.audio", qos: .userInitiated)
    private let stats: CaptureStats
    private var stream: SCStream?
    private var config = SCStreamConfiguration()
    private let lock = NSLock()
    private var stopped = false
    private var stopReported = false
    private var loggedFirst = false

    init(kind: SourceKind, videoQueue: DispatchQueue, stats: CaptureStats, geometry: Geometry) {
        self.kind = kind
        self.videoQueue = videoQueue
        self.stats = stats
        self.geometry = geometry
        super.init()
    }

    private var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }

    private func apply(_ g: Geometry, to c: SCStreamConfiguration) {
        c.width = g.width
        c.height = g.height
        if let r = g.sourceRect { c.sourceRect = r }
        c.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(max(24, min(120, g.fps))))
    }

    /// Main thread. `completion` runs on main.
    func start(filter: SCContentFilter, audio: Bool, completion: @escaping (Error?) -> Void) {
        let c = SCStreamConfiguration()
        apply(geometry, to: c)
        // Same format the capture card path delivers (FrameGenerator.preferredPixelFormat) and the only kind
        // CleanRenderer can draw (two planes), so Direct mode and frame gen both take SCK frames as they are.
        c.pixelFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        c.colorSpaceName = CGColorSpace.sRGB           // Rec.709 primaries; the YCbCr matrix stays SCK's default (709)
        c.queueDepth = 6                                // frames SCK may have in flight; Direct mode holds ~3 of them
        c.showsCursor = false
        c.backgroundColor = CGColor(gray: 0, alpha: 1)
        c.scalesToFit = true                            // during a live resize the content is scaled, never cut off
        c.preservesAspectRatio = true
        if kind == .window {
            c.ignoreShadowsSingleWindow = true
            c.shouldBeOpaque = true
        }
        if audio {
            c.capturesAudio = true
            c.excludesCurrentProcessAudio = true
            c.sampleRate = 48_000
            c.channelCount = 2
        }
        config = c
        let s = SCStream(filter: filter, configuration: c, delegate: self)
        do {
            try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: videoQueue)
        } catch {
            completion(error); return
        }
        if audio {
            do { try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue) }
            catch { vlog("sck: no audio output (\(error.localizedDescription)) — video only") }
        }
        stream = s
        vlog("sck: start \(kind == .window ? "window" : "display") \(geometry.width)x\(geometry.height) src=\(geometry.sourceRect.map { "\($0)" } ?? "full") fps≤\(geometry.fps) audio=\(audio)")
        s.startCapture { err in DispatchQueue.main.async { completion(err) } }
    }

    /// Main thread: new size / crop / rate without restarting the stream.
    func update(_ g: Geometry, completion: @escaping (Error?) -> Void) {
        guard let s = stream else { completion(nil); return }
        geometry = g
        apply(g, to: config)
        vlog("sck: reconfigure \(g.width)x\(g.height) src=\(g.sourceRect.map { "\($0)" } ?? "full") fps≤\(g.fps)")
        s.updateConfiguration(config) { err in DispatchQueue.main.async { completion(err) } }
    }

    func stop() {
        lock.lock(); stopped = true; lock.unlock()
        let s = stream
        stream = nil
        s?.stopCapture { _ in }
    }

    // MARK: SCStreamOutput

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        if isStopped { return }
        switch type {
        case .screen: handleScreen(sampleBuffer)
        case .audio: if CMSampleBufferDataIsReady(sampleBuffer) { onAudio?(sampleBuffer) }
        default: break
        }
    }

    /// On videoQueue. SCK also sends idle (nothing changed) / blank / suspended status samples: only `.complete`
    /// frames carry a new image and go on to the pipeline.
    private func handleScreen(_ sb: CMSampleBuffer) {
        guard CMSampleBufferIsValid(sb),
              let arr = CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
              let att = arr.first,
              let raw = att[.status] as? Int,
              let status = SCFrameStatus(rawValue: raw) else { return }
        switch status {
        case .complete:
            guard let pb = CMSampleBufferGetImageBuffer(sb) else { stats.note(.blank); return }
            let pts = CMSampleBufferGetPresentationTimeStamp(sb)
            // SCK timestamps are on the host clock (mach time), the same clock the pipeline's display runs on for screen sources.
            let lat = pts.isNumeric ? CMTimeSubtract(CMClockGetTime(CMClockGetHostTimeClock()), pts).seconds * 1000 : nil
            stats.noteComplete(latencyMs: lat)
            if !loggedFirst {
                loggedFirst = true
                var extra = ""
                if let rd = att[.contentRect] { extra += " contentRect=\(CGRect(dictionaryRepresentation: rd as! CFDictionary) ?? .zero)" }
                if let cs = att[.contentScale] { extra += " contentScale=\(cs)" }
                if let sf = att[.scaleFactor] { extra += " scaleFactor=\(sf)" }
                vlog("sck: first frame \(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb)) fmt=\(CVPixelBufferGetPixelFormatType(pb)) lat=\(Int(lat ?? -1)) ms\(extra)")
            }
            onVideo?(sb)
        case .stopped:
            reportStop("stopped")
        default:
            stats.note(status)
        }
    }

    // MARK: SCStreamDelegate

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        vlog("sck: stream stopped with error: \((error as NSError).domain) \((error as NSError).code) \(error.localizedDescription)")
        reportStop(ScreenPermission.isPermissionError(error) ? "permission" : error.localizedDescription)
    }

    private func reportStop(_ reason: String) {
        lock.lock()
        let first = !stopReported && !stopped
        stopReported = true
        lock.unlock()
        guard first else { return }
        DispatchQueue.main.async { self.onStopped?(reason) }
    }
}
