import AVFoundation
import CoreImage
import ImageIO
import CoreMedia
import AppKit

/// Hosts an AVSampleBufferDisplayLayer. Frames are shown at their timestamp plus a fixed delay,
/// which gives frame generation time to work and keeps the output evenly paced.
final class DisplayView: NSView {
    let displayLayer = AVSampleBufferDisplayLayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        layer = CALayer()
        wantsLayer = true
        layer?.backgroundColor = NSColor.black.cgColor
        displayLayer.videoGravity = .resizeAspect
        displayLayer.frame = bounds
        displayLayer.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
        displayLayer.backgroundColor = NSColor.black.cgColor
        layer?.addSublayer(displayLayer)
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    /// Lets the layer use the screen's EDR headroom for PQ/HLG-tagged frames; `.automatic` for SDR. Main thread.
    func setHighDynamicRange(_ on: Bool) {
        displayLayer.preferredDynamicRange = on ? .high : .automatic
    }

    enum Scaling: Int { case fit = 0, fill = 1, stretch = 2 }
    var scaling: Scaling = .fit { didSet { needsLayout = true } }
    /// 0 = same as fit, 1 = full fill (max crop). In between trades black bars for cropped edges.
    var fillAmount: CGFloat = 0.6 { didSet { needsLayout = true } }
    var videoSize = CGSize(width: 1920, height: 1080) { didSet { if videoSize != oldValue { needsLayout = true } } }
    var onVideoRect: ((CGRect) -> Void)?
    weak var cleanRenderer: CleanRenderer?
    private var previewLayer: AVCaptureVideoPreviewLayer?

    /// The Direct view's layer, if it is shown.
    private var cleanLayer: CAMetalLayer?
    /// Shows the CAMetalLayer drawn by CleanRenderer (Direct view). Pass nil to remove it.
    func setCleanLayer(_ l: CAMetalLayer?) {
        CATransaction.begin(); CATransaction.setDisableActions(true)
        cleanLayer?.removeFromSuperlayer()
        cleanLayer = l
        if let l { layer?.addSublayer(l) }
        displayLayer.isHidden = l != nil || previewLayer != nil
        CATransaction.commit()
        needsLayout = true
    }

    func setPreview(_ session: AVCaptureSession?) {
        CATransaction.begin(); CATransaction.setDisableActions(true)
        previewLayer?.removeFromSuperlayer()
        previewLayer = nil
        if let session {
            let p = AVCaptureVideoPreviewLayer(session: session)
            p.backgroundColor = NSColor.black.cgColor
            layer?.addSublayer(p)
            previewLayer = p
        }
        displayLayer.isHidden = session != nil
        CATransaction.commit()
        needsLayout = true
    }

    override func layout() {
        super.layout()
        CATransaction.begin(); CATransaction.setDisableActions(true)
        let b = bounds
        displayLayer.autoresizingMask = []
        switch scaling {
        case .stretch:
            displayLayer.videoGravity = .resize
            displayLayer.frame = b
        case .fit, .fill:
            displayLayer.videoGravity = .resizeAspect
            let va = videoSize.width / max(videoSize.height, 1), ba = b.width / max(b.height, 1)
            let fit = va > ba ? CGSize(width: b.width, height: b.width / va) : CGSize(width: b.height * va, height: b.height)
            let fill = va > ba ? CGSize(width: b.height * va, height: b.height) : CGSize(width: b.width, height: b.width / va)
            let k = scaling == .fill ? fillAmount : 0
            let size = CGSize(width: fit.width + (fill.width - fit.width) * k, height: fit.height + (fill.height - fit.height) * k)
            displayLayer.frame = CGRect(x: b.midX - size.width / 2, y: b.midY - size.height / 2, width: size.width, height: size.height)
        }
        CATransaction.commit()
        if let c = cleanLayer {
            CATransaction.begin(); CATransaction.setDisableActions(true)
            // Cover the whole view (opaque, edge to edge) so in full screen macOS can send it straight to the display;
            // letterboxing is done inside the drawable.
            c.frame = b
            let scale = window?.backingScaleFactor ?? 2
            c.contentsScale = scale
            c.drawableSize = CGSize(width: b.width * scale, height: b.height * scale)
            let v = displayLayer.frame
            cleanRenderer?.viewport = CGRect(x: (v.minX - b.minX) * scale, y: (b.maxY - v.maxY) * scale,
                                             width: v.width * scale, height: v.height * scale)
            CATransaction.commit()
        }
        if let p = previewLayer {
            CATransaction.begin(); CATransaction.setDisableActions(true)
            p.frame = displayLayer.frame
            p.videoGravity = scaling == .stretch ? .resize : .resizeAspect
            CATransaction.commit()
        }
        let f = displayLayer.frame
        onVideoRect?(CGRect(x: f.minX, y: b.height - f.maxY, width: f.width, height: f.height))
    }

    override func mouseDown(with event: NSEvent) {
        if event.clickCount == 2 { window?.toggleFullScreen(nil) } else { super.mouseDown(with: event) }
    }

    /// Moving between a Retina and a non-Retina screen changes the backing scale without changing bounds, so
    /// layout() (which sizes the clean CAMetalLayer's drawable) would not run on its own.
    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        needsLayout = true
    }
}

/// Wraps the display layer's renderer and its timebase. Call from a single queue.
final class FrameDisplay {
    private let layer: AVSampleBufferDisplayLayer
    private let sync: SyncedAudio
    private var started = false
    private var clock: CMClock = CMClockGetHostTimeClock()
    private var formatDescription: CMVideoFormatDescription?
    private var lastPTS = CMTime.invalid
    private(set) var delaySeconds: Double = 0.05

    // Stats, reset by the reader.
    var enqueued = 0
    var late = 0
    /// Last frame handed to the screen (for screenshots) and a hook for the recorder.
    private(set) var lastBuffer: CVPixelBuffer?
    /// (buffer, pts, isReal): isReal is false for generated ("G") frames.
    var onShown: ((CVPixelBuffer, CMTime, Bool) -> Void)?
    var superseded = 0
    /// Frames refused because a newer one was already on screen (per stats window).
    var rejectedOld = 0
    /// Re-tags (EDR) or tone-maps (SDR) HDR frames right before they reach the layer. Pipeline queue.
    var colorStage: ColorStage?
    // Health (cumulative, display queue): renderer failures recovered, frames dropped because the renderer's
    // queue was full, hard resets by the watchdog.
    private(set) var failures = 0
    private(set) var notReadyDrops = 0
    private(set) var resets = 0
    private var notReadyStreak = 0
    private var lastClockSample = CMTime.invalid
    private var clockStuckSince: Double = 0

    init(layer: AVSampleBufferDisplayLayer, sync: SyncedAudio) {
        self.layer = layer
        self.sync = sync
        sync.attachDisplay(layer)
    }

    /// Set up a timebase driven by the capture session's clock.
    func start(clock: CMClock?, delaySeconds: Double) {
        self.clock = clock ?? CMClockGetHostTimeClock()
        self.delaySeconds = delaySeconds
        sync.start(clock: self.clock, delaySeconds: delaySeconds)
        started = true
    }

    func setDelay(_ seconds: Double) {
        delaySeconds = seconds
        guard started else { return }
        sync.setDelay(seconds)
    }

    /// Current time on the capture clock (same timebase as frame timestamps).
    var clockNow: CMTime { CMClockGetTime(clock) }

    /// Current presentation time of the display (capture clock time minus delay).
    var now: CMTime {
        guard started else { return .invalid }
        return CMTimebaseGetTime(sync.timebase)
    }

    // Debugging: saves displayed frames as JPEGs next to the log (R = real, G = generated).
    private var dumpRemaining = 0
    private var dumpIndex = 0
    private let dumpQueue = DispatchQueue(label: "flux.dump", qos: .utility)
    private lazy var ciContext = CIContext(options: [.cacheIntermediates: false])
    func startDump(_ n: Int) {
        dumpRemaining = n; dumpIndex = 0
        let dir = Log.url.deletingLastPathComponent().appendingPathComponent("frames")
        try? FileManager.default.removeItem(at: dir)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }
    private func dump(_ pb: CVPixelBuffer, pts: CMTime, kind: String) {
        guard dumpRemaining > 0 else { return }
        dumpRemaining -= 1
        let i = dumpIndex; dumpIndex += 1
        let ms = Int(pts.seconds * 1000) % 100000
        let url = Log.url.deletingLastPathComponent().appendingPathComponent(String(format: "frames/%03d_%@_%05d.jpg", i, kind, ms))
        let ctx = ciContext
        dumpQueue.async {
            var img = CIImage(cvPixelBuffer: pb)
            let scale = 1280.0 / max(img.extent.width, 1)
            img = img.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            try? ctx.writeJPEGRepresentation(of: img, to: url, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                                             options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.85])
        }
    }

    @discardableResult
    func enqueue(_ inputBuffer: CVPixelBuffer, pts: CMTime, duration: CMTime, kind: String = "R", supersede: Bool = false) -> Bool {
        guard pts.isNumeric else { return false }          // invalid/indefinite timestamps would poison lastPTS
        if lastPTS.isValid && CMTimeCompare(pts, lastPTS) <= 0 {
            // A real frame beats predictions that were scheduled past it (game frame rate dipped): drop the queued
            // predictions (keeping what's on screen) and show the real frame.
            guard supersede else { rejectedOld += 1; return false }
            layer.sampleBufferRenderer.flush(removingDisplayedImage: false, completionHandler: nil)
            superseded += 1
        }
        let pixelBuffer = colorStage?.process(inputBuffer) ?? inputBuffer

        if formatDescription == nil || !CMVideoFormatDescriptionMatchesImageBuffer(formatDescription!, imageBuffer: pixelBuffer) {
            formatDescription = nil
            CMVideoFormatDescriptionCreateForImageBuffer(allocator: kCFAllocatorDefault, imageBuffer: pixelBuffer, formatDescriptionOut: &formatDescription)
        }
        guard let fd = formatDescription else { return false }

        var timing = CMSampleTimingInfo(duration: duration, presentationTimeStamp: pts, decodeTimeStamp: .invalid)
        var sampleBuffer: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(allocator: kCFAllocatorDefault, imageBuffer: pixelBuffer,
                                                 formatDescription: fd, sampleTiming: &timing, sampleBufferOut: &sampleBuffer)
        guard let sampleBuffer else { return false }

        let renderer = layer.sampleBufferRenderer
        if renderer.status == .failed {
            // Decoder/renderer died (GPU reset, display reconfiguration, sleep): flush, re-anchor the clock, go on.
            failures += 1
            if failures <= 5 || failures % 50 == 0 {
                vlog("display renderer failed (#\(failures)): \(renderer.error?.localizedDescription ?? "?") — flushing + re-anchoring")
            }
            renderer.flush()
            lastPTS = .invalid
            if started { sync.resyncNow(reason: "display renderer failed") }
        }
        if !renderer.isReadyForMoreMediaData {
            // "Not ready" is normal for a timebase-scheduled layer holding a few future frames, so keep enqueueing.
            // Only a long unbroken streak (~2 s at 120 fps) means its clock stopped: then clear the backlog.
            notReadyDrops += 1; notReadyStreak += 1
            if notReadyStreak >= 240 {
                vlog("display renderer not accepting frames (\(notReadyStreak) in a row) — flushing its queue")
                renderer.flush(removingDisplayedImage: false, completionHandler: nil)
                lastPTS = .invalid
                notReadyStreak = 0
                return false
            }
        } else {
            notReadyStreak = 0
        }
        if started, CMTimeCompare(CMTimebaseGetTime(sync.timebase), pts) > 0 { late += 1 }
        renderer.enqueue(sampleBuffer)
        dump(pixelBuffer, pts: pts, kind: kind)
        lastBuffer = pixelBuffer
        onShown?(pixelBuffer, pts, kind == "R")
        lastPTS = pts
        enqueued += 1
        return true
    }

    func flush() {
        layer.sampleBufferRenderer.flush(removingDisplayedImage: false, completionHandler: nil)
        lastPTS = .invalid
    }

    /// Watchdog recovery: drop everything queued, forget the cached format and re-anchor the shared timebase.
    func hardReset(delaySeconds: Double) {
        layer.sampleBufferRenderer.flush(removingDisplayedImage: false, completionHandler: nil)
        lastPTS = .invalid
        formatDescription = nil
        notReadyStreak = 0
        lastClockSample = .invalid; clockStuckSince = 0
        if started { start(clock: clock, delaySeconds: delaySeconds) }
        resets += 1
    }

    /// Watchdog probe, called ~2×/s from the display queue: nil when healthy, else a reason to recover.
    func healthProblem(hostNow: Double) -> String? {
        let r = layer.sampleBufferRenderer
        if r.status == .failed { return "display renderer failed (\(r.error?.localizedDescription ?? "?"))" }
        guard started else { return nil }
        let t = CMTimebaseGetTime(sync.timebase)
        if lastClockSample.isValid && t.isValid && CMTimeCompare(t, lastClockSample) <= 0 {
            if clockStuckSince == 0 { clockStuckSince = hostNow }
            if hostNow - clockStuckSince > 2 {
                clockStuckSince = 0; lastClockSample = .invalid
                return "display clock stopped (rate \(sync.synchronizer.rate))"
            }
        } else {
            clockStuckSince = 0
        }
        lastClockSample = t
        return nil
    }

    var rendererStatusText: String {
        switch layer.sampleBufferRenderer.status {
        case .rendering: return "rendering"
        case .failed: return "failed"
        default: return "unknown"
        }
    }
}
