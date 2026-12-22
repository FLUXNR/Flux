import AVFoundation
import AppKit
import CoreMedia
import CoreVideo
import QuartzCore

/// Thread-safe on/off flag read from the capture / audio delegate queues ("a video file owns the pipeline").
final class FileSourceGate {
    private let lock = NSLock()
    private var value = false
    var on: Bool {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }
}

/// Plays a local video file into the pipeline, as if it were the capture card.
///
/// AVPlayer plays the audio itself, and AVPlayerItemVideoOutput hands out the decoded frames. A display link on its own
/// thread (so UI layout can't delay it) asks for the frame that will be on screen `lead` seconds from now. Frames are
/// stamped with the host time at which their audio plays, minus `lead`. The pipeline shows a frame at pts + display
/// delay, so with `lead` equal to that delay picture and sound stay in sync.
final class FileSource: NSObject {
    let url: URL
    /// Called on `deliverQueue` with (source, frame, pts on the host clock).
    private let onFrame: (FileSource, CVPixelBuffer, CMTime) -> Void
    private let deliverQueue: DispatchQueue
    /// Main queue: user-facing notices ("couldn't play …").
    var onMessage: ((String) -> Void)?

    private let player: AVPlayer
    private let item: AVPlayerItem
    private let output: AVPlayerItemVideoOutput
    private var endObserver: NSObjectProtocol?
    private var statusObservation: NSKeyValueObservation?
    private var linkThread: DisplayLinkThread?
    private var fallbackTimer: DispatchSourceTimer?
    private let tickQueue = DispatchQueue(label: "flux.file.tick", qos: .userInteractive)

    private let lock = NSLock()
    private var _lead: Double = 0
    private var _stopped = false
    private var lastPTS: Double = -1                 // tick thread only
    private(set) var framesDelivered = 0             // tick thread only (approximate when read elsewhere)

    /// Seconds ahead of the display the frames are picked up (= the pipeline's display delay; 0 in Direct).
    var lead: Double {
        get { lock.lock(); defer { lock.unlock() }; return _lead }
        set { lock.lock(); _lead = max(0, min(0.25, newValue.isFinite ? newValue : 0)); lock.unlock() }
    }
    var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return _stopped }
    /// Main thread.
    var loop = true
    /// Main thread.
    var volume: Float {
        get { player.volume }
        set { player.volume = max(0, min(1, newValue)) }
    }

    init(url: URL, deliverOn queue: DispatchQueue, onFrame: @escaping (FileSource, CVPixelBuffer, CMTime) -> Void) {
        self.url = url
        self.deliverQueue = queue
        self.onFrame = onFrame
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: FrameGenerator.preferredPixelFormat,     // 420v, like the card
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        output = AVPlayerItemVideoOutput(pixelBufferAttributes: attrs)
        output.suppressesPlayerRendering = true
        item = AVPlayerItem(url: url)
        item.add(output)
        player = AVPlayer(playerItem: item)
        player.actionAtItemEnd = .none
        player.automaticallyWaitsToMinimizeStalling = false
        super.init()
    }

    /// Main thread.
    func start() {
        endObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { [weak self] _ in
            guard let self, !self.isStopped else { return }
            if self.loop {
                vlog("file: loop \(self.url.lastPathComponent)")
                self.player.seek(to: .zero, toleranceBefore: .zero, toleranceAfter: .zero)
                self.player.play()
            } else {
                self.onMessage?("Finished \(self.url.lastPathComponent)")
            }
        }
        statusObservation = item.observe(\.status, options: [.new]) { [weak self] item, _ in
            guard item.status == .failed else { return }
            let msg = "Couldn't play this video: \(item.error?.localizedDescription ?? "unknown error")"
            vlog("file: \(msg)")
            DispatchQueue.main.async { self?.onMessage?(msg) }
        }
        player.play()

        let proxy = DisplayLinkProxy(self)
        if let link = (NSScreen.main ?? NSScreen.screens.first)?.displayLink(target: proxy, selector: #selector(DisplayLinkProxy.step(_:))) {
            let t = DisplayLinkThread(link: link)
            t.start()
            linkThread = t
        } else {
            // Headless (no screen): poll at 240 Hz instead. Precision doesn't matter much: frames are stamped with
            // their exact presentation time, polling only decides when we notice them.
            let timer = DispatchSource.makeTimerSource(queue: tickQueue)
            timer.schedule(deadline: .now(), repeating: .microseconds(4167), leeway: .milliseconds(1))
            timer.setEventHandler { [weak self] in self?.tick(targetHost: CACurrentMediaTime()) }
            timer.resume()
            fallbackTimer = timer
        }
        vlog("file: playing \(url.path) (\(linkThread != nil ? "display link" : "timer"))")
    }

    /// Main thread. Idempotent.
    func stop() {
        lock.lock()
        let was = _stopped
        _stopped = true
        lock.unlock()
        guard !was else { return }
        linkThread?.cancel(); linkThread = nil
        fallbackTimer?.cancel(); fallbackTimer = nil
        if let o = endObserver { NotificationCenter.default.removeObserver(o); endObserver = nil }
        statusObservation?.invalidate(); statusObservation = nil
        player.pause()
        item.remove(output)
        player.replaceCurrentItem(with: nil)
        vlog("file: stopped \(url.lastPathComponent) after \(framesDelivered) frames")
    }

    /// Main thread.
    func setPaused(_ paused: Bool) { if paused { player.pause() } else { player.play() } }

    /// Display-link thread (or the fallback timer queue).
    fileprivate func tick(targetHost: CFTimeInterval) {
        guard !isStopped else { return }
        let lead = self.lead
        let want = targetHost + lead
        let itemTime = output.itemTime(forHostTime: want)
        guard itemTime.isValid, output.hasNewPixelBuffer(forItemTime: itemTime) else { return }
        var shownAt = CMTime.invalid
        guard let pb = output.copyPixelBuffer(forItemTime: itemTime, itemTimeForDisplay: &shownAt) else { return }
        // Host time at which the player (and so its audio) reaches this frame.
        let now = CACurrentMediaTime()
        let itemNow = output.itemTime(forHostTime: now)
        var host = want
        if shownAt.isValid && itemNow.isValid {
            let ahead = CMTimeSubtract(shownAt, itemNow).seconds          // rate is always 1 (or paused → no frames)
            if ahead.isFinite && abs(ahead) < 2 { host = now + ahead }
        }
        var t = host - lead
        if lastPTS > 0 && t <= lastPTS + 0.001 { t = lastPTS + 0.001 }    // keep stamps strictly increasing
        lastPTS = t
        framesDelivered += 1
        let pts = CMTime(seconds: t, preferredTimescale: 1_000_000_000)
        let deliver = onFrame
        deliverQueue.async { [weak self] in
            guard let self, !self.isStopped else { return }
            deliver(self, pb, pts)
        }
    }

    // MARK: File inspection (for Auto cleanup)

    struct Info {
        var width = 0, height = 0
        var fps: Double = 0
        var bitsPerPixel: Double?
        var codec = "?"
        /// Delivery codec at a bitrate where blocking / banding is likely → Auto cleanup picks Light.
        var looksCompressed = false
    }

    /// Reads the video track's codec, size, frame rate and bitrate. nil if there's no video track.
    static func inspect(_ url: URL) async -> Info? {
        let asset = AVURLAsset(url: url)
        do {
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { return nil }
            let rate = try await track.load(.estimatedDataRate)
            let size = try await track.load(.naturalSize)
            let fps = try await track.load(.nominalFrameRate)
            let descs = try await track.load(.formatDescriptions)
            var info = Info()
            info.width = Int(abs(size.width)); info.height = Int(abs(size.height))
            info.fps = fps > 0 ? Double(fps) : 30
            if let d = descs.first {
                let st = CMFormatDescriptionGetMediaSubType(d)
                info.codec = String([24, 16, 8, 0].map { Character(UnicodeScalar(UInt8((st >> $0) & 0xff))) })
            }
            if rate > 0 && info.width > 0 && info.height > 0 {
                info.bitsPerPixel = Double(rate) / (Double(info.width * info.height) * info.fps)
            }
            // H.264 under ~0.16 bpp (1080p60 ≈ 20 Mbit/s) and HEVC/AV1/VP9 under ~0.10 bpp show visible blocking in
            // dark/flat areas; camera originals and intermediates (ProRes, high-bitrate HEVC) stay untouched.
            let efficient = ["hvc1", "hev1", "av01", "vp09"].contains(info.codec)
            let lossy = efficient || ["avc1", "avc3"].contains(info.codec)
            if lossy, let bpp = info.bitsPerPixel { info.looksCompressed = bpp < (efficient ? 0.10 : 0.16) }
            return info
        } catch {
            vlog("file: couldn't inspect \(url.lastPathComponent): \(error.localizedDescription)")
            return nil
        }
    }
}

/// Breaks the display link → target retain cycle.
private final class DisplayLinkProxy: NSObject {
    weak var owner: FileSource?
    init(_ owner: FileSource) { self.owner = owner }
    @objc func step(_ link: CADisplayLink) { owner?.tick(targetHost: link.targetTimestamp) }
}

/// Runs a CADisplayLink on a dedicated high-priority thread's run loop.
private final class DisplayLinkThread: Thread {
    private let link: CADisplayLink
    init(link: CADisplayLink) {
        self.link = link
        super.init()
        name = "flux.file.displaylink"
        qualityOfService = .userInteractive
    }
    override func main() {
        link.add(to: .current, forMode: .default)
        while !isCancelled {
            autoreleasepool { _ = RunLoop.current.run(mode: .default, before: Date(timeIntervalSinceNow: 0.1)) }
        }
        link.invalidate()
    }
}
