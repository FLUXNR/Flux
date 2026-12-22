import Foundation
import AVFoundation
import VideoToolbox
import CoreImage

/// Records the frames Flux shows (generated ones included) as HEVC + AAC to ~/Movies/Flux.
/// All work happens on its own queue; callers never block.
final class Recorder {
    private let q = DispatchQueue(label: "flux.recorder", qos: .userInitiated)
    private var writer: AVAssetWriter?
    private var videoIn: AVAssetWriterInput?
    private var audioIn: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var transfer: VTPixelTransferSession?
    private var pool: CVPixelBufferPool?
    private var poolKey = ""
    private lazy var copier: GPUFrameCopier? = GPUFrameCopier()   // q-confined
    private var lastQueuedPTS = CMTime.invalid                     // newest frame handed to the GPU copier
    private var started = false
    private var lastVideoPTS = CMTime.invalid
    private(set) var isRecording = false
    private(set) var url: URL?
    private(set) var startDate: Date?
    var framesWritten = 0
    /// Called on the main queue when recording stops by itself (writer failed, disk almost full).
    var onFailure: ((String) -> Void)?
    private var lastDiskCheck: Double = 0
    /// Stop recording when the volume has less than this left (so macOS and the replay save still have room).
    static let minFreeBytes: Int64 = 1_500_000_000

    /// Free space for new files on the volume holding ~/Movies (nil if unknown).
    static func freeBytes() -> Int64? {
        let v = try? moviesFolder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return v?.volumeAvailableCapacityForImportantUsage
    }

    static var moviesFolder: URL {
        let u = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Movies/Flux", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }
    static var picturesFolder: URL {
        let u = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Pictures/Flux", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }
    static func stamp() -> String {
        let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd 'at' HH.mm.ss"; return f.string(from: Date())
    }

    func start(width: Int, height: Int, fps: Double, withAudio: Bool) throws -> URL {
        if let free = Self.freeBytes(), free < Self.minFreeBytes * 2 {
            throw FrameGenError.setup("only \(free / 1_000_000) MB free on disk")
        }
        let u = Self.moviesFolder.appendingPathComponent("Flux \(Self.stamp()).mov")
        let w = try AVAssetWriter(outputURL: u, fileType: .mov)
        let bitrate = Int(Double(width * height) * max(fps, 30) * 0.35)      // ~44 Mbit/s at 1080p120
        let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: bitrate,
                                             AVVideoExpectedSourceFrameRateKey: Int(fps.rounded()),
                                             AVVideoAllowFrameReorderingKey: false],
        ])
        vIn.expectsMediaDataInRealTime = true
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vIn, sourcePixelBufferAttributes: nil)
        guard w.canAdd(vIn) else { throw FrameGenError.setup("can't add video track") }
        w.add(vIn)
        var aIn: AVAssetWriterInput? = nil
        if withAudio {
            let a = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVNumberOfChannelsKey: 2, AVSampleRateKey: 48000, AVEncoderBitRateKey: 256_000,
            ])
            a.expectsMediaDataInRealTime = true
            if w.canAdd(a) { w.add(a); aIn = a }
        }
        guard w.startWriting() else { throw w.error ?? FrameGenError.setup("can't start writing") }
        q.sync {
            writer = w; videoIn = vIn; audioIn = aIn; adaptor = ad
            started = false; lastVideoPTS = .invalid; lastQueuedPTS = .invalid; framesWritten = 0
            isRecording = true; url = u; startDate = Date()
        }
        vlog("recording to \(u.path) \(width)x\(height) @\(fps)")
        return u
    }

    /// Any frame shown on screen. Frames must arrive in display order; out-of-order ones are dropped.
    func appendVideo(_ pb: CVPixelBuffer, pts: CMTime) {
        guard isRecording else { return }
        q.async {
            guard self.isRecording, let w = self.writer, let vIn = self.videoIn, self.adaptor != nil else { return }
            // AVAssetWriter raises an Objective-C exception (= crash) for startSession/append once it has failed
            // (disk full, encoder error), so check its status first and stop cleanly instead.
            guard w.status == .writing else {
                self.abortRecording("Recording stopped: \(w.error?.localizedDescription ?? "the writer failed").")
                return
            }
            let now = ProcessInfo.processInfo.systemUptime
            if now - self.lastDiskCheck > 2 {
                self.lastDiskCheck = now
                if let free = Self.freeBytes(), free < Self.minFreeBytes {
                    self.finishAfterFailure("Recording stopped: the disk is almost full (\(free / 1_000_000) MB left).")
                    return
                }
            }
            guard pts.isNumeric else { return }
            if self.lastVideoPTS.isValid && CMTimeCompare(pts, self.lastVideoPTS) <= 0 { return }
            if self.lastQueuedPTS.isValid && CMTimeCompare(pts, self.lastQueuedPTS) <= 0 { return }
            if !self.started { w.startSession(atSourceTime: pts); self.started = true }
            guard vIn.isReadyForMoreMediaData else { return }
            if let c = self.copier, c.copy(pb, done: { [weak self] frame in
                guard let self, let frame else { return }
                self.q.async { self.write(frame, pts: pts, to: w) }
            }) {
                self.lastQueuedPTS = pts
                return
            }
            guard let frame = self.normalize(pb) else { return }      // CPU fallback (other pixel formats)
            self.write(frame, pts: pts, to: w)
        }
    }

    /// On q.
    private func write(_ frame: CVPixelBuffer, pts: CMTime, to w: AVAssetWriter) {
        guard isRecording, writer === w, w.status == .writing,      // append on a failed writer raises
              let vIn = videoIn, let ad = adaptor, vIn.isReadyForMoreMediaData else { return }
        if lastVideoPTS.isValid && CMTimeCompare(pts, lastVideoPTS) <= 0 { return }
        if ad.append(frame, withPresentationTime: pts) { lastVideoPTS = pts; framesWritten += 1 }
    }

    func appendAudio(_ sb: CMSampleBuffer) {
        guard isRecording else { return }
        q.async {
            guard self.isRecording, self.started, let w = self.writer, w.status == .writing,
                  let a = self.audioIn, a.isReadyForMoreMediaData else { return }
            a.append(sb)
        }
    }

    func stop(_ done: @escaping (URL?) -> Void) {
        q.async {
            guard self.isRecording, let w = self.writer else { DispatchQueue.main.async { done(nil) }; return }
            self.isRecording = false
            let u = self.url
            let ok = self.started
            self.writer = nil; self.videoIn = nil; self.audioIn = nil; self.adaptor = nil
            guard w.status == .writing else {
                // markAsFinished/finishWriting raise on a failed writer: just clean up.
                vlog("recording failed: \(w.status.rawValue) \(w.error?.localizedDescription ?? "")")
                if let u { try? FileManager.default.removeItem(at: u) }
                DispatchQueue.main.async { done(nil) }
                return
            }
            w.inputs.forEach { $0.markAsFinished() }
            w.finishWriting {
                vlog("recording finished: \(w.status.rawValue) \(w.error?.localizedDescription ?? "") frames=\(self.framesWritten)")
                let good = ok && w.status == .completed
                if !good, let u { try? FileManager.default.removeItem(at: u) }
                DispatchQueue.main.async { done(good ? u : nil) }
            }
        }
    }

    /// On q: the writer failed — tear down and tell the app.
    private func abortRecording(_ message: String) {
        guard isRecording else { return }
        isRecording = false
        let w = writer, u = url
        writer = nil; videoIn = nil; audioIn = nil; adaptor = nil
        vlog("recording aborted: \(message) status=\(w?.status.rawValue ?? -1)")
        if let w, w.status == .writing { w.cancelWriting() }
        if let u, !started { try? FileManager.default.removeItem(at: u) }
        let cb = onFailure
        DispatchQueue.main.async { cb?(message) }
    }

    /// On q: stop and keep what was recorded so far (disk getting full).
    private func finishAfterFailure(_ message: String) {
        guard isRecording, let w = writer else { return }
        isRecording = false
        writer = nil; videoIn = nil; audioIn = nil; adaptor = nil
        vlog("recording stopped early: \(message)")
        if w.status == .writing {
            w.inputs.forEach { $0.markAsFinished() }
            w.finishWriting { vlog("recording finished (early): \(w.status.rawValue) frames=\(self.framesWritten)") }
        }
        let cb = onFailure
        DispatchQueue.main.async { cb?(message) }
    }

    /// App quitting: finish the file so it isn't left unplayable. Blocks the caller for at most `timeout` seconds.
    func finishBlocking(timeout: Double) {
        let sema = DispatchSemaphore(value: 0)
        var waiting = false
        q.sync {
            guard isRecording, let w = writer else { return }
            isRecording = false
            writer = nil; videoIn = nil; audioIn = nil; adaptor = nil
            guard w.status == .writing, started else { if w.status == .writing { w.cancelWriting() }; return }
            w.inputs.forEach { $0.markAsFinished() }
            waiting = true
            w.finishWriting { sema.signal() }          // completion runs on a private queue, not main
        }
        if waiting && sema.wait(timeout: .now() + timeout) == .timedOut { vlog("recording: finish timed out at quit") }
    }

    /// Mixed 8/10-bit frames → one consistent 420v format for the encoder.
    private func normalize(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        let k = "\(w)x\(h)"
        if pool == nil || poolKey != k {
            var p: CVPixelBufferPool?
            CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 8] as CFDictionary, [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            ] as CFDictionary, &p)
            pool = p; poolKey = k
        }
        if transfer == nil { VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &transfer) }
        guard let pool, let transfer else { return nil }
        var dst: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dst) == kCVReturnSuccess, let dst else { return nil }
        guard VTPixelTransferSessionTransferImage(transfer, from: src, to: dst) == noErr else { return nil }
        MetalInterpolator.tagColor(dst)
        return dst
    }

    /// Save one frame as a PNG in ~/Pictures/Flux.
    static func saveScreenshot(_ pb: CVPixelBuffer, _ done: @escaping (URL?) -> Void) {
        DispatchQueue.global(qos: .userInitiated).async {
            let u = picturesFolder.appendingPathComponent("Flux \(stamp()).png")
            let ctx = CIContext()
            let img = CIImage(cvPixelBuffer: pb)
            let ok = (try? ctx.writePNGRepresentation(of: img, to: u, format: .RGBA8,
                                                      colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)) != nil
            DispatchQueue.main.async { done(ok ? u : nil) }
        }
    }
}
