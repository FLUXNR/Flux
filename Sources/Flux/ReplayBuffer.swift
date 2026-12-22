import Foundation
import AVFoundation
import VideoToolbox
import CoreMedia

/// Instant replay: continuously encodes the frames it is given into a hardware HEVC ring covering the last `seconds`,
/// plus the game audio (kept as LPCM, encoded to AAC only when saving). `save` writes the ring to ~/Movies/Flux without
/// touching capture. All work runs on private queues.
final class ReplayBuffer {
    // MARK: Public settings
    var enabled = false {
        didSet { guard enabled != oldValue else { return }; q.async { if !self.enabled { self.teardown() } } }
    }
    /// Seconds kept (15 / 30 / 60 / 120).
    var seconds: Int = 30 { didSet { q.async { self.trim() } } }
    /// Hard memory cap for the encoded video + audio ring.
    var memoryCapBytes = 600 * 1024 * 1024

    // MARK: Internals
    private let q = DispatchQueue(label: "flux.replay", qos: .utility)
    private lazy var copier: GPUFrameCopier? = GPUFrameCopier()   // q-confined
    private var generation = 0                                    // bumped by teardown; stale callbacks are ignored
    private var retryAfter: CFAbsoluteTime = 0                    // encoder-create back-off
    private var forceKeyFrame = false
    private var saving = false
    private var loggedFirst = false
    /// Approximate ring size for the stats line (written on q, read from anywhere).
    private(set) var ringBytes = 0
    private(set) var ringSeconds: Double = 0
    private let saveQ = DispatchQueue(label: "flux.replay.save", qos: .utility)

    private struct Entry { let sb: CMSampleBuffer; let pts: CMTime; let key: Bool; let bytes: Int }
    private var video: [Entry] = []
    private var audio: [Entry] = []
    private var bytes = 0

    private var session: VTCompressionSession?
    private var sessionSize = (0, 0)
    private var inFlight = 0
    private var lastIn = CMTime.invalid

    private var transfer: VTPixelTransferSession?
    private var pool: CVPixelBufferPool?
    private var poolKey = ""

    deinit { teardown() }

    // MARK: Input

    /// Every frame shown on screen, in display order (out-of-order / repeated timestamps are dropped).
    func appendVideo(_ pb: CVPixelBuffer, pts: CMTime) {
        guard enabled else { return }
        q.async {
            guard self.enabled, pts.isNumeric else { return }
            if !self.loggedFirst { self.loggedFirst = true; vlog("replay: first frame \(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb)) fmt \(CVPixelBufferGetPixelFormatType(pb))") }
            // The timeline jumped back by more than a second (new capture clock after a reconnect or session restart). Start a
            // fresh ring, or every later frame would look out of order.
            if self.lastIn.isValid && CMTimeSubtract(self.lastIn, pts).seconds > 1.0 {
                vlog("replay: timeline jumped back \(String(format: "%.1f", CMTimeSubtract(self.lastIn, pts).seconds)) s — starting a fresh ring")
                self.teardown()
            }
            if self.lastIn.isValid && CMTimeCompare(pts, self.lastIn) <= 0 { return }
            if self.inFlight > 8 { return }                       // encoder behind: drop rather than stall capture
            let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
            if self.session == nil || self.sessionSize != (w, h) {
                self.teardown()                                   // resolution change: new session, fresh ring
                guard CFAbsoluteTimeGetCurrent() >= self.retryAfter, self.makeSession(w, h) else { return }
            }
            guard self.session != nil else { return }
            let gen = self.generation
            // GPU copy into our own 420v pool, without waiting: the encode happens when the GPU signals completion.
            if let c = self.copier, c.copy(pb, done: { [weak self] frame in
                guard let self else { return }
                self.q.async {
                    guard gen == self.generation else { return }    // torn down meanwhile (inFlight was reset)
                    guard let frame else { self.inFlight -= 1; return }
                    self.encode(frame, pts: pts, gen: gen)
                }
            }) {
                self.lastIn = pts
                self.inFlight += 1
                return
            }
            guard let frame = self.normalize(pb) else { return }     // CPU fallback (other pixel formats)
            self.lastIn = pts
            self.inFlight += 1
            self.encode(frame, pts: pts, gen: gen)
        }
    }

    /// On q. `inFlight` was already counted for this frame.
    private func encode(_ frame: CVPixelBuffer, pts: CMTime, gen: Int) {
        guard let s = session else { inFlight -= 1; return }
        var props: CFDictionary? = nil
        if forceKeyFrame {                                     // ring was cleared for lack of a keyframe (see trim)
            forceKeyFrame = false
            props = [kVTEncodeFrameOptionKey_ForceKeyFrame as String: true] as CFDictionary
        }
        let status = VTCompressionSessionEncodeFrame(s, imageBuffer: frame, presentationTimeStamp: pts,
                                                     duration: .invalid, frameProperties: props, infoFlagsOut: nil) {
            [weak self] status, _, sb in
            guard let self else { return }
            self.q.async {
                guard gen == self.generation else { return }
                self.inFlight -= 1
                guard status == noErr, let sb, self.enabled else { return }
                self.store(video: sb)
            }
        }
        if status != noErr { inFlight -= 1 }
    }

    /// Game audio from the capture session's audio data output.
    func appendAudio(_ sb: CMSampleBuffer) {
        guard enabled, let copy = Self.deepCopyAudio(sb) else { return }
        q.async {
            guard self.enabled, !self.video.isEmpty else { return }   // audio only once video has started
            let pts = CMSampleBufferGetPresentationTimeStamp(copy)
            let n = CMSampleBufferGetTotalSampleSize(copy)
            self.audio.append(Entry(sb: copy, pts: pts, key: true, bytes: n))
            self.bytes += n
            self.trim()
        }
    }

    // MARK: Save

    /// Muxes a snapshot of the ring into ~/Movies/Flux/"Flux Replay <stamp>.mov". Never blocks capture.
    func save(_ done: @escaping (URL?) -> Void) {
        q.async {
            // One save at a time: every queued save pins its own snapshot of the ring (up to the 600 MB cap each).
            guard !self.saving else { vlog("replay: save already in progress — ignored"); DispatchQueue.main.async { done(nil) }; return }
            let v = self.video, a = self.audio
            let need = Int64(self.bytes) + 300_000_000            // AAC is smaller than LPCM; keep 300 MB headroom
            if let free = Recorder.freeBytes(), free < need {
                vlog("replay: not saving — only \(free / 1_000_000) MB free, need ~\(need / 1_000_000) MB")
                DispatchQueue.main.async { done(nil) }
                return
            }
            self.saving = true
            self.saveQ.async {
                let url = Self.write(video: v, audio: a)
                self.q.async { self.saving = false }
                DispatchQueue.main.async { done(url) }
            }
        }
    }

    /// How many seconds are currently buffered (for the UI).
    var bufferedSeconds: Double {
        q.sync {
            guard let f = video.first, let l = video.last else { return 0 }
            return CMTimeSubtract(l.pts, f.pts).seconds
        }
    }

    // MARK: Ring

    private func store(video sb: CMSampleBuffer) {
        var key = true
        if let arr = CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: false) as? [[CFString: Any]],
           let first = arr.first, let notSync = first[kCMSampleAttachmentKey_NotSync] as? Bool {
            key = !notSync
        }
        if video.isEmpty && !key { return }                       // ring must start on a keyframe
        let n = CMSampleBufferGetTotalSampleSize(sb)
        video.append(Entry(sb: sb, pts: CMSampleBufferGetPresentationTimeStamp(sb), key: key, bytes: n))
        bytes += n
        trim()
    }

    /// Keep >= `seconds` of video starting on a keyframe; enforce the memory cap oldest-first.
    private func trim() {
        guard let last = video.last else { return }
        let keep = Double(max(5, seconds))
        // Newest keyframe that still leaves >= `keep` seconds after it.
        var cut = 0
        for (i, e) in video.enumerated() where e.key {
            if CMTimeSubtract(last.pts, e.pts).seconds >= keep { cut = i } else { break }
        }
        dropVideo(upTo: cut)
        // Memory cap: drop whole GOPs from the front.
        while bytes > memoryCapBytes, video.count > 1 {
            guard let next = video.indices.dropFirst().first(where: { video[$0].key }) else {
                // No second keyframe to cut at (encoder stopped emitting them): the ring could only grow.
                // Start over and ask the encoder for a keyframe so it stays strictly bounded.
                vlog("replay: over memory cap with no keyframe to cut at — clearing ring")
                video.removeAll(); audio.removeAll(); bytes = 0
                forceKeyFrame = true
                break
            }
            dropVideo(upTo: next)
        }
        if let start = video.first?.pts {
            var dropA = 0
            while dropA < audio.count, CMTimeCompare(audio[dropA].pts, start) < 0 { bytes -= audio[dropA].bytes; dropA += 1 }
            if dropA > 0 { audio.removeFirst(dropA) }
        }
        ringBytes = bytes
        if let f = video.first, let l = video.last { ringSeconds = CMTimeSubtract(l.pts, f.pts).seconds } else { ringSeconds = 0 }
    }

    private func dropVideo(upTo i: Int) {
        guard i > 0 else { return }
        for e in video[0..<i] { bytes -= e.bytes }
        video.removeFirst(i)
    }

    private func teardown() {
        if let s = session {
            VTCompressionSessionCompleteFrames(s, untilPresentationTimeStamp: .invalid)
            VTCompressionSessionInvalidate(s)
        }
        session = nil; sessionSize = (0, 0)
        video.removeAll(); audio.removeAll(); bytes = 0
        lastIn = .invalid; inFlight = 0
        generation &+= 1
        ringBytes = 0; ringSeconds = 0
    }

    // MARK: Encoder

    private func makeSession(_ w: Int, _ h: Int) -> Bool {
        var s: VTCompressionSession?
        let spec: [CFString: Any] = [kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: true,
                                     kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: true]
        let st = VTCompressionSessionCreate(allocator: kCFAllocatorDefault, width: Int32(w), height: Int32(h),
                                            codecType: kCMVideoCodecType_HEVC, encoderSpecification: spec as CFDictionary,
                                            imageBufferAttributes: nil, compressedDataAllocator: nil,
                                            outputCallback: nil, refcon: nil, compressionSessionOut: &s)
        guard st == noErr, let s else {
            vlog("replay: encoder create failed \(st) — retrying in 5 s")
            retryAfter = CFAbsoluteTimeGetCurrent() + 5
            return false
        }
        let bitrate = max(6_000_000, min(60_000_000, w * h * 8))       // ~17 Mbit/s at 1080p (≤ 60 fps real frames)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanTrue)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality, value: kCFBooleanTrue)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_MaximizePowerEfficiency, value: kCFBooleanTrue)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_ProfileLevel, value: kVTProfileLevel_HEVC_Main_AutoLevel)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_AverageBitRate, value: NSNumber(value: bitrate))
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, value: NSNumber(value: 1.0))
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_ExpectedFrameRate, value: NSNumber(value: 60))
        VTCompressionSessionPrepareToEncodeFrames(s)
        session = s; sessionSize = (w, h)
        vlog("replay: encoder \(w)x\(h) \(bitrate / 1_000_000) Mbit/s, \(seconds) s")
        return true
    }

    /// Mixed 8/10-bit frames → 420v (same as Recorder.normalize).
    private func normalize(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        let k = "\(w)x\(h)"
        if pool == nil || poolKey != k {
            var p: CVPixelBufferPool?
            CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 10] as CFDictionary, [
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

    // MARK: Helpers

    /// Capture audio buffers come from a small pool: copy the bytes so holding them for minutes is safe.
    private static func deepCopyAudio(_ sb: CMSampleBuffer) -> CMSampleBuffer? {
        guard let src = CMSampleBufferGetDataBuffer(sb), let fd = CMSampleBufferGetFormatDescription(sb) else { return nil }
        var bb: CMBlockBuffer?
        guard CMBlockBufferCreateContiguous(allocator: kCFAllocatorDefault, sourceBuffer: src, blockAllocator: kCFAllocatorDefault,
                                            customBlockSource: nil, offsetToData: 0, dataLength: 0,
                                            flags: kCMBlockBufferAlwaysCopyDataFlag, blockBufferOut: &bb) == noErr,
              let bb else { return nil }
        var tCount: CMItemCount = 0
        CMSampleBufferGetSampleTimingInfoArray(sb, entryCount: 0, arrayToFill: nil, entriesNeededOut: &tCount)
        var timings = [CMSampleTimingInfo](repeating: CMSampleTimingInfo(), count: max(tCount, 1))
        CMSampleBufferGetSampleTimingInfoArray(sb, entryCount: tCount, arrayToFill: &timings, entriesNeededOut: &tCount)
        var sCount: CMItemCount = 0
        CMSampleBufferGetSampleSizeArray(sb, entryCount: 0, arrayToFill: nil, entriesNeededOut: &sCount)
        var sizes = [Int](repeating: 0, count: max(sCount, 1))
        CMSampleBufferGetSampleSizeArray(sb, entryCount: sCount, arrayToFill: &sizes, entriesNeededOut: &sCount)
        var out: CMSampleBuffer?
        let st = CMSampleBufferCreate(allocator: kCFAllocatorDefault, dataBuffer: bb, dataReady: true,
                                      makeDataReadyCallback: nil, refcon: nil, formatDescription: fd,
                                      sampleCount: CMSampleBufferGetNumSamples(sb),
                                      sampleTimingEntryCount: tCount, sampleTimingArray: &timings,
                                      sampleSizeEntryCount: sCount, sampleSizeArray: &sizes,
                                      sampleBufferOut: &out)
        return st == noErr ? out : nil
    }

    /// Copy of `sb` with every timestamp shifted back by `base`.
    private static func retimed(_ sb: CMSampleBuffer, base: CMTime) -> CMSampleBuffer? {
        var n: CMItemCount = 0
        CMSampleBufferGetSampleTimingInfoArray(sb, entryCount: 0, arrayToFill: nil, entriesNeededOut: &n)
        var t = [CMSampleTimingInfo](repeating: CMSampleTimingInfo(), count: max(n, 1))
        CMSampleBufferGetSampleTimingInfoArray(sb, entryCount: n, arrayToFill: &t, entriesNeededOut: &n)
        if n == 0 {
            t = [CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: CMSampleBufferGetPresentationTimeStamp(sb),
                                    decodeTimeStamp: .invalid)]
            n = 1
        }
        for i in 0..<n {
            t[i].presentationTimeStamp = CMTimeSubtract(t[i].presentationTimeStamp, base)
            if t[i].decodeTimeStamp.isValid { t[i].decodeTimeStamp = CMTimeSubtract(t[i].decodeTimeStamp, base) }
        }
        var out: CMSampleBuffer?
        guard CMSampleBufferCreateCopyWithNewTiming(allocator: kCFAllocatorDefault, sampleBuffer: sb,
                                                    sampleTimingEntryCount: n, sampleTimingArray: &t,
                                                    sampleBufferOut: &out) == noErr else { return nil }
        return out
    }

    private static func write(video: [Entry], audio: [Entry]) -> URL? {
        guard let first = video.first, let fd = CMSampleBufferGetFormatDescription(first.sb) else { return nil }
        let url = Recorder.moviesFolder.appendingPathComponent("Flux Replay \(Recorder.stamp()).mov")
        guard let w = try? AVAssetWriter(outputURL: url, fileType: .mov) else { return nil }
        let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: fd)   // passthrough HEVC
        vIn.expectsMediaDataInRealTime = false
        guard w.canAdd(vIn) else { return nil }
        w.add(vIn)
        var aIn: AVAssetWriterInput? = nil
        if !audio.isEmpty {
            let a = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVNumberOfChannelsKey: 2, AVSampleRateKey: 48000, AVEncoderBitRateKey: 256_000,
            ])
            a.expectsMediaDataInRealTime = false
            if w.canAdd(a) { w.add(a); aIn = a }
        }
        guard w.startWriting() else { vlog("replay: writer failed \(w.error?.localizedDescription ?? "")"); return nil }
        w.startSession(atSourceTime: .zero)
        let base = first.pts

        // Let AVAssetWriter pull each track when it's ready (it handles interleaving itself).
        let audioEntries = audio.filter { CMTimeCompare($0.pts, base) >= 0 }
        let group = DispatchGroup()
        func pump(_ input: AVAssetWriterInput, _ entries: [Entry], _ label: String) {
            group.enter()
            var i = 0
            var finished = false
            let q = DispatchQueue(label: "flux.replay.\(label)")
            input.requestMediaDataWhenReady(on: q) {
                guard !finished else { return }
                while input.isReadyForMoreMediaData {
                    if w.status != .writing {
                        // Failed (disk full…) or cancelled after a timeout: append/markAsFinished would raise.
                        finished = true; group.leave(); return
                    }
                    if i >= entries.count {
                        finished = true; input.markAsFinished(); group.leave(); return
                    }
                    if let smp = retimed(entries[i].sb, base: base), !input.append(smp) {
                        finished = true; input.markAsFinished(); group.leave(); return
                    }
                    i += 1
                }
            }
        }
        pump(vIn, video, "video")
        if let aIn { pump(aIn, audioEntries, "audio") }
        // A writer that fails midway stops asking for data. Bound both waits, so it can't hang the save queue while pinning a
        // snapshot of the ring.
        if group.wait(timeout: .now() + 90) == .timedOut {
            vlog("replay: writer stalled (status \(w.status.rawValue) \(w.error?.localizedDescription ?? "")) — cancelling")
            if w.status == .writing { w.cancelWriting() }
            try? FileManager.default.removeItem(at: url)
            return nil
        }
        if w.status == .writing {
            let sema = DispatchSemaphore(value: 0)
            w.finishWriting { sema.signal() }
            if sema.wait(timeout: .now() + 30) == .timedOut { vlog("replay: finishWriting timed out") }
        }
        let span = video.last.map { CMTimeSubtract($0.pts, base).seconds } ?? 0
        vlog(String(format: "replay saved: %@ status=%ld %.1f s, %ld video, %ld audio", url.lastPathComponent, w.status.rawValue, span, video.count, audio.count))
        if w.status != .completed { try? FileManager.default.removeItem(at: url); return nil }
        return url
    }
}
