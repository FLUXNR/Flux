import Foundation
import CoreMedia
import CoreVideo
import VideoToolbox

/// High-quality ML frame interpolation with VideoToolbox's VTFrameRateConversion (macOS 26).
///
/// From the SDK header: interpolates between `sourceFrame` and `nextFrame` at any number of phases in (0, 1),
/// optionally with precomputed optical flow. It cannot extrapolate, and it needs the *next* real frame, so it only fits
/// the "Smooth" latency mode. Heavier than the low-latency interpolator; `scale` < 1 runs it at reduced resolution
/// and scales the generated frames back up.
final class VTRateConversionEngine {
    private let lock = NSLock()
    private var processor: VTFrameProcessor?
    private var config: VTFrameRateConversionConfiguration?
    private var key = ""
    private var srcPool: CVPixelBufferPool?
    private var dstPool: CVPixelBufferPool?
    private var fullPool: CVPixelBufferPool?
    private var transfer: VTPixelTransferSession?
    private var lastNext: CVPixelBuffer?

    /// Resolution the model runs at (1 = full, 0.5 = half). Changing it restarts the session on the next frame.
    var scale: Double = 1.0
    /// .quality is noticeably slower; .normal is the sensible default for live video.
    var preferQuality = false
    var lastMs: Double = 0

    static var isSupported: Bool { VTFrameRateConversionConfiguration.isSupported }

    init?() {
        guard Self.isSupported else { return nil }
    }

    func reset() {
        lock.lock(); defer { lock.unlock() }
        lastNext = nil
    }

    func generate(previous: CVPixelBuffer, current: CVPixelBuffer, phases: [Float], extrapolate: Bool) throws -> [CVPixelBuffer] {
        guard !extrapolate else { throw FrameGenError.unsupported("frame rate conversion can't predict ahead") }
        guard !phases.isEmpty, phases.allSatisfy({ $0 > 0 && $0 < 1 }) else { throw FrameGenError.unsupported("phases must be between 0 and 1") }
        lock.lock(); defer { lock.unlock() }
        let t0 = CFAbsoluteTimeGetCurrent()

        let fullW = CVPixelBufferGetWidth(current), fullH = CVPixelBufferGetHeight(current)
        let sc = min(1.0, max(0.25, scale))
        let w = sc < 1 ? (Int(Double(fullW) * sc) / 16) * 16 : fullW
        let h = sc < 1 ? (Int(Double(fullH) * sc) / 2) * 2 : fullH
        try prepare(width: w, height: h, fullWidth: fullW, fullHeight: fullH, format: CVPixelBufferGetPixelFormatType(current))
        guard let processor, let config, let srcPool, let dstPool else { throw FrameGenError.setup("rate conversion not ready") }

        // Inputs in the processor's required format/size.
        let scaled = (w != fullW || h != fullH)
        let a = scaled ? try EngineSupport.transferCopy(previous, pool: srcPool, transfer: &transfer)
                       : try EngineSupport.conform(previous, attrs: config.sourcePixelBufferAttributes, pool: srcPool, transfer: &transfer)
        let b = scaled ? try EngineSupport.transferCopy(current, pool: srcPool, transfer: &transfer)
                       : try EngineSupport.conform(current, attrs: config.sourcePixelBufferAttributes, pool: srcPool, transfer: &transfer)

        let n = Int32(1000)
        guard let fa = VTFrameProcessorFrame(buffer: a, presentationTimeStamp: CMTime(value: 0, timescale: n)),
              let fb = VTFrameProcessorFrame(buffer: b, presentationTimeStamp: CMTime(value: Int64(n), timescale: n)) else {
            throw FrameGenError.processing("bad source frames")
        }
        var outs: [CVPixelBuffer] = []
        var dests: [VTFrameProcessorFrame] = []
        for t in phases {
            let d = try EngineSupport.buffer(from: dstPool)
            guard let f = VTFrameProcessorFrame(buffer: d, presentationTimeStamp: CMTime(value: Int64(Float(n) * t), timescale: n)) else {
                throw FrameGenError.processing("bad destination frame")
            }
            outs.append(d); dests.append(f)
        }
        let mode: VTFrameRateConversionParameters.SubmissionMode = (lastNext != nil && lastNext! === previous) ? .sequential : .random
        guard let params = VTFrameRateConversionParameters(sourceFrame: fa, nextFrame: fb, opticalFlow: nil,
                                                           interpolationPhase: phases, submissionMode: mode,
                                                           destinationFrames: dests) else {
            throw FrameGenError.processing("bad rate conversion parameters")
        }
        try EngineSupport.vtProcess(processor, params)
        lastNext = current

        // Back to the source's format/size so every displayed frame matches.
        let srcFmt = CVPixelBufferGetPixelFormatType(current)
        let needsConvert = scaled || outs.contains { CVPixelBufferGetPixelFormatType($0) != srcFmt }
        if needsConvert, let fullPool {
            outs = try outs.map { try EngineSupport.transferCopy($0, pool: fullPool, transfer: &transfer) }
        }
        outs.forEach { CVBufferPropagateAttachments(current, $0); EngineSupport.tagColor($0) }
        lastMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000
        return outs
    }

    private func prepare(width w: Int, height h: Int, fullWidth: Int, fullHeight: Int, format: OSType) throws {
        let k = "\(w)x\(h)x\(fullWidth)x\(fullHeight)x\(format)x\(preferQuality)"
        guard k != key else { return }
        processor?.endSession()
        guard let cfg = VTFrameRateConversionConfiguration(frameWidth: w, frameHeight: h, usePrecomputedFlow: false,
                                                           qualityPrioritization: preferQuality ? .quality : .normal,
                                                           revision: VTFrameRateConversionConfiguration.defaultRevision) else {
            throw FrameGenError.unsupported("frame rate conversion at \(w)×\(h)")
        }
        let p = VTFrameProcessor()
        do { try p.startSession(configuration: cfg) } catch { throw FrameGenError.setup("rate conversion session: \(error.localizedDescription)") }
        processor = p
        config = cfg
        srcPool = try EngineSupport.makePool(cfg.sourcePixelBufferAttributes, width: w, height: h)
        dstPool = try EngineSupport.makePool(cfg.destinationPixelBufferAttributes, width: w, height: h)
        fullPool = try EngineSupport.makePool(width: fullWidth, height: fullHeight, format: format, minimum: 10)
        lastNext = nil
        key = k
        vlog("VT frame rate conversion ready \(w)x\(h) (\(preferQuality ? "quality" : "normal")) src=\(EngineSupport.pixelFormats(in: cfg.sourcePixelBufferAttributes)) dst=\(EngineSupport.pixelFormats(in: cfg.destinationPixelBufferAttributes))")
    }
}
