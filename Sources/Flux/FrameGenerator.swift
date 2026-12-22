import Foundation
import CoreMedia
import CoreVideo
import VideoToolbox

enum FrameGenError: LocalizedError {
    case unsupported(String)
    case setup(String)
    case processing(String)

    var errorDescription: String? {
        switch self {
        case .unsupported(let s): return "not supported (\(s))"
        case .setup(let s): return "setup failed (\(s))"
        case .processing(let s): return s
        }
    }
}

/// Wraps Apple's VideoToolbox ML video effects (macOS 26):
/// low-latency frame interpolation and low-latency super resolution.
final class FrameGenerator {
    static let preferredPixelFormat: OSType = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange

    struct Capabilities {
        var interpolation: Bool
        var upscale: Bool
        var maxGeneratedFrames: Int
    }

    struct Output {
        var generated: [CVPixelBuffer]      // in time order, between previous and current
        var current: CVPixelBuffer?         // upscaled current frame, if upscaling
        var srError: String?                // upscaling failed (frame gen still fine)
    }

    static func capabilities() -> Capabilities {
        let fi = VTLowLatencyFrameInterpolationConfiguration.isSupported
        let sr = VTLowLatencySuperResolutionScalerConfiguration.isSupported
        // The Metal engine works on any Apple silicon Mac, so frame gen is always available.
        return Capabilities(interpolation: true || fi, upscale: sr, maxGeneratedFrames: 3)
    }

    private let work = DispatchQueue(label: "flux.framegen", qos: .userInteractive)

    enum Engine: Int { case metal = 0, apple = 1, metalFX = 2, appleFlow = 3, appleHQ = 4 }
    private lazy var metalFXEngine: MetalFXEngine? = metal.flatMap { MetalFXEngine(device: $0.metalDevice) }
    private lazy var appleFlowEngine: VTOpticalFlowEngine? = metal.flatMap { VTOpticalFlowEngine(device: $0.metalDevice) }
    private lazy var appleHQEngine: VTRateConversionEngine? = VTRateConversionEngine()
    private var engineWarned = Set<Int>()
    /// Seconds between the two real frames of the current request (set by the pipeline).
    var lastGap: Float = 1.0 / 30.0
    /// Can this engine predict ahead (needed for Low lag / Ultra)?
    static func predicts(_ e: Engine) -> Bool { e == .metal || e == .appleFlow }
    /// Which interpolator to use. Set from the pipeline queue.
    var engine: Engine = .metal
    private lazy var metal: MetalInterpolator? = MetalInterpolator()
    var metalAvailable: Bool { metal != nil }
    var lastGPUms: Double { metal?.lastGPUms ?? 0 }
    var lastGenWallMs: Double { metal?.lastWallMs ?? 0 }
    /// Heavier, higher-quality GPU frame gen (used when plugged in).
    var highPerformance = false { didSet { metal?.highPerformance = highPerformance } }
    var strictness: Float = 1.6 { didSet { metal?.strictness = strictness } }

    private var hud: HUDMask?
    /// HUD protection: zones (normalized, top-left origin) + automatic static-HUD detection. Applied on the work queue.
    func setHUD(zones: [CGRect], auto: Bool) {
        work.async {
            guard let m = self.metal else { return }
            if self.hud == nil {
                self.hud = HUDMask(device: m.metalDevice)
                vlog(self.hud == nil ? "HUD mask: failed to start" : "HUD mask ready")
                if let h = self.hud {
                    m.hudEncoder = { cb, p, c, f in
                        h.encode(cb, prevLumaHalf: p, curLumaHalf: c, flowHalf: f)
                        return h.currentMask
                    }
                }
            }
            self.hud?.zones = zones
            self.hud?.autoDetect = auto
        }
    }

    /// Picture pass (deband / levels / saturation) on one frame. Returns nil when nothing to do or unsupported.
    func postSync(_ pb: CVPixelBuffer, _ post: PostSettings) -> CVPixelBuffer? {
        guard post.active, let m = metal, MetalInterpolator.supports(pb) else { return nil }
        return try? m.postProcess(pb, post)
    }

    /// Resolution frame generation runs at (1.0 = full, 0.5 = half). Set from the pipeline queue.
    var scale: Double = 0.5

    // Scaling for reduced-resolution interpolation
    private var transfer: VTPixelTransferSession?
    private var smallSrcPool: CVPixelBufferPool?
    private var fullOutPool: CVPixelBufferPool?
    private var scaleKey = ""

    // Interpolation session
    private var fiProcessor: VTFrameProcessor?
    private var fiKey: String = ""
    private var fiPool: CVPixelBufferPool?

    // Super-resolution session
    private var srProcessor: VTFrameProcessor?
    private var srKey: String = ""
    private var srPool: CVPixelBufferPool?

    func reset() {
        work.async {
            self.fiProcessor?.endSession(); self.fiProcessor = nil; self.fiKey = ""; self.fiPool = nil
            self.srProcessor?.endSession(); self.srProcessor = nil; self.srKey = ""; self.srPool = nil
            self.smallSrcPool = nil; self.fullOutPool = nil; self.scaleKey = ""
            self.metal?.reset()
            self.hud?.reset()
        }
    }

    func process(previous: CVPixelBuffer?, current: CVPixelBuffer, generatedCount: Int, upscale: Bool,
                 extrapolate: Bool = false, post: PostSettings = PostSettings(), phases explicitPhases: [Float]? = nil,
                 callbackQueue: DispatchQueue, completion: @escaping (Result<Output, Error>) -> Void) {
        work.async {
            // Alternative engines (fall back to the GPU engine if they can't do this request).
            if self.engine != .metal && self.engine != .apple, !upscale, let previous, generatedCount > 0,
               let m = self.metal, MetalInterpolator.supports(current) {
                let n = Float(generatedCount + 1)
                let phases = explicitPhases ?? (1...generatedCount).map { extrapolate ? 1 + Float($0) / n : Float($0) / n }
                func viaPost(_ frames: [CVPixelBuffer]) -> Output {
                    guard post.active else { return Output(generated: frames, current: nil) }
                    return Output(generated: frames.map { (try? m.postProcess($0, post)) ?? $0 },
                                  current: extrapolate ? nil : (try? m.postProcess(current, post)))
                }
                var r: Result<Output, Error>? = nil
                switch self.engine {
                case .metalFX:
                    if let e = self.metalFXEngine, !extrapolate, phases.count == 1, abs(phases[0] - 0.5) < 0.02 {
                        e.deltaTime = self.lastGap
                        e.hudMask = self.hud?.currentMask
                        r = Result { viaPost(try e.generate(previous: previous, current: current, phases: phases, extrapolate: false,
                                                             flowProvider: { p, c, cb in try m.encodeMotion(previous: p, current: c, into: cb) })) }
                    }
                case .appleFlow:
                    if let e = self.appleFlowEngine {
                        r = Result { viaPost(try e.generate(previous: previous, current: current, phases: phases, extrapolate: extrapolate)) }
                    }
                case .appleHQ:
                    if let e = self.appleHQEngine, !extrapolate {
                        r = Result { viaPost(try e.generate(previous: previous, current: current, phases: phases, extrapolate: false)) }
                    }
                default: break
                }
                if let r, case .success = r { callbackQueue.async { completion(r) }; return }
                if !self.engineWarned.contains(self.engine.rawValue) {
                    self.engineWarned.insert(self.engine.rawValue)
                    if let r, case .failure(let e) = r { vlog("engine \(self.engine) failed: \(e) — using GPU engine") }
                    else { vlog("engine \(self.engine) can't do this request (extrap=\(extrapolate) phases=\(phases.count)) — using GPU engine") }
                }
            }

            // Fast path: our Metal frame generator (synchronous, a few ms, one GPU submission incl. picture pass).
            if self.engine != .apple, !upscale, let previous, generatedCount > 0,
               let m = self.metal, MetalInterpolator.supports(current) {
                let n = Float(generatedCount + 1)
                let phases = explicitPhases ?? (1...generatedCount).map { extrapolate ? 1 + Float($0) / n : Float($0) / n }
                let result: Result<Output, Error> = Result {
                    let r = try m.generate(previous: previous, current: current, phases: phases, extrapolate: extrapolate,
                                           post: post, includeCurrent: !extrapolate)
                    return Output(generated: r.frames, current: r.current)
                }
                callbackQueue.async { completion(result) }
                return
            }
            let sema = DispatchSemaphore(value: 0)
            var result: Result<Output, Error> = .failure(FrameGenError.processing("no result"))
            Task.detached(priority: .userInitiated) {
                do {
                    var out = Output(generated: [], current: nil)
                    if let previous, generatedCount > 0 {
                        out.generated = try await self.interpolate(previous: previous, current: current, count: generatedCount)
                    }
                    if upscale {
                        do {
                            let cur = try await self.superResolve(current)
                            var up: [CVPixelBuffer] = []
                            for f in out.generated { up.append(try await self.superResolve(f)) }
                            out.current = cur
                            out.generated = up
                        } catch {
                            out.srError = error.localizedDescription
                        }
                    }
                    if post.active, let m = self.metal {
                        out.generated = out.generated.map { (MetalInterpolator.supports($0) ? try? m.postProcess($0, post) : nil) ?? $0 }
                        if out.current == nil, MetalInterpolator.supports(current) { out.current = try? m.postProcess(current, post) }
                    }
                    result = .success(out)
                } catch {
                    result = .failure(error)
                }
                sema.signal()
            }
            sema.wait()
            callbackQueue.async { completion(result) }
        }
    }

    // MARK: Interpolation

    private func interpolate(previous: CVPixelBuffer, current: CVPixelBuffer, count: Int) async throws -> [CVPixelBuffer] {
        let fullW = CVPixelBufferGetWidth(current), fullH = CVPixelBufferGetHeight(current)
        let sc = min(1.0, max(0.25, scale))
        let w = sc < 1 ? (Int(Double(fullW) * sc) / 16) * 16 : fullW
        let h = sc < 1 ? (Int(Double(fullH) * sc) / 2) * 2 : fullH
        let scaled = (w != fullW || h != fullH)

        let key = "\(w)x\(h)x\(count)"
        if key != fiKey || fiProcessor == nil {
            fiProcessor?.endSession()
            guard let cfg = VTLowLatencyFrameInterpolationConfiguration(frameWidth: w, frameHeight: h, numberOfInterpolatedFrames: count) else {
                throw FrameGenError.unsupported("\(w)×\(h), \(count) frames")
            }
            let p = VTFrameProcessor()
            do { try p.startSession(configuration: cfg) } catch { throw FrameGenError.setup(error.localizedDescription) }
            fiProcessor = p
            fiPool = try Self.makePool(cfg.destinationPixelBufferAttributes)
            smallSrcPool = scaled ? try Self.makePool(cfg.sourcePixelBufferAttributes) : nil
            fiKey = key
            vlog("FI session \(w)x\(h) count=\(count) src=\(cfg.sourcePixelBufferAttributes) dst=\(cfg.destinationPixelBufferAttributes)")
        }
        guard let p = fiProcessor, let pool = fiPool else { throw FrameGenError.setup("no session") }

        var srcBuf = current, prvBuf = previous
        if scaled {
            guard let small = smallSrcPool else { throw FrameGenError.setup("no scale pool") }
            srcBuf = try scaleCopy(current, pool: small)
            prvBuf = try scaleCopy(previous, pool: small)
        }

        guard let src = VTFrameProcessorFrame(buffer: srcBuf, presentationTimeStamp: CMTime(value: Int64(count + 1), timescale: Int32(count + 1))),
              let prv = VTFrameProcessorFrame(buffer: prvBuf, presentationTimeStamp: .zero) else {
            throw FrameGenError.processing("bad source frame")
        }
        var buffers: [CVPixelBuffer] = []
        var dests: [VTFrameProcessorFrame] = []
        for k in 1...count {
            let b = try Self.makeBuffer(pool)
            guard let f = VTFrameProcessorFrame(buffer: b, presentationTimeStamp: CMTime(value: Int64(k), timescale: Int32(count + 1))) else {
                throw FrameGenError.processing("bad destination frame")
            }
            buffers.append(b); dests.append(f)
        }
        let phases: [Float] = (1...count).map { Float($0) / Float(count + 1) }
        guard let params = VTLowLatencyFrameInterpolationParameters(sourceFrame: src, previousFrame: prv,
                                                                    interpolationPhase: phases, destinationFrames: dests) else {
            throw FrameGenError.processing("bad parameters")
        }
        try await p.process(parameters: params)

        guard scaled else { return buffers }
        // Bring generated frames back to full size so every displayed frame matches.
        let fk = "\(fullW)x\(fullH)"
        if fullOutPool == nil || scaleKey != fk {
            fullOutPool = try Self.makePool([
                kCVPixelBufferPixelFormatTypeKey as String: CVPixelBufferGetPixelFormatType(current),
                kCVPixelBufferWidthKey as String: fullW,
                kCVPixelBufferHeightKey as String: fullH,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            ])
            scaleKey = fk
        }
        return try buffers.map { try scaleCopy($0, pool: fullOutPool!) }
    }

    private func scaleCopy(_ src: CVPixelBuffer, pool: CVPixelBufferPool) throws -> CVPixelBuffer {
        if transfer == nil {
            var t: VTPixelTransferSession?
            VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &t)
            transfer = t
        }
        guard let t = transfer else { throw FrameGenError.setup("no transfer session") }
        let dst = try Self.makeBuffer(pool)
        let status = VTPixelTransferSessionTransferImage(t, from: src, to: dst)
        guard status == noErr else { throw FrameGenError.processing("scale failed (\(status))") }
        return dst
    }

    // MARK: Super resolution

    private func superResolve(_ frame: CVPixelBuffer) async throws -> CVPixelBuffer {
        let w = CVPixelBufferGetWidth(frame), h = CVPixelBufferGetHeight(frame)
        let key = "\(w)x\(h)"
        if key != srKey || srProcessor == nil {
            srProcessor?.endSession()
            let cfg = VTLowLatencySuperResolutionScalerConfiguration(frameWidth: w, frameHeight: h, scaleFactor: 2.0)
            if cfg.destinationPixelBufferAttributes.isEmpty {
                throw FrameGenError.unsupported("only works on smaller video than \(w)×\(h)")
            }
            let p = VTFrameProcessor()
            do { try p.startSession(configuration: cfg) } catch { throw FrameGenError.setup(error.localizedDescription) }
            srProcessor = p
            srPool = try Self.makePool(cfg.destinationPixelBufferAttributes)
            srKey = key
        }
        guard let p = srProcessor, let pool = srPool else { throw FrameGenError.setup("no SR session") }
        let dst = try Self.makeBuffer(pool)
        guard let s = VTFrameProcessorFrame(buffer: frame, presentationTimeStamp: .zero),
              let d = VTFrameProcessorFrame(buffer: dst, presentationTimeStamp: .zero) else {
            throw FrameGenError.processing("bad SR frame")
        }
        let params = VTLowLatencySuperResolutionScalerParameters(sourceFrame: s, destinationFrame: d)
        try await p.process(parameters: params)
        return dst
    }

    // MARK: Buffers

    private static func makePool(_ attrs: [String: Any]) throws -> CVPixelBufferPool {
        var pool: CVPixelBufferPool?
        let poolAttrs: [String: Any] = [kCVPixelBufferPoolMinimumBufferCountKey as String: 8]
        let status = CVPixelBufferPoolCreate(kCFAllocatorDefault, poolAttrs as CFDictionary, attrs as CFDictionary, &pool)
        guard status == kCVReturnSuccess, let pool else { throw FrameGenError.setup("pixel buffer pool \(status)") }
        return pool
    }

    private static func makeBuffer(_ pool: CVPixelBufferPool) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb)
        guard status == kCVReturnSuccess, let pb else { throw FrameGenError.processing("out of buffers (\(status))") }
        return pb
    }
}
