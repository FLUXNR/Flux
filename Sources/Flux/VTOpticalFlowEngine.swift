import Foundation
import Metal
import CoreMedia
import CoreVideo
import QuartzCore
import VideoToolbox

/// Frame generation using VideoToolbox's optical flow (VTOpticalFlowConfiguration — Apple's hardware/ANE-assisted flow)
/// for motion, and a Metal warp kernel for the actual frame.
///
/// From the SDK header (VTFrameProcessor_OpticalFlow.h): you give a source frame and the next frame and get back a
/// VTFrameProcessorOpticalFlow holding a *forward* (source→next) and a *backward* (next→source) flow pixel buffer,
/// allocated by us from `destinationPixelBufferAttributes`. The header doesn't document units/sign or flow resolution,
/// so on the first use we calibrate with a synthetic 8-px shift and derive the scale and sign for each direction.
///
/// Supports interpolation (0 < t < 1, bidirectional, occlusion-aware) and extrapolation (t > 1, "low lag": warp the
/// newest frame along the backward flow, forward/backward consistency as confidence).
final class VTOpticalFlowEngine {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var cache: CVMetalTextureCache?
    private let psWarp: MTLComputePipelineState
    private let lock = NSLock()

    private var processor: VTFrameProcessor?
    private var config: VTOpticalFlowConfiguration?
    private var key = ""
    private var srcPool: CVPixelBufferPool?
    private var flowPool: CVPixelBufferPool?
    private var outPool: CVPixelBufferPool?
    private var transfer: VTPixelTransferSession?
    private var lastNext: CVPixelBuffer?          // for Sequential submission mode
    private var fScale: Float = 1, bScale: Float = 1   // multiply raw flow values → source-frame pixels (sign included)
    private var calibrated = false

    var hudMask: MTLTexture?
    var strictness: Float = 1.6
    var lastGPUms: Double = 0
    var lastFlowMs: Double = 0

    static var isSupported: Bool { VTOpticalFlowConfiguration.isSupported }

    init?(device: MTLDevice) {
        guard Self.isSupported, let q = device.makeCommandQueue() else { return nil }
        self.device = device
        queue = q
        do {
            let lib = try device.makeLibrary(source: Self.shaderSource, options: nil)
            guard let f = lib.makeFunction(name: "ofWarp") else { throw FrameGenError.setup("missing ofWarp") }
            psWarp = try device.makeComputePipelineState(function: f)
        } catch {
            vlog("VT optical flow engine shader compile failed: \(error)")
            return nil
        }
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
    }

    func reset() {
        lock.lock(); defer { lock.unlock() }
        lastNext = nil
    }

    func generate(previous: CVPixelBuffer, current: CVPixelBuffer, phases: [Float], extrapolate: Bool) throws -> [CVPixelBuffer] {
        guard EngineSupport.is420(current), EngineSupport.is420(previous) else { throw FrameGenError.unsupported("pixel format") }
        lock.lock(); defer { lock.unlock() }
        let w = CVPixelBufferGetWidth(current), h = CVPixelBufferGetHeight(current)
        try prepare(width: w, height: h, format: CVPixelBufferGetPixelFormatType(current))
        guard let processor, let config, let srcPool, let flowPool, let outPool, let cache else {
            throw FrameGenError.setup("optical flow not ready")
        }
        if !calibrated { calibrate(processor: processor, config: config, srcPool: srcPool, flowPool: flowPool) }

        // 1. Optical flow prev → cur (hardware).
        let t0 = CACurrentMediaTime()
        let a = try EngineSupport.conform(previous, attrs: config.sourcePixelBufferAttributes, pool: srcPool, transfer: &transfer)
        let b = try EngineSupport.conform(current, attrs: config.sourcePixelBufferAttributes, pool: srcPool, transfer: &transfer)
        let fwd = try EngineSupport.buffer(from: flowPool), bwd = try EngineSupport.buffer(from: flowPool)
        guard let flow = VTFrameProcessorOpticalFlow(forwardFlow: fwd, backwardFlow: bwd),
              let fa = VTFrameProcessorFrame(buffer: a, presentationTimeStamp: .zero),
              let fb = VTFrameProcessorFrame(buffer: b, presentationTimeStamp: CMTime(value: 1, timescale: 30)) else {
            throw FrameGenError.processing("bad optical flow frames")
        }
        let mode: VTOpticalFlowParameters.SubmissionMode = (lastNext != nil && lastNext! === previous) ? .sequential : .random
        guard let params = VTOpticalFlowParameters(sourceFrame: fa, nextFrame: fb, submissionMode: mode, destinationOpticalFlow: flow) else {
            throw FrameGenError.processing("bad optical flow parameters")
        }
        try EngineSupport.vtProcess(processor, params)
        lastNext = current
        lastFlowMs = (CACurrentMediaTime() - t0) * 1000

        // 2. Warp on the GPU.
        guard let cb = queue.makeCommandBuffer() else { throw FrameGenError.setup("command buffer") }
        var keep: [CVMetalTexture] = []
        let flowFmt: MTLPixelFormat = CVPixelBufferGetPixelFormatType(fwd) == kCVPixelFormatType_TwoComponent32Float ? .rg32Float : .rg16Float
        let fT = try EngineSupport.texture(fwd, plane: 0, format: flowFmt, cache: cache, keep: &keep)
        let bT = try EngineSupport.texture(bwd, plane: 0, format: flowFmt, cache: cache, keep: &keep)
        let pY = try EngineSupport.texture(previous, plane: 0, format: .r8Unorm, cache: cache, keep: &keep)
        let pC = try EngineSupport.texture(previous, plane: 1, format: .rg8Unorm, cache: cache, keep: &keep)
        let cY = try EngineSupport.texture(current, plane: 0, format: .r8Unorm, cache: cache, keep: &keep)
        let cC = try EngineSupport.texture(current, plane: 1, format: .rg8Unorm, cache: cache, keep: &keep)
        let hud = hudMask ?? zeroTexture()

        var outs: [CVPixelBuffer] = []
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(psWarp)
        enc.setTexture(fT, index: 2); enc.setTexture(bT, index: 3); enc.setTexture(hud, index: 5)
        for t in phases {
            let out = try EngineSupport.buffer(from: outPool)
            EngineSupport.tagColor(out)
            CVBufferPropagateAttachments(current, out)
            let oY = try EngineSupport.texture(out, plane: 0, format: .r8Unorm, cache: cache, keep: &keep)
            let oC = try EngineSupport.texture(out, plane: 1, format: .rg8Unorm, cache: cache, keep: &keep)
            for (src0, src1, dst) in [(pY, cY, oY), (pC, cC, oC)] {
                var p = WarpParams(t: t, extrap: extrapolate ? 1 : 0, fScale: fScale, bScale: bScale,
                                   srcW: Float(w), srcH: Float(h), maxShift: 72.0 * Float(w) / 1920.0, strict: strictness)
                enc.setBytes(&p, length: MemoryLayout<WarpParams>.stride, index: 0)
                enc.setTexture(src0, index: 0); enc.setTexture(src1, index: 1); enc.setTexture(dst, index: 4)
                EngineSupport.dispatch(enc, psWarp, width: dst.width, height: dst.height)
            }
            outs.append(out)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        _ = keep
        if let e = cb.error { throw FrameGenError.processing("GPU: \(e.localizedDescription)") }
        lastGPUms = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        return outs
    }

    // MARK: Setup

    private struct WarpParams { var t: Float; var extrap: Int32; var fScale: Float; var bScale: Float
                                var srcW: Float; var srcH: Float; var maxShift: Float; var strict: Float }

    private var zero: MTLTexture?
    private func zeroTexture() -> MTLTexture {
        if let zero { return zero }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
        d.usage = [.shaderRead]
        let t = device.makeTexture(descriptor: d)!
        var b: UInt8 = 0
        t.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &b, bytesPerRow: 1)
        zero = t
        return t
    }

    private func prepare(width w: Int, height h: Int, format: OSType) throws {
        let k = "\(w)x\(h)x\(format)"
        guard k != key else { return }
        processor?.endSession()
        guard let cfg = VTOpticalFlowConfiguration(frameWidth: w, frameHeight: h, qualityPrioritization: .normal,
                                                   revision: VTOpticalFlowConfiguration.defaultRevision) else {
            throw FrameGenError.unsupported("optical flow at \(w)×\(h)")
        }
        let p = VTFrameProcessor()
        do { try p.startSession(configuration: cfg) } catch { throw FrameGenError.setup("optical flow session: \(error.localizedDescription)") }
        processor = p
        config = cfg
        srcPool = try EngineSupport.makePool(cfg.sourcePixelBufferAttributes, width: w, height: h)
        flowPool = try EngineSupport.makePool(cfg.destinationPixelBufferAttributes, width: w, height: h, minimum: 6)
        outPool = try EngineSupport.makePool(width: w, height: h, format: format, minimum: 10)
        lastNext = nil
        calibrated = false
        key = k
        vlog("VT optical flow ready \(w)x\(h) src=\(EngineSupport.pixelFormats(in: cfg.sourcePixelBufferAttributes)) flow=\(cfg.destinationPixelBufferAttributes)")
    }

    /// Feed a synthetic pattern and the same pattern shifted 8 px right; the forward flow should read +8 px.
    private func calibrate(processor: VTFrameProcessor, config: VTOpticalFlowConfiguration,
                           srcPool: CVPixelBufferPool, flowPool: CVPixelBufferPool) {
        calibrated = true
        let w = config.frameWidth, h = config.frameHeight
        do {
            let a = try EngineSupport.buffer(from: srcPool), b = try EngineSupport.buffer(from: srcPool)
            guard Self.fillPattern(a, shift: 0), Self.fillPattern(b, shift: 8) else {
                vlog("optical flow calibration: unsupported source format, assuming source-pixel units")
                return
            }
            let fwd = try EngineSupport.buffer(from: flowPool), bwd = try EngineSupport.buffer(from: flowPool)
            guard let flow = VTFrameProcessorOpticalFlow(forwardFlow: fwd, backwardFlow: bwd),
                  let fa = VTFrameProcessorFrame(buffer: a, presentationTimeStamp: .zero),
                  let fb = VTFrameProcessorFrame(buffer: b, presentationTimeStamp: CMTime(value: 1, timescale: 30)),
                  let params = VTOpticalFlowParameters(sourceFrame: fa, nextFrame: fb, submissionMode: .random, destinationOpticalFlow: flow)
            else { return }
            try EngineSupport.vtProcess(processor, params)
            let fx = Self.medianX(fwd), bx = Self.medianX(bwd)
            let fw = CVPixelBufferGetWidth(fwd)
            let fallback = Float(w) / Float(max(fw, 1))
            fScale = abs(fx) > 0.4 ? 8.0 / fx : fallback
            bScale = abs(bx) > 0.4 ? -8.0 / bx : -fallback
            vlog(String(format: "optical flow calibration: flow %dx%d (src %dx%d) fwd=%.2f bwd=%.2f → scale f=%.3f b=%.3f",
                        fw, CVPixelBufferGetHeight(fwd), w, h, fx, bx, fScale, bScale))
        } catch {
            vlog("optical flow calibration failed: \(error)")
        }
        lastNext = nil
    }

    /// Smooth, textured test image (420 bi-planar only), shifted right by `shift` pixels.
    private static func fillPattern(_ pb: CVPixelBuffer, shift: Int) -> Bool {
        guard EngineSupport.is420(pb) else { return false }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let yb = CVPixelBufferGetBaseAddressOfPlane(pb, 0), let cb = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return false }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let y = yb.assumingMemoryBound(to: UInt8.self)
        for row in 0..<h {
            for col in 0..<w {
                let x = Double(col - shift), yy = Double(row)
                let v = 128 + 45 * sin(x * 0.061 + yy * 0.023) * cos(yy * 0.047) + 35 * sin((x + 2 * yy) * 0.113) + 20 * cos(x * 0.21 - yy * 0.17)
                y[row * ys + col] = UInt8(max(20, min(235, v)))
            }
        }
        let cw = CVPixelBufferGetWidthOfPlane(pb, 1), ch = CVPixelBufferGetHeightOfPlane(pb, 1)
        let cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        let c = cb.assumingMemoryBound(to: UInt8.self)
        for row in 0..<ch { for col in 0..<(cw * 2) { c[row * cs + col] = 128 } }
        return true
    }

    /// Median horizontal flow over the central region of a 2-channel flow buffer (half or float).
    private static func medianX(_ pb: CVPixelBuffer) -> Float {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return 0 }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rowBytes = CVPixelBufferGetBytesPerRow(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        var xs: [Float] = []
        for row in stride(from: h / 4, to: 3 * h / 4, by: max(1, h / 40)) {
            for col in stride(from: w / 4, to: 3 * w / 4, by: max(1, w / 40)) {
                let p = base.advanced(by: row * rowBytes)
                if fmt == kCVPixelFormatType_TwoComponent32Float {
                    xs.append(p.assumingMemoryBound(to: Float.self)[col * 2])
                } else {
                    xs.append(Float(Float16(bitPattern: p.assumingMemoryBound(to: UInt16.self)[col * 2])))
                }
            }
        }
        guard !xs.isEmpty else { return 0 }
        xs.sort()
        return xs[xs.count / 2]
    }

    // MARK: Shader

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;
    constexpr sampler nlin(coord::normalized, address::clamp_to_edge, filter::linear);
    struct WarpParams { float t; int extrap; float fScale; float bScale; float srcW; float srcH; float maxShift; float strict; };

    inline float inside(float2 p, float2 sz) {
        return step(0.0, p.x) * step(0.0, p.y) * step(p.x, sz.x) * step(p.y, sz.y);
    }

    // F: forward flow (prev→cur), B: backward flow (cur→prev). After scaling: source-frame pixels.
    kernel void ofWarp(texture2d<float, access::sample> prevP [[texture(0)]],
                       texture2d<float, access::sample> curP  [[texture(1)]],
                       texture2d<float, access::sample> F     [[texture(2)]],
                       texture2d<float, access::sample> B     [[texture(3)]],
                       texture2d<float, access::write>  outP  [[texture(4)]],
                       texture2d<float, access::sample> hud   [[texture(5)]],
                       constant WarpParams& P [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outP.get_width() || gid.y >= outP.get_height()) return;
        float2 sz = float2(outP.get_width(), outP.get_height());
        float2 x = float2(gid) + 0.5;
        float2 toPlane = sz / float2(P.srcW, P.srcH);
        float protect = saturate(hud.sample(nlin, x / sz).r);
        float st = max(P.strict, 0.5);
        float tol = 1.5 * toPlane.x / st;          // fwd/bwd disagreement tolerated (plane px)
        float4 o;
        if (P.extrap != 0) {
            float k = P.t - 1.0;
            float2 b = B.sample(nlin, x / sz).xy * P.bScale * toPlane;          // cur pixel → where it was in prev
            float2 m = -b;                                                       // motion per frame at this pixel
            float2 b2 = B.sample(nlin, (x - k * m) / sz).xy * P.bScale * toPlane; // fixed-point: motion of what lands here
            float2 d = -k * b2;
            float len = length(d);
            if (len > P.maxShift) d *= P.maxShift / len;
            // Consistency: following b into prev, the forward flow should bring us back.
            float2 f = F.sample(nlin, (x + b) / sz).xy * P.fScale * toPlane;
            float conf = 1.0 - smoothstep(tol, tol * 3.0, length(f + b));
            conf *= 1.0 - smoothstep(48.0 * toPlane.x / st, 96.0 * toPlane.x / st, length(m));   // too fast → real frame
            conf *= (1.0 - protect);
            float2 p = x - d * conf;
            conf *= inside(p, sz);
            o = mix(curP.sample(nlin, x / sz), curP.sample(nlin, p / sz), conf);
        } else {
            float t = P.t;
            float2 f = F.sample(nlin, x / sz).xy * P.fScale * toPlane;
            float2 b = B.sample(nlin, x / sz).xy * P.bScale * toPlane;
            float2 pa = x - t * f;
            float2 pb = x - (1.0 - t) * b;
            // Visibility from forward/backward agreement at the sampled points.
            float2 ba = B.sample(nlin, (pa + f) / sz).xy * P.bScale * toPlane;
            float2 fb = F.sample(nlin, (pb + b) / sz).xy * P.fScale * toPlane;
            float visA = 1.0 - smoothstep(tol, tol * 3.0, length(f + ba));
            float visB = 1.0 - smoothstep(tol, tol * 3.0, length(b + fb));
            if (visA + visB < 0.2) { visA = 1.0; visB = 1.0; }
            float wa = (1.0 - t) * visA * inside(pa, sz);
            float wb = t * visB * inside(pb, sz);
            float ws = wa + wb;
            float4 A = prevP.sample(nlin, pa / sz), Bc = curP.sample(nlin, pb / sz);
            float4 warped = ws > 1e-3 ? (A * wa + Bc * wb) / ws : (t < 0.5 ? A : Bc);
            float4 fb0 = t < 0.5 ? prevP.sample(nlin, x / sz) : curP.sample(nlin, x / sz);
            float conf = (1.0 - protect) * step(1e-3, ws);
            o = mix(fb0, warped, conf);
        }
        outP.write(o, gid);
    }
    """
}
