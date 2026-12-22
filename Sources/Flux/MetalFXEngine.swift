import Foundation
import Metal
import MetalFX
import CoreVideo

/// Frame generation with Apple's MetalFX frame interpolator (the "frame generation" games use).
///
/// Header facts this file relies on (MTLFXFrameInterpolator.h, macOS 26/27 SDK on the user's Mac):
///  • ONE output per encode, between prevColorTexture and colorTexture; there is no phase/time input → 2× midpoint only.
///    It cannot extrapolate ("low lag"); callers fall back to the GPU engine.
///  • motionVectorScaleX/Y = 1 → each vector, in pixels, points from the pixel in colorTexture to where it was in
///    prevColorTexture (object moving +10,+10 → (-10,-10)), Metal coordinates with (0,0) top-left.
///  • shouldResetHistory = NO → prevColorTexture must hold what colorTexture held on the previous encode.
///  • outputTexture must use private storage. depthReversed defaults to YES (0 = far); we set NO and clear depth to 1.
///
/// Anti-flicker changes vs the first version (see FINDINGS.md):
///  1. Exact YCbCr→RGB→YCbCr round trip: no clamping (rgba16Float keeps out-of-gamut values), chroma upsampled by
///     replication and downsampled by a 2×2 box, so real content comes back bit-identical instead of slightly
///     softer/duller every other frame.
///  2. No MetalFX UI texture. HUD-mask areas and pixels that don't change between the two real frames are taken
///     straight from the real current frame in our final pass, so static areas can't shimmer between the
///     interpolator's resampled output and the sharp real frames.
///  3. deltaTime is clamped and settable per frame (set it to the real gap between the two input frames).
final class MetalFXEngine {
    /// Encodes pyramid + flow for (prev, cur) into `cb` and returns the half-res flow texture (rg16Float, vectors in
    /// half-res pixels, anchored at `cur`: prev(x - v) ≈ cur(x)).
    typealias FlowProvider = (_ previous: CVPixelBuffer, _ current: CVPixelBuffer, _ cb: MTLCommandBuffer) throws -> MTLTexture

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var cache: CVMetalTextureCache?
    private let psToRGB, psMotion, psFinalY, psFinalC: MTLComputePipelineState
    private let zeroR: MTLTexture
    private let lock = NSLock()

    private var interpolator: MTLFXFrameInterpolator?
    private var key = ""
    private var color: [MTLTexture] = []        // ping-pong rgba16Float: [current, previous] swap each frame
    private var curIndex = 0
    private var lastCurrent: CVPixelBuffer?
    private var motion: MTLTexture?
    private var depth: MTLTexture?
    private var output: MTLTexture?
    private var outPool: CVPixelBufferPool?

    /// Optional HUD mask (single channel, any size, 1 = protect). Protected pixels come from the real current frame.
    var hudMask: MTLTexture?
    var lastGPUms: Double = 0
    /// Time between the two input frames, seconds. Set it to the real gap each frame (default 1/30).
    var deltaTime: Float = 1.0 / 30.0
    /// Luma change (0..1) below which a pixel counts as static and is shown from the real frame (with a soft ramp).
    var staticThreshold: Float = 2.5 / 255.0

    static func isSupported(device: MTLDevice) -> Bool {
        MTLFXFrameInterpolatorDescriptor.supportsDevice(device)
    }

    init?(device: MTLDevice) {
        guard Self.isSupported(device: device), let q = device.makeCommandQueue() else { return nil }
        self.device = device
        queue = q
        do {
            let lib = try device.makeLibrary(source: Self.shaderSource, options: nil)
            func ps(_ n: String) throws -> MTLComputePipelineState {
                guard let f = lib.makeFunction(name: n) else { throw FrameGenError.setup("missing kernel \(n)") }
                return try device.makeComputePipelineState(function: f)
            }
            psToRGB = try ps("yuvToRGB"); psMotion = try ps("flowToMotion")
            psFinalY = try ps("finalY"); psFinalC = try ps("finalC")
        } catch {
            vlog("MetalFX engine shader compile failed: \(error)")
            return nil
        }
        let zd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
        zd.usage = [.shaderRead]
        zd.storageMode = .shared
        guard let z = device.makeTexture(descriptor: zd) else { return nil }
        var zero: UInt8 = 0
        z.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 1)
        zeroR = z
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
    }

    func reset() {
        lock.lock(); defer { lock.unlock() }
        lastCurrent = nil
    }

    private struct FinalParams { var vr: Int32; var staticLo: Float; var staticHi: Float; var pad: Float }

    func generate(previous: CVPixelBuffer, current: CVPixelBuffer, phases: [Float], extrapolate: Bool,
                  flowProvider: FlowProvider) throws -> [CVPixelBuffer] {
        guard !extrapolate else { throw FrameGenError.unsupported("MetalFX can't predict ahead; use the GPU engine for low lag") }
        guard phases.count == 1, abs(phases[0] - 0.5) < 0.02 else {
            throw FrameGenError.unsupported("MetalFX makes exactly one in-between frame (2×)")
        }
        guard EngineSupport.is420(current), EngineSupport.is420(previous) else { throw FrameGenError.unsupported("pixel format") }
        lock.lock(); defer { lock.unlock() }

        let w = CVPixelBufferGetWidth(current), h = CVPixelBufferGetHeight(current)
        try prepare(width: w, height: h, format: CVPixelBufferGetPixelFormatType(current))
        guard let cache, let interp = interpolator, let cb = queue.makeCommandBuffer(),
              let motion, let depth, let output, let outPool else { throw FrameGenError.setup("MetalFX not ready") }

        var keep: [CVMetalTexture] = []
        let videoRange: Int32 = CVPixelBufferGetPixelFormatType(current) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ? 1 : 0

        let curY = try EngineSupport.texture(current, plane: 0, format: .r8Unorm, cache: cache, keep: &keep)
        let curC = try EngineSupport.texture(current, plane: 1, format: .rg8Unorm, cache: cache, keep: &keep)
        let prevY = try EngineSupport.texture(previous, plane: 0, format: .r8Unorm, cache: cache, keep: &keep)

        // Colour inputs. Reuse last frame's RGB as "previous" when the sequence is continuous (required by the
        // header when shouldResetHistory is NO).
        let continuous = (lastCurrent != nil && lastCurrent! === previous)
        if continuous { curIndex ^= 1 }
        let curRGB = color[curIndex], prevRGB = color[curIndex ^ 1]
        func toRGB(_ y: MTLTexture, _ c: MTLTexture, _ dst: MTLTexture) {
            var vr = videoRange
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(psToRGB)
            enc.setTexture(y, index: 0); enc.setTexture(c, index: 1); enc.setTexture(dst, index: 2)
            enc.setBytes(&vr, length: MemoryLayout<Int32>.stride, index: 0)
            EngineSupport.dispatch(enc, psToRGB, width: dst.width, height: dst.height)
            enc.endEncoding()
        }
        if !continuous {
            let prevC = try EngineSupport.texture(previous, plane: 1, format: .rg8Unorm, cache: cache, keep: &keep)
            toRGB(prevY, prevC, prevRGB)
        }
        toRGB(curY, curC, curRGB)

        // Motion vectors from our own optical flow (anchored at current, full-res pixels pointing to previous).
        let flow = try flowProvider(previous, current, cb)
        do {
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(psMotion)
            enc.setTexture(flow, index: 0); enc.setTexture(motion, index: 1)
            EngineSupport.dispatch(enc, psMotion, width: motion.width, height: motion.height)
            enc.endEncoding()
        }

        // No UI texture: our final pass restores HUD/static pixels from the real frame exactly.
        interp.uiTexture = nil
        interp.isUITextureComposited = false
        interp.colorTexture = curRGB
        interp.prevColorTexture = prevRGB
        interp.motionTexture = motion
        interp.depthTexture = depth
        interp.outputTexture = output
        interp.motionVectorScaleX = 1
        interp.motionVectorScaleY = 1
        interp.deltaTime = min(max(deltaTime, 1.0 / 240.0), 0.2)
        interp.nearPlane = 0.1
        interp.farPlane = 1000
        interp.fieldOfView = 60
        interp.aspectRatio = Float(w) / Float(h)
        interp.jitterOffsetX = 0
        interp.jitterOffsetY = 0
        interp.isDepthReversed = false          // matches the depth we clear to 1.0 (= far) in prepare()
        interp.shouldResetHistory = !continuous
        interp.encode(commandBuffer: cb)

        // Back to 420, keeping real pixels wherever the scene is static or HUD-protected.
        let out = try EngineSupport.buffer(from: outPool)
        EngineSupport.tagColor(out)
        let oy = try EngineSupport.texture(out, plane: 0, format: .r8Unorm, cache: cache, keep: &keep)
        let oc = try EngineSupport.texture(out, plane: 1, format: .rg8Unorm, cache: cache, keep: &keep)
        var fp = FinalParams(vr: videoRange, staticLo: staticThreshold, staticHi: staticThreshold * 2.6, pad: 0)
        let hud = hudMask ?? zeroR
        let enc = cb.makeComputeCommandEncoder()!
        enc.setBytes(&fp, length: MemoryLayout<FinalParams>.stride, index: 0)
        enc.setComputePipelineState(psFinalY)
        enc.setTexture(output, index: 0); enc.setTexture(curY, index: 1); enc.setTexture(prevY, index: 2)
        enc.setTexture(hud, index: 3); enc.setTexture(oy, index: 4)
        EngineSupport.dispatch(enc, psFinalY, width: oy.width, height: oy.height)
        enc.setComputePipelineState(psFinalC)
        enc.setTexture(output, index: 0); enc.setTexture(curY, index: 1); enc.setTexture(prevY, index: 2)
        enc.setTexture(hud, index: 3); enc.setTexture(curC, index: 4); enc.setTexture(oc, index: 5)
        EngineSupport.dispatch(enc, psFinalC, width: oc.width, height: oc.height)
        enc.endEncoding()

        cb.commit()
        cb.waitUntilCompleted()
        _ = keep
        if let e = cb.error { throw FrameGenError.processing("MetalFX GPU: \(e.localizedDescription)") }
        lastGPUms = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        lastCurrent = current
        return [out]
    }

    // MARK: Setup

    private func prepare(width w: Int, height h: Int, format: OSType) throws {
        let k = "\(w)x\(h)x\(format)"
        guard k != key else { return }
        let d = MTLFXFrameInterpolatorDescriptor()
        d.colorTextureFormat = .rgba16Float
        d.outputTextureFormat = .rgba16Float
        d.depthTextureFormat = .depth32Float
        d.motionTextureFormat = .rg16Float
        d.uiTextureFormat = .rgba16Float
        d.inputWidth = w; d.inputHeight = h
        d.outputWidth = w; d.outputHeight = h
        guard let interp = d.makeFrameInterpolator(device: device) else { throw FrameGenError.setup("MetalFX interpolator") }

        func tex(_ fmt: MTLPixelFormat, _ usage: MTLTextureUsage, _ storage: MTLStorageMode = .private) -> MTLTexture? {
            let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
            td.usage = usage
            td.storageMode = storage
            return device.makeTexture(descriptor: td)
        }
        let colorUsage = interp.colorTextureUsage.union([.shaderRead, .shaderWrite])
        guard let c0 = tex(.rgba16Float, colorUsage), let c1 = tex(.rgba16Float, colorUsage),
              let mv = tex(.rg16Float, interp.motionTextureUsage.union([.shaderWrite, .shaderRead])),
              let dp = tex(.depth32Float, interp.depthTextureUsage.union([.renderTarget, .shaderRead])),
              let o = tex(.rgba16Float, interp.outputTextureUsage.union([.shaderRead])) else {
            throw FrameGenError.setup("MetalFX textures")
        }
        // Constant depth (everything at the far plane, non-reversed) — cleared once with an empty render pass.
        if let cb = queue.makeCommandBuffer() {
            let rp = MTLRenderPassDescriptor()
            rp.depthAttachment.texture = dp
            rp.depthAttachment.loadAction = .clear
            rp.depthAttachment.storeAction = .store
            rp.depthAttachment.clearDepth = 1.0
            cb.makeRenderCommandEncoder(descriptor: rp)?.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
        }
        interpolator = interp
        color = [c0, c1]; curIndex = 0
        motion = mv; depth = dp; output = o
        outPool = try EngineSupport.makePool(width: w, height: h, format: format, minimum: 10)
        lastCurrent = nil
        key = k
        vlog("MetalFX frame interpolator ready \(w)x\(h) (exact colour round trip, static/HUD passthrough)")
    }

    // MARK: Shaders

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;
    constexpr sampler nlin(coord::normalized, address::clamp_to_edge, filter::linear);

    struct FinalParams { int vr; float staticLo; float staticHi; float pad; };

    // BT.709. vr != 0: video range (Y 16..235, C 16..240 on the 8-bit scale), else full range.
    // NO clamping: rgba16Float keeps out-of-gamut values so the round trip is exact.
    inline float3 yuv2rgb(float y, float2 c, int vr) {
        if (vr != 0) { y = (y - 16.0/255.0) * (255.0/219.0); c = (c - 128.0/255.0) * (255.0/224.0); }
        else { c = c - 0.5; }
        float r = y + 1.5748 * c.y;
        float g = y - 0.187324 * c.x - 0.468124 * c.y;
        float b = y + 1.8556 * c.x;
        return float3(r, g, b);
    }
    inline float rgb2y(float3 p, int vr) {
        float y = dot(p, float3(0.2126, 0.7152, 0.0722));
        return vr != 0 ? y * (219.0/255.0) + 16.0/255.0 : y;
    }
    inline float2 rgb2c(float3 p, int vr) {
        float y = dot(p, float3(0.2126, 0.7152, 0.0722));
        float2 c = float2((p.b - y) / 1.8556, (p.r - y) / 1.5748);
        return vr != 0 ? c * (224.0/255.0) + 128.0/255.0 : c + 0.5;
    }

    // Chroma by replication (no filtering) so the 2x2 box downsample at the end returns it exactly.
    kernel void yuvToRGB(texture2d<float, access::read> Y [[texture(0)]],
                         texture2d<float, access::read> C [[texture(1)]],
                         texture2d<float, access::write> dst [[texture(2)]],
                         constant int& vr [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        uint2 cm = uint2(C.get_width() - 1, C.get_height() - 1);
        float y = Y.read(gid).r;
        float2 c = C.read(min(gid / 2, cm)).rg;
        dst.write(float4(yuv2rgb(y, c, vr), 1.0), gid);
    }

    // Half-res flow (v: prev(x - v) == cur(x), half-res px) → full-res MetalFX motion (points to prev, full px).
    kernel void flowToMotion(texture2d<float, access::sample> flow [[texture(0)]],
                             texture2d<float, access::write> mv [[texture(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= mv.get_width() || gid.y >= mv.get_height()) return;
        float2 uv = (float2(gid) + 0.5) / float2(mv.get_width(), mv.get_height());
        float2 s = float2(mv.get_width(), mv.get_height()) / float2(flow.get_width(), flow.get_height());
        float2 v = flow.sample(nlin, uv).xy * s;
        mv.write(float4(-v, 0, 0), gid);
    }

    // Luma out: generated, except static / HUD pixels which come from the real current frame.
    kernel void finalY(texture2d<float, access::read> gen [[texture(0)]],
                       texture2d<float, access::read> curY [[texture(1)]],
                       texture2d<float, access::read> prevY [[texture(2)]],
                       texture2d<float, access::sample> hud [[texture(3)]],
                       texture2d<float, access::write> outY [[texture(4)]],
                       constant FinalParams& P [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outY.get_width() || gid.y >= outY.get_height()) return;
        int2 m = int2(curY.get_width() - 1, curY.get_height() - 1);
        float s = 0.0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                uint2 q = uint2(clamp(int2(gid) + int2(dx, dy), int2(0), m));
                s = max(s, fabs(curY.read(q).r - prevY.read(q).r));
            }
        }
        float2 uv = (float2(gid) + 0.5) / float2(outY.get_width(), outY.get_height());
        float keepReal = max(saturate(hud.sample(nlin, uv).r), 1.0 - smoothstep(P.staticLo, P.staticHi, s));
        float g = rgb2y(gen.read(gid).rgb, P.vr);
        outY.write(float4(mix(g, curY.read(gid).r, keepReal), 0.0, 0.0, 1.0), gid);
    }

    // Chroma out: 2x2 box of the generated RGB (exact inverse of replication), same static/HUD passthrough.
    kernel void finalC(texture2d<float, access::read> gen [[texture(0)]],
                       texture2d<float, access::read> curY [[texture(1)]],
                       texture2d<float, access::read> prevY [[texture(2)]],
                       texture2d<float, access::sample> hud [[texture(3)]],
                       texture2d<float, access::read> curC [[texture(4)]],
                       texture2d<float, access::write> outC [[texture(5)]],
                       constant FinalParams& P [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outC.get_width() || gid.y >= outC.get_height()) return;
        uint2 p = gid * 2;
        uint2 m = uint2(gen.get_width() - 1, gen.get_height() - 1);
        float3 a = (gen.read(min(p, m)).rgb + gen.read(min(p + uint2(1, 0), m)).rgb +
                    gen.read(min(p + uint2(0, 1), m)).rgb + gen.read(min(p + uint2(1, 1), m)).rgb) * 0.25;
        float2 g = rgb2c(a, P.vr);
        int2 lm = int2(curY.get_width() - 1, curY.get_height() - 1);
        float s = 0.0;
        for (int dy = -1; dy <= 2; dy++) {
            for (int dx = -1; dx <= 2; dx++) {
                uint2 q = uint2(clamp(int2(p) + int2(dx, dy), int2(0), lm));
                s = max(s, fabs(curY.read(q).r - prevY.read(q).r));
            }
        }
        float2 uv = (float2(gid) + 0.5) / float2(outC.get_width(), outC.get_height());
        float keepReal = max(saturate(hud.sample(nlin, uv).r), 1.0 - smoothstep(P.staticLo, P.staticHi, s));
        outC.write(float4(mix(g, curC.read(gid).rg, keepReal), 0.0, 1.0), gid);
    }
    """
}
