import Foundation
import Metal
import QuartzCore
import CoreVideo

/// Clean viewer, lowest latency: every captured frame is drawn straight to a CAMetalLayer and presented
/// immediately (no vsync wait, no compositor queue, no copies, no processing). May tear slightly — that's the price
/// of zero added delay.
final class CleanRenderer {
    let layer = CAMetalLayer()
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private var cache: CVMetalTextureCache?
    private let renderQueue = DispatchQueue(label: "flux.clean", qos: .userInteractive)
    private var busy = false
    private var pendingFrame: CVPixelBuffer?
    private let lock = NSLock()
    var drawn = 0
    private(set) var gpuErrors = 0
    private var cacheKey = ""

    /// Picture options for the clean view, applied in the same draw (no extra pass, no extra delay).
    struct Params {
        var full: Float = 0
        var black: Float = 16.0 / 255.0
        var white: Float = 235.0 / 255.0
        var contrast: Float = 1
        var saturation: Float = 1
        var sharpen: Float = 0          // 0 off, ~0.5 light, ~1 strong
        var texelX: Float = 1.0 / 1920.0
        var texelY: Float = 1.0 / 1080.0
        var lo: Float = 16.0 / 255.0
        var hi: Float = 235.0 / 255.0
        var colorOn: Float = 0
        var pad: Float = 0
    }
    private var _viewport = CGRect.zero        // video rect inside the drawable, in pixels, top-left origin
    var viewport: CGRect {
        get { lock.lock(); defer { lock.unlock() }; return _viewport }
        set { lock.lock(); _viewport = newValue; lock.unlock() }
    }
    private var _params = Params()
    var params: Params {
        get { lock.lock(); defer { lock.unlock() }; return _params }
        set { lock.lock(); _params = newValue; lock.unlock() }
    }

    init?() {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { return nil }
        device = dev; queue = q
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct VOut { float4 pos [[position]]; float2 uv; };
        vertex VOut vmain(uint vid [[vertex_id]]) {
            float2 p = float2(float((vid << 1) & 2), float(vid & 2));
            VOut o; o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0); o.uv = float2(p.x, 1.0 - p.y); return o;
        }
        struct CP { float full; float black; float white; float contrast; float sat; float sharp;
                    float texelX; float texelY; float lo; float hi; float colorOn; float pad; };
        fragment float4 fmain(VOut in [[stage_in]],
                              texture2d<float> ty [[texture(0)]],
                              texture2d<float> tc [[texture(1)]],
                              constant CP& P [[buffer(0)]]) {
            constexpr sampler s(filter::linear, address::clamp_to_edge);
            float2 uv = in.uv;
            float y = ty.sample(s, uv).r;
            if (P.sharp > 0.0) {
                // Contrast-adaptive sharpening while upscaling to the screen: crisper edges and text,
                // backs off on already-contrasty edges so it doesn't ring.
                float2 tx = float2(P.texelX, P.texelY);
                float n = ty.sample(s, uv + float2(0.0, -tx.y)).r;
                float so = ty.sample(s, uv + float2(0.0, tx.y)).r;
                float e = ty.sample(s, uv + float2(tx.x, 0.0)).r;
                float w = ty.sample(s, uv + float2(-tx.x, 0.0)).r;
                float mn = min(y, min(min(n, so), min(e, w)));
                float mx = max(y, max(max(n, so), max(e, w)));
                float amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
                float wgt = -amp * P.sharp * 0.2;
                y = (y + wgt * (n + so + e + w)) / (1.0 + 4.0 * wgt);
            }
            float2 c = tc.sample(s, uv).rg - 0.5;
            if (P.colorOn > 0.5) {
                float span = max(P.white - P.black, 0.1);
                float yn = (y - P.black) / span;
                yn = (yn - 0.5) * P.contrast + 0.5;
                c *= min((P.hi - P.lo) / span, 1.6) * P.sat;
                y = P.lo + yn * (P.hi - P.lo);
            }
            if (P.full < 0.5) { y = (y - 16.0 / 255.0) * (255.0 / 219.0); c *= 255.0 / 224.0; }
            float3 rgb = float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
            return float4(saturate(rgb), 1.0);
        }
        """
        do {
            let lib = try dev.makeLibrary(source: src, options: nil)
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = lib.makeFunction(name: "vmain")
            d.fragmentFunction = lib.makeFunction(name: "fmain")
            d.colorAttachments[0].pixelFormat = .bgra8Unorm
            pipeline = try dev.makeRenderPipelineState(descriptor: d)
        } catch {
            vlog("clean renderer shader failed: \(error)")
            return nil
        }
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
        layer.device = dev
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = true
        layer.displaySyncEnabled = false          // present immediately, don't wait for vsync
        layer.maximumDrawableCount = 3
        layer.allowsNextDrawableTimeout = true
        layer.presentsWithTransaction = false
        layer.colorspace = CGColorSpace(name: CGColorSpace.itur_709)
        layer.isOpaque = true
        layer.backgroundColor = CGColor(gray: 0, alpha: 1)
    }

    /// Call from the capture queue. Never blocks it: if a draw is in flight, only the newest frame is kept.
    func submit(_ pb: CVPixelBuffer) {
        lock.lock()
        if busy { pendingFrame = pb; lock.unlock(); return }
        busy = true
        lock.unlock()
        renderQueue.async { self.drawLoop(pb) }
    }

    private func drawLoop(_ first: CVPixelBuffer) {
        var next: CVPixelBuffer? = first
        while let pb = next {
            // This loop can run for minutes without returning to GCD (a new frame is always pending at 60–120 fps),
            // so the queue's autorelease pool never drains: nextDrawable()'s drawables and the command buffers would
            // pile up, the layer runs out of its 3 drawables and nextDrawable() starts blocking for 1 s each.
            autoreleasepool { draw(pb) }
            lock.lock()
            next = pendingFrame; pendingFrame = nil
            if next == nil { busy = false }
            lock.unlock()
        }
    }

    private func draw(_ pb: CVPixelBuffer) {
        guard let cache, CVPixelBufferGetPlaneCount(pb) == 2 else { return }
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        // Release cached textures for old IOSurfaces when the source changes (resolution/format switch) and
        // periodically; otherwise the cache keeps textures for buffers that no longer exist.
        let ck = "\(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb))x\(fmt)"
        if ck != cacheKey { CVMetalTextureCacheFlush(cache, 0); cacheKey = ck }
        // 10-bit HDR/native formats (x420/xf20) store 16-bit samples: an 8-bit texture view of them fails.
        let tenBit = fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        let yFmt: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm
        let cFmt: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm
        var P = params
        P.full = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) ? 1 : 0
        P.lo = P.full > 0.5 ? 0 : 16.0 / 255.0
        P.hi = P.full > 0.5 ? 1 : 235.0 / 255.0
        P.texelX = 1.0 / Float(max(CVPixelBufferGetWidth(pb), 1))
        P.texelY = 1.0 / Float(max(CVPixelBufferGetHeight(pb), 1))
        var cy: CVMetalTexture?, cc: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, yFmt,
                                                  CVPixelBufferGetWidthOfPlane(pb, 0), CVPixelBufferGetHeightOfPlane(pb, 0), 0, &cy)
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, cFmt,
                                                  CVPixelBufferGetWidthOfPlane(pb, 1), CVPixelBufferGetHeightOfPlane(pb, 1), 1, &cc)
        guard let cy, let cc, let ty = CVMetalTextureGetTexture(cy), let tc = CVMetalTextureGetTexture(cc) else { return }
        guard layer.drawableSize.width > 1, let drawable = layer.nextDrawable(), let cb = queue.makeCommandBuffer() else { return }
        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = drawable.texture
        rp.colorAttachments[0].loadAction = .clear
        rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        rp.colorAttachments[0].storeAction = .store
        guard let enc = cb.makeRenderCommandEncoder(descriptor: rp) else { return }
        enc.setRenderPipelineState(pipeline)
        let vp = viewport
        if vp.width > 1 && vp.height > 1 {
            enc.setViewport(MTLViewport(originX: Double(vp.minX), originY: Double(vp.minY),
                                        width: Double(vp.width), height: Double(vp.height), znear: 0, zfar: 1))
        }
        enc.setFragmentTexture(ty, index: 0)
        enc.setFragmentTexture(tc, index: 1)
        enc.setFragmentBytes(&P, length: MemoryLayout<Params>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cb.present(drawable)
        cb.addCompletedHandler { [weak self] buf in
            _ = cy; _ = cc
            if let e = buf.error {       // GPU timeout / page fault: this frame is lost, the next draw carries on
                guard let self else { return }
                self.lock.lock(); self.gpuErrors += 1; let n = self.gpuErrors; self.lock.unlock()
                if n <= 5 || n % 100 == 0 { vlog("clean renderer GPU error #\(n): \(e.localizedDescription)") }
            }
        }
        cb.commit()
        drawn += 1
        if drawn % 300 == 0 { CVMetalTextureCacheFlush(cache, 0) }
    }
}
