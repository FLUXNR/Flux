import Foundation
import Metal
import QuartzCore
import CoreVideo
import VideoToolbox

/// Direct view: every captured frame is drawn straight to a CAMetalLayer and presented immediately, without
/// waiting for vsync. It can tear slightly in exchange for the lowest delay.
///
/// HDR10/HLG is either passed through to a 10-bit EDR layer or tone-mapped to BT.709 SDR.
/// Formats the shader can't read directly (2vuy, yuvs, v210, BGRA …) are converted on the render queue.
final class CleanRenderer {
    let layer = CAMetalLayer()
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState          // bgra8Unorm: SDR and tone-mapped HDR
    private let pipelineHDR: MTLRenderPipelineState       // bgr10a2Unorm: PQ / HLG passthrough into an EDR layer
    private var cache: CVMetalTextureCache?
    private let renderQueue = DispatchQueue(label: "flux.clean", qos: .userInteractive)
    private var busy = false
    private var pendingFrame: CVPixelBuffer?
    private let lock = NSLock()
    var drawn = 0
    private(set) var gpuErrors = 0
    private var cacheKey = ""
    // Conversion of formats the shader can't sample (render-queue confined)
    private var convSession: VTPixelTransferSession?
    private var convPool: CVPixelBufferPool?
    private var convKey = ""
    private var convLogged = false
    // Layer configuration currently applied (render-queue confined)
    private var appliedLayerMode = -1                     // 0 SDR, 1 PQ EDR, 2 HLG EDR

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
    private var _color = ColorDecision()
    /// Colour decision from the pipeline (SignalMonitor + ColorPolicy). Thread-safe.
    var color: ColorDecision {
        get { lock.lock(); defer { lock.unlock() }; return _color }
        set { lock.lock(); _color = newValue; lock.unlock() }
    }

    init?() {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { return nil }
        device = dev; queue = q
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        \(ColorMSL.common)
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
                              constant CP& P [[buffer(0)]],
                              constant ColorUniforms& U [[buffer(1)]]) {
            constexpr sampler s(filter::linear, address::clamp_to_edge);
            float2 uv = in.uv;
            float y = ty.sample(s, uv).r;
            if (P.sharp > 0.0) {
                // Contrast-adaptive sharpening while upscaling to the screen: crisper edges and text,
                // backs off on already-contrasty edges so it doesn't ring. (On PQ data it works on perceptual luma.)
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
            float2 cRaw = tc.sample(s, uv).rg;
            if (U.mode > 0.5) {
                // HDR: no SDR levels/contrast (they would clip PQ highlights). 1 = PQ/HLG code values for the
                // EDR layer, 2 = tone-mapped BT.709.
                return float4(ff_decode(y, cRaw, U), 1.0);
            }
            float2 c = cRaw - U.cOff;
            if (P.colorOn > 0.5) {
                float span = max(P.white - P.black, 0.1);
                float yn = (y - P.black) / span;
                yn = (yn - 0.5) * P.contrast + 0.5;
                c *= min((P.hi - P.lo) / span, 1.6) * P.sat;
                y = P.lo + yn * (P.hi - P.lo);
            }
            y = (y - U.yOff) * U.yScale;
            c *= U.cScale;
            return float4(saturate(ff_ycc2rgb(y, c, int(U.matrix))), 1.0);
        }
        """
        do {
            let lib = try dev.makeLibrary(source: src, options: nil)
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = lib.makeFunction(name: "vmain")
            d.fragmentFunction = lib.makeFunction(name: "fmain")
            d.colorAttachments[0].pixelFormat = .bgra8Unorm
            pipeline = try dev.makeRenderPipelineState(descriptor: d)
            d.colorAttachments[0].pixelFormat = .bgr10a2Unorm
            pipelineHDR = try dev.makeRenderPipelineState(descriptor: d)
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
        appliedLayerMode = 0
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
            // This loop can run for minutes without returning to GCD, so drain the pool here. Otherwise the layer runs out
            // of its 3 drawables and nextDrawable() blocks for up to 1 s.
            autoreleasepool { draw(pb) }
            lock.lock()
            next = pendingFrame; pendingFrame = nil
            if next == nil { busy = false }
            lock.unlock()
        }
    }

    /// SDR / tone-mapped: 8-bit BT.709 layer. EDR: 10-bit layer in the signal's own BT.2100 colour space; the system
    /// maps PQ to the XDR panel's current headroom using the HDR10 metadata.
    private func applyLayerMode(_ d: ColorDecision) {
        let mode = (d.hdr && d.output == .edr) ? (d.transfer == .hlg ? 2 : 1) : 0
        guard mode != appliedLayerMode else { return }
        appliedLayerMode = mode
        CATransaction.begin(); CATransaction.setDisableActions(true)
        switch mode {
        case 1, 2:
            layer.pixelFormat = .bgr10a2Unorm
            layer.wantsExtendedDynamicRangeContent = true
            layer.colorspace = CGColorSpace(name: mode == 2 ? CGColorSpace.itur_2100_HLG : CGColorSpace.itur_2100_PQ)
            layer.edrMetadata = mode == 2 ? CAEDRMetadata.hlg
                : CAEDRMetadata.hdr10(minLuminance: 0.005, maxLuminance: d.srcPeakNits, opticalOutputScale: 100)
        default:
            layer.edrMetadata = nil
            layer.wantsExtendedDynamicRangeContent = false
            layer.pixelFormat = .bgra8Unorm
            layer.colorspace = CGColorSpace(name: CGColorSpace.itur_709)
        }
        CATransaction.commit()
        vlog("clean renderer: layer → \(["SDR 8-bit BT.709", "EDR 10-bit BT.2100 PQ", "EDR 10-bit BT.2100 HLG"][mode])")
    }

    /// Formats the two-texture shader can't read → 4:2:0 bi-planar (8-bit, or 10-bit for 10-bit sources), values kept.
    private func convertIfNeeded(_ pb: CVPixelBuffer) -> CVPixelBuffer? {
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        if ColorDetect.isBiPlanar(fmt) { return pb }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let full = ColorDetect.isFullRange(fmt)
        let dstFmt: OSType = ColorDetect.is16Bit(fmt) ? (full ? fcc("xf20") : fcc("x420")) : (full ? fcc("420f") : fcc("420v"))
        let key = "\(w)x\(h)x\(dstFmt)"
        if convPool == nil || key != convKey {
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: dstFmt,
                kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            var p: CVPixelBufferPool?
            CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 4] as CFDictionary, attrs as CFDictionary, &p)
            convPool = p; convKey = key
        }
        if convSession == nil { VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &convSession) }
        guard let pool = convPool, let session = convSession else { return nil }
        var dst: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dst) == kCVReturnSuccess, let dst else { return nil }
        CVBufferPropagateAttachments(pb, dst)               // same colour tags → VT converts layout only, no colour matching
        guard VTPixelTransferSessionTransferImage(session, from: pb, to: dst) == noErr else { return nil }
        if !convLogged { convLogged = true; vlog("clean renderer: converting \(fccString(fmt)) → \(fccString(dstFmt)) on the GPU queue") }
        return dst
    }

    private func draw(_ input: CVPixelBuffer) {
        guard let cache, let pb = convertIfNeeded(input), CVPixelBufferGetPlaneCount(pb) == 2 else { return }
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let d = color
        applyLayerMode(d)
        // Release cached textures when the source changes, and periodically; otherwise the cache keeps textures for
        // buffers that no longer exist.
        let ck = "\(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb))x\(fmt)"
        if ck != cacheKey { CVMetalTextureCacheFlush(cache, 0); cacheKey = ck }
        // 10-bit formats (x420/xf20/x422/…) store 16-bit samples: an 8-bit texture view of them fails.
        let tenBit = ColorDetect.is16Bit(fmt)
        let yFmt: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm
        let cFmt: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm
        let full = d.dataIsFull(fmt)                      // pixel format, unless Limited/Full is forced
        var P = params
        P.full = full ? 1 : 0
        P.lo = full ? 0 : 16.0 / 255.0
        P.hi = full ? 1 : 235.0 / 255.0
        P.texelX = 1.0 / Float(max(CVPixelBufferGetWidth(pb), 1))
        P.texelY = 1.0 / Float(max(CVPixelBufferGetHeight(pb), 1))
        var U = ColorUniforms()
        U.setInput(full: full, sixteenBit: tenBit)
        U.setDecision(d)
        if !d.hdr { U.mode = 0 }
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
        // The drawable's format follows the layer (switched above); pick the matching pipeline.
        enc.setRenderPipelineState(drawable.texture.pixelFormat == .bgr10a2Unorm ? pipelineHDR : pipeline)
        let vp = viewport
        if vp.width > 1 && vp.height > 1 {
            enc.setViewport(MTLViewport(originX: Double(vp.minX), originY: Double(vp.minY),
                                        width: Double(vp.width), height: Double(vp.height), znear: 0, zfar: 1))
        }
        enc.setFragmentTexture(ty, index: 0)
        enc.setFragmentTexture(tc, index: 1)
        enc.setFragmentBytes(&P, length: MemoryLayout<Params>.stride, index: 0)
        enc.setFragmentBytes(&U, length: MemoryLayout<ColorUniforms>.stride, index: 1)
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
