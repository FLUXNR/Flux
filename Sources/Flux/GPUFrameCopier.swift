import Foundation
import Metal
import CoreVideo

/// Copies the frames handed to the encoders (instant-replay ring, recorder) into the encoder's own 8-bit 4:2:0
/// (`420v`) pool on the GPU: a blit for 8-bit sources, one tiny compute dispatch per plane for the 10-bit (`x420`)
/// frames the picture pass produces.
///
/// Replaces a VTPixelTransferSession copy / 10→8-bit conversion per shown frame (up to 120 per second) and never
/// blocks the caller: `done` runs on a Metal completion thread once the copy has finished. The copy itself is still
/// needed: the encoder may hold a frame for a while and must never hold the capture card's (small) buffer pool.
///
/// Not thread-safe: call `copy` from one serial queue (each user owns its own instance).
final class GPUFrameCopier {
    private let queue: MTLCommandQueue
    private let narrow: MTLComputePipelineState
    private var cache: CVMetalTextureCache?
    private var pool: CVPixelBufferPool?
    private var poolW = 0, poolH = 0
    private var copies = 0

    init?() {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { return nil }
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        // 10-bit samples sit in the top bits of 16 (x420). v8 = round(v16 / 256) == round(v10 / 4).
        kernel void narrow16to8(texture2d<float, access::read>  src [[texture(0)]],
                                texture2d<float, access::write> dst [[texture(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
            float4 v = src.read(gid);
            dst.write(min(round(v * 255.99609375), float4(255.0)) / 255.0, gid);
        }
        """
        let ps: MTLComputePipelineState
        do {
            let lib = try dev.makeLibrary(source: src, options: nil)
            guard let f = lib.makeFunction(name: "narrow16to8") else { return nil }
            ps = try dev.makeComputePipelineState(function: f)
        } catch {
            vlog("GPU frame copier unavailable (\(error)) — encoders use the CPU copy")
            return nil
        }
        var c: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &c)
        guard c != nil else { return nil }
        queue = q
        narrow = ps
        cache = c
    }

    /// Copies `src` (8-bit `420v` or 10-bit `x420`) into a fresh `420v` buffer from this copier's pool.
    /// Returns false — and never calls `done` — when the frame can't be handled here (use the CPU path then).
    /// Otherwise `done` is called exactly once, from a Metal completion thread, with the copy (nil if the GPU failed).
    func copy(_ src: CVPixelBuffer, done: @escaping (CVPixelBuffer?) -> Void) -> Bool {
        let fmt = CVPixelBufferGetPixelFormatType(src)
        let tenBit = fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        guard tenBit || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
              CVPixelBufferGetPlaneCount(src) == 2, let cache = cache else { return false }
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        if pool == nil || w != poolW || h != poolH {
            pool = Self.makePool(w, h)
            poolW = w; poolH = h
        }
        guard let pool = pool else { return false }
        var out: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &out) == kCVReturnSuccess, let dst = out,
              let sy = Self.texture(cache, src, 0, tenBit ? .r16Unorm : .r8Unorm),
              let sc = Self.texture(cache, src, 1, tenBit ? .rg16Unorm : .rg8Unorm),
              let dy = Self.texture(cache, dst, 0, .r8Unorm),
              let dc = Self.texture(cache, dst, 1, .rg8Unorm),
              let cb = queue.makeCommandBuffer() else { return false }
        if tenBit {
            guard let enc = cb.makeComputeCommandEncoder() else { return false }
            enc.setComputePipelineState(narrow)
            dispatch(enc, from: sy.texture, to: dy.texture)
            dispatch(enc, from: sc.texture, to: dc.texture)
            enc.endEncoding()
        } else {
            guard let blit = cb.makeBlitCommandEncoder() else { return false }
            blit.copy(from: sy.texture, to: dy.texture)
            blit.copy(from: sc.texture, to: dc.texture)
            blit.endEncoding()
        }
        MetalInterpolator.tagColor(dst)
        let keep = [sy.cv, sc.cv, dy.cv, dc.cv]          // CVMetalTextures must outlive the GPU work
        cb.addCompletedHandler { b in
            withExtendedLifetime(keep) {}
            GPUTimeline.shared.note(.copy, b)
            done(b.status == .completed ? dst : nil)
        }
        cb.commit()
        copies &+= 1
        if copies % 300 == 0 { CVMetalTextureCacheFlush(cache, 0) }
        return true
    }

    // MARK: Helpers

    private struct Tex { let cv: CVMetalTexture; let texture: MTLTexture }

    private static func texture(_ cache: CVMetalTextureCache, _ pb: CVPixelBuffer, _ plane: Int, _ fmt: MTLPixelFormat) -> Tex? {
        var cv: CVMetalTexture?
        let st = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, fmt,
                                                           CVPixelBufferGetWidthOfPlane(pb, plane),
                                                           CVPixelBufferGetHeightOfPlane(pb, plane), plane, &cv)
        guard st == kCVReturnSuccess, let cv = cv, let t = CVMetalTextureGetTexture(cv) else { return nil }
        return Tex(cv: cv, texture: t)
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, from s: MTLTexture, to d: MTLTexture) {
        enc.setTexture(s, index: 0)
        enc.setTexture(d, index: 1)
        let tw = narrow.threadExecutionWidth
        let th = max(1, min(16, narrow.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: d.width, height: d.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    private static func makePool(_ w: Int, _ h: Int) -> CVPixelBufferPool? {
        var p: CVPixelBufferPool?
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            kCVPixelBufferWidthKey as String: w,
            kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 6] as CFDictionary,
                                attrs as CFDictionary, &p)
        return p
    }
}
