import Foundation
import Metal
import CoreVideo
import VideoToolbox

/// Shared helpers for the alternative engines (MetalFX, VT optical flow, VT frame-rate conversion).
enum EngineSupport {
    /// Run VideoToolbox's async `process(parameters:)` synchronously (we're already on a dedicated work queue).
    static func vtProcess(_ processor: VTFrameProcessor, _ params: any VTFrameProcessorParameters) throws {
        let sema = DispatchSemaphore(value: 0)
        var failure: Error?
        Task.detached(priority: .userInitiated) {
            do { try await processor.process(parameters: params) } catch { failure = error }
            sema.signal()
        }
        sema.wait()
        if let failure { throw failure }
    }

    static func pixelFormats(in attrs: [String: Any]) -> [OSType] {
        let v = attrs[kCVPixelBufferPixelFormatTypeKey as String]
        if let n = v as? NSNumber { return [n.uint32Value] }
        if let a = v as? [NSNumber] { return a.map { $0.uint32Value } }
        return []
    }

    /// Pool from a processor's attribute dictionary; fills in width/height (and Metal compatibility) if it lacks them.
    static func makePool(_ attrs: [String: Any], width: Int? = nil, height: Int? = nil, minimum: Int = 8) throws -> CVPixelBufferPool {
        var a = attrs
        if let width, a[kCVPixelBufferWidthKey as String] == nil { a[kCVPixelBufferWidthKey as String] = width }
        if let height, a[kCVPixelBufferHeightKey as String] == nil { a[kCVPixelBufferHeightKey as String] = height }
        if a[kCVPixelBufferMetalCompatibilityKey as String] == nil { a[kCVPixelBufferMetalCompatibilityKey as String] = true }
        if a[kCVPixelBufferIOSurfacePropertiesKey as String] == nil { a[kCVPixelBufferIOSurfacePropertiesKey as String] = [:] as [String: Any] }
        var pool: CVPixelBufferPool?
        let st = CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: minimum] as CFDictionary,
                                         a as CFDictionary, &pool)
        guard st == kCVReturnSuccess, let pool else { throw FrameGenError.setup("pixel buffer pool \(st)") }
        return pool
    }

    static func makePool(width: Int, height: Int, format: OSType, minimum: Int = 8) throws -> CVPixelBufferPool {
        try makePool([
            kCVPixelBufferPixelFormatTypeKey as String: format,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ], minimum: minimum)
    }

    static func buffer(from pool: CVPixelBufferPool) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let st = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb)
        guard st == kCVReturnSuccess, let pb else { throw FrameGenError.processing("out of buffers (\(st))") }
        return pb
    }

    /// Returns `src` if it already satisfies `attrs` (format + size), otherwise a converted copy from `pool`.
    static func conform(_ src: CVPixelBuffer, attrs: [String: Any], pool: CVPixelBufferPool,
                        transfer: inout VTPixelTransferSession?) throws -> CVPixelBuffer {
        let fmts = pixelFormats(in: attrs)
        let w = (attrs[kCVPixelBufferWidthKey as String] as? NSNumber)?.intValue
        let h = (attrs[kCVPixelBufferHeightKey as String] as? NSNumber)?.intValue
        let okFormat = fmts.isEmpty || fmts.contains(CVPixelBufferGetPixelFormatType(src))
        let okSize = (w == nil || w == CVPixelBufferGetWidth(src)) && (h == nil || h == CVPixelBufferGetHeight(src))
        if okFormat && okSize && CVPixelBufferGetIOSurface(src) != nil { return src }
        return try transferCopy(src, pool: pool, transfer: &transfer)
    }

    static func transferCopy(_ src: CVPixelBuffer, pool: CVPixelBufferPool, transfer: inout VTPixelTransferSession?) throws -> CVPixelBuffer {
        if transfer == nil {
            var t: VTPixelTransferSession?
            VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &t)
            transfer = t
        }
        guard let t = transfer else { throw FrameGenError.setup("no transfer session") }
        let dst = try buffer(from: pool)
        let st = VTPixelTransferSessionTransferImage(t, from: src, to: dst)
        guard st == noErr else { throw FrameGenError.processing("pixel transfer failed (\(st))") }
        CVBufferPropagateAttachments(src, dst)
        return dst
    }

    static func texture(_ pb: CVPixelBuffer, plane: Int, format: MTLPixelFormat, cache: CVMetalTextureCache,
                        keep: inout [CVMetalTexture]) throws -> MTLTexture {
        let planar = CVPixelBufferIsPlanar(pb)
        let w = planar ? CVPixelBufferGetWidthOfPlane(pb, plane) : CVPixelBufferGetWidth(pb)
        let h = planar ? CVPixelBufferGetHeightOfPlane(pb, plane) : CVPixelBufferGetHeight(pb)
        var cv: CVMetalTexture?
        let st = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, format, w, h, plane, &cv)
        guard st == kCVReturnSuccess, let cv, let t = CVMetalTextureGetTexture(cv) else {
            throw FrameGenError.processing("texture \(st)")
        }
        keep.append(cv)
        return t
    }

    static func dispatch(_ enc: MTLComputeCommandEncoder, _ ps: MTLComputePipelineState, width: Int, height: Int) {
        let tw = ps.threadExecutionWidth
        let th = max(1, min(16, ps.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    static func tagColor(_ pb: CVPixelBuffer) {
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
    }

    static func is420(_ pb: CVPixelBuffer) -> Bool {
        let f = CVPixelBufferGetPixelFormatType(pb)
        return f == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    }
}
