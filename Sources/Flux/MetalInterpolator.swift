import Foundation
import Metal
import CoreVideo

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
// ENGINE v4 (default)
//  • Flow is computed ONCE per input frame, not once per output phase: backward flow F_b (anchored at the newest
//    frame) and, for interpolation, forward flow F_f (anchored at the older frame), over a 4-level pyramid built
//    in a single fused pass. Both directions are searched concurrently level by level (better GPU occupancy on
//    the small coarse levels).
//  • Search per level: stage 1 picks the best of {bilinear coarse vector, the 4 nearest coarse vectors (edge-aware,
//    FSR 3 style), zero, last frame's flow, camera motion}; stage 2 refines ±R around it with the fixed patch held
//    in registers; level 0 gets a free sub-pixel V-fit. Ambiguity rejection for repeating textures is kept.
//    3×3 vector median (FSR 3 flow filter) after every level.
//  • Per phase a cheap half-res "resolve" pass decides, per pixel, which motion lands there at time t (fixed
//    points of F_b and F_f + camera motion) and which frame(s) actually see it (forward/backward consistency):
//    disoccluded areas are taken from the one frame that sees them instead of ghost-blending or falling back to a
//    frozen patch (the halo around the character / cars). Then luma + chroma render from that field.
//  • Scene cuts: FSR 3-style 3×3 regional luma-histogram divergence + the v3 motion-compensated test → real frame.
//  • Self-check: shader tiers v4 → v3 (previous optimized engine, unchanged) → v1; every compile / makeFunction
//    failure is logged with the full compiler output via vlog.
// The v3 notes below still describe the v3/v1 fallback path.
//
// v3 PERFORMANCE NOTES (optimized for Apple-silicon GPUs; tuned with an M1 Pro 16-core GPU in mind)
//  • Concurrent compute encoders with explicit texture barriers instead of ~8 serial encoders per frame.
//  • Search: half-precision sampling; compile-time patch size (template); fixed-side patch in registers for
//    t = 0/1; per-row early exit once a candidate can no longer beat the best one.
//  • Coarsest level: threadgroup-memory tiled search.
//  • Median: component-wise median-of-9 sorting network.
//  • Confidence neighbourhood minimum ("erode") computed once at half res.
//  • Command buffers with unretained references (everything stays alive until the synchronous wait).
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

/// Picture settings applied in the final GPU pass (deband + levels + saturation), producing 10-bit output.
struct PostSettings {
    var deband = true
    var black: Float = 16.0 / 255.0     // measured black level of the source (luma, 0..1)
    var white: Float = 235.0 / 255.0    // measured white level of the source
    var contrast: Float = 1.0
    var saturation: Float = 1.0
    var active: Bool { deband || abs(black - 16.0 / 255.0) > 0.002 || abs(white - 235.0 / 255.0) > 0.002 || contrast != 1 || saturation != 1 }
}

/// Fast GPU frame generation (no ML): hierarchical symmetric block-matching optical flow, then either
///  • interpolation: blend prev(x - t·v) and cur(x + (1-t)·v) for t in (0,1), occlusion-aware, or
///  • extrapolation ("low lag"): predict ahead of the newest frame from flow anchored at the newest frame,
///    with the prediction shortened where the motion isn't trustworthy.
/// `highPerformance` ("max mode", plugged in) adds a 1/16 pyramid level, wider coarse search, 5×5 fine patches,
/// quarter-pixel refinement, an extra smoothing pass and a forward/backward consistency check that drives
/// occlusion handling. Everything for one input frame is one GPU submission.
final class MetalInterpolator {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let postQueue: MTLCommandQueue                 // single-frame picture pass: never waits behind generate()
    private var genCount = 0                               // work-queue confined; drives periodic texture-cache housekeeping
    private var cache: CVMetalTextureCache?
    private var psDown: MTLComputePipelineState!
    private var psSearch: MTLComputePipelineState!
    private var psMedian: MTLComputePipelineState!
    private var psRender: MTLComputePipelineState!
    private var psPost: MTLComputePipelineState!
    private var psConf: MTLComputePipelineState!
    private var psConsist: MTLComputePipelineState!
    private var psSearchTop: MTLComputePipelineState?      // tiled coarsest-level search (optimized shaders only)
    private var psErode: MTLComputePipelineState?          // confidence neighbourhood minimum (optimized shaders only)
    private var psGlobal: MTLComputePipelineState?         // v3: robust camera-motion estimate (optimized shaders only)
    private var psSceneCut: MTLComputePipelineState?       // v3: scene-cut / flash detector (optimized shaders only)
    private var psPrior: MTLComputePipelineState?          // v3: temporal-prior update (optimized shaders only)
    private var optimized = false                          // v3/v1 path: true = v3 ("optimized") kernels

    // v4 engine ------------------------------------------------------------------------------------------------
    private enum Tier: String { case v4, v3, v1 }
    private var tier: Tier = .v1
    private var p4Pyr: MTLComputePipelineState?            // fused 4-level pyramid (optional)
    private var p4Hist: MTLComputePipelineState?           // histogram scene-cut test (optional)
    private var p4Down: MTLComputePipelineState!
    private var p4Search: MTLComputePipelineState!
    private var p4Median: MTLComputePipelineState!
    private var p4Global: MTLComputePipelineState!
    private var p4Cut: MTLComputePipelineState!
    private var p4Resolve: MTLComputePipelineState!
    private var p4Render: MTLComputePipelineState!
    private var fB: [MTLTexture] = []                      // backward flow per level (anchored at cur), rg16Float
    private var fF: [MTLTexture] = []                      // forward flow per level (anchored at prev), rg16Float
    private var tB: [MTLTexture] = []                      // search scratch (pre-median)
    private var tF: [MTLTexture] = []
    private var fBprev: MTLTexture?                        // last frame's level-0 backward flow = temporal prior
    private var resTex: [MTLTexture] = []                  // 2 × half-res rgba16Float resolved field (ping-pong)
    private var histTex: MTLTexture?                       // 9×1 rgba32Float per-region histogram divergence
    private var cutBuf: MTLBuffer?                         // 16 B shared: (cut, histogram value, mc error, raw diff)
    private var _lastSceneCut = false
    private var _lastSceneChange: Float = 0
    private var _sceneCutThreshold: Float = 0.45
    private var _temporalReuse = true
    private var _speedLimit: Float = 60

    private struct Pyramid { var levels: [MTLTexture] }   // levels[0] = 1/2 res luma (r16Float), then 1/4, 1/8 (, 1/16)
    private var pyrA: Pyramid?
    private var pyrB: Pyramid?
    private var pyrBSource: CVPixelBuffer?
    private var flows: [MTLTexture] = []                   // per level, rg16Float (vectors in that level's pixels)
    private var flowTmp: [MTLTexture] = []
    private var flowF: MTLTexture?                         // max mode: forward flow at 1/2 res (anchored at prev)
    private var flowB: MTLTexture?                         // max mode: backward flow at 1/2 res (anchored at cur)
    private var flowTmpF: MTLTexture?                      // max mode: scratch for the forward search (runs concurrently)
    private var flowTmpB: MTLTexture?                      // max mode: scratch for the backward search
    private var confMask: MTLTexture?                      // 1/2 res, r16Float
    private var confEroded: MTLTexture?                    // 1/2 res, r16Float (neighbourhood minimum of confMask)
    private var occMask: MTLTexture?                       // 1/2 res, rg16Float: (prev visible, cur visible)
    private var onesRG: MTLTexture!                        // 1×1 (1,1) — "everything visible" when no consistency pass
    private var zeroR: MTLTexture!                         // 1×1 0 — "no HUD" when no hud mask is set
    private var zeroRGBA: MTLTexture!                      // 1×1 (0,0,0,0) — placeholder for optional inputs
    // v3 temporal state
    private var priorTex: MTLTexture?                      // 1/2 res rgba16Float: (vx, vy, valid, 0) — last frame's final flow
    private var globalTex: MTLTexture?                     // 1×1 rg32Float: camera motion in 1/2-res px
    private var cutTex: MTLTexture?                        // 1×1 rgba32Float: (cut, matchErr, rawDiff, 1)
    private var priorValid = false
    private var priorAnchor: Float = -1
    private var globalValid = false
    private var outPool: CVPixelBufferPool?
    private var key = ""
    private var postPool: CVPixelBufferPool?
    private var postKey = ""
    private var frameSeed: UInt32 = 0
    private var levelCount = 3
    private let lock = NSLock()

    var lastGPUms: Double = 0                              // GPU execution span of the last generate() command buffer
    var lastWallMs: Double = 0                             // last generate(): lock held → GPU done (encode + GPU + wake)

    // MARK: Thread-safe settings

    private var _highPerformance = false
    private var _hudMask: MTLTexture?
    private var _hudEncoder: ((MTLCommandBuffer, _ prevLumaHalf: MTLTexture, _ curLumaHalf: MTLTexture, _ flowHalf: MTLTexture) -> MTLTexture?)?

    /// Max mode: heavier, better motion estimation (meant for when the Mac is plugged in).
    var highPerformance: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _highPerformance }
        set { lock.lock(); _highPerformance = newValue; lock.unlock() }
    }

    /// Single-channel texture of any size; 1.0 = protect (show the real frame unchanged). nil = no protection.
    var hudMask: MTLTexture? {
        get { lock.lock(); defer { lock.unlock() }; return _hudMask }
        set { lock.lock(); _hudMask = newValue; lock.unlock() }
    }

    /// Called once per generate(), inside the frame's command buffer, after flow + confidence are encoded and
    /// before rendering. Gets the half-res luma of prev/cur (r16Float) and the final half-res flow (rg16Float,
    /// vectors in half-res pixels). Must only encode work (no commit/wait) and must not call back into this object.
    /// No encoder of ours is open while it runs, so it may create its own encoders on the command buffer.
    var hudEncoder: ((MTLCommandBuffer, _ prevLumaHalf: MTLTexture, _ curLumaHalf: MTLTexture, _ flowHalf: MTLTexture) -> MTLTexture?)? {
        get { lock.lock(); defer { lock.unlock() }; return _hudEncoder }
        set { lock.lock(); _hudEncoder = newValue; lock.unlock() }
    }

    /// The Metal device (so other GPU stages, e.g. a HUD detector, can share it).
    var metalDevice: MTLDevice { device }

    /// Artifact guard: >1 = stricter about trusting motion (fewer artifacts, more real-frame fallback in fast action).
    private var _strictness: Float = 1.6
    var strictness: Float {
        get { lock.lock(); defer { lock.unlock() }; return _strictness }
        set { lock.lock(); _strictness = newValue; lock.unlock() }
    }

    /// v4: true when the last generate() detected a scene cut / flash / menu switch. The generated frames of that
    /// call already show the real frame (prev for t < 0.5, cur otherwise); a pipeline may additionally choose to
    /// skip showing them. Always false on the v3/v1 shaders.
    var lastSceneCut: Bool { lock.lock(); defer { lock.unlock() }; return _lastSceneCut }
    /// v4: histogram divergence of the last pair (0 = same picture … 1 = unrelated); cut when > sceneCutThreshold.
    var lastSceneChange: Float { lock.lock(); defer { lock.unlock() }; return _lastSceneChange }
    /// v4: histogram scene-cut threshold (FSR 3 uses 0.45). Lower = more cuts detected.
    var sceneCutThreshold: Float {
        get { lock.lock(); defer { lock.unlock() }; return _sceneCutThreshold }
        set { lock.lock(); _sceneCutThreshold = newValue; lock.unlock() }
    }
    /// v4: reuse last frame's flow as a search candidate (faster pan convergence, less flicker).
    var temporalReuse: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _temporalReuse }
        set { lock.lock(); _temporalReuse = newValue; lock.unlock() }
    }
    /// v4: motion (half-res px per input frame, divided by strictness) above which generated frames fade to the
    /// real frame instead of warping. v3 used a fixed 56.
    var speedLimit: Float {
        get { lock.lock(); defer { lock.unlock() }; return _speedLimit }
        set { lock.lock(); _speedLimit = max(8, newValue); lock.unlock() }
    }
    /// Which shader set is running: "v4", "v3" or "v1".
    var shaderTier: String { tier.rawValue }

    init?() {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue(maxCommandBufferCount: 16),
              let pq = dev.makeCommandQueue(maxCommandBufferCount: 16) else { return nil }
        device = dev; queue = q; postQueue = pq
        // Tiered self-check: v4 → v3 (previous optimized shaders) → v1. Every failure logs the compiler output.
        if buildV4(Self.shaderSourceV4) {
            tier = .v4
        } else if buildPipelines(Self.shaderSource, optimized: true) {
            tier = .v3
        } else {
            guard buildPipelines(Self.shaderSourceV1, optimized: false) else { return nil }
            tier = .v1
        }
        switch tier {
        case .v4: vlog("Metal frame gen shaders: optimized v4 (bidirectional flow + occlusion-aware resolve)")
        case .v3: vlog("Metal frame gen shaders: optimized v3 (v4 failed — see compiler output above)\(psSearchTop == nil ? " (tiled search unavailable)" : "")")
        case .v1: vlog("Metal frame gen shaders: v1 fallback")
        }
        cutBuf = dev.makeBuffer(length: 16, options: .storageModeShared)
        if let c = cutBuf { memset(c.contents(), 0, 16) }
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
        onesRG = makeConstTex(.rg8Unorm, bytes: [255, 255])
        zeroR = makeConstTex(.r8Unorm, bytes: [0])
        zeroRGBA = makeConstTex(.rgba8Unorm, bytes: [0, 0, 0, 0])
    }

    private func buildPipelines(_ src: String, optimized opt: Bool) -> Bool {
        do {
            let lib = try device.makeLibrary(source: src, options: nil)
            func ps(_ name: String) throws -> MTLComputePipelineState {
                guard let f = lib.makeFunction(name: name) else {
                    vlog("Metal shaders (\(opt ? "v3" : "v1")): makeFunction(\"\(name)\") returned nil. Library has: \(lib.functionNames.sorted().joined(separator: ", "))")
                    throw FrameGenError.setup("missing kernel \(name)")
                }
                return try device.makeComputePipelineState(function: f)
            }
            let down = try ps("down2"), search = try ps("search"), median = try ps("median3")
            let render = try ps("renderPlane"), post = try ps("post"), conf = try ps("confidence"), consist = try ps("consistency")
            var top: MTLComputePipelineState? = nil
            var erode: MTLComputePipelineState? = nil
            var glob: MTLComputePipelineState? = nil, cut: MTLComputePipelineState? = nil, prior: MTLComputePipelineState? = nil
            if opt {
                erode = try ps("erodeConf")
                glob = try ps("globalMotion"); cut = try ps("sceneCut"); prior = try ps("priorUpdate")
                let t = try ps("searchTop")
                top = t.maxTotalThreadsPerThreadgroup >= 256 ? t : nil
            }
            psDown = down; psSearch = search; psMedian = median; psRender = render
            psPost = post; psConf = conf; psConsist = consist
            psSearchTop = top; psErode = erode
            psGlobal = glob; psSceneCut = cut; psPrior = prior
            optimized = opt
            return true
        } catch {
            vlog("Metal shaders (\(opt ? "v3 optimized" : "v1")) failed to compile / link. Compiler output:\n\(error)")
            return false
        }
    }

    static func supports(_ pb: CVPixelBuffer) -> Bool {
        let f = CVPixelBufferGetPixelFormatType(pb)
        return f == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    }

    static func tagColor(_ pb: CVPixelBuffer) {
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
    }

    // MARK: Public

    /// Generate frames for `phases` (0<t<1 interpolates, t>1 predicts ahead). If `post` is active the generated
    /// frames (and, if `includeCurrent`, the current frame) come back as picture-processed 10-bit buffers.
    func generate(previous: CVPixelBuffer, current: CVPixelBuffer, phases: [Float], extrapolate: Bool,
                  post: PostSettings, includeCurrent: Bool) throws -> (frames: [CVPixelBuffer], current: CVPixelBuffer?) {
        lock.lock()
        var locked = true
        defer { if locked { lock.unlock() } }
        let wallStart = DispatchTime.now().uptimeNanoseconds
        if tier == .v4 {
            let r = try generateV4(previous: previous, current: current, phases: phases, extrapolate: extrapolate,
                                   post: post, includeCurrent: includeCurrent)
            lastWallMs = Double(DispatchTime.now().uptimeNanoseconds &- wallStart) / 1_000_000
            return r
        }
        let hp = _highPerformance
        let w = CVPixelBufferGetWidth(current), h = CVPixelBufferGetHeight(current)
        try prepare(width: w, height: h, format: CVPixelBufferGetPixelFormatType(current), levels: hp ? 4 : 3)
        guard let pool = outPool, let cb = queue.makeCommandBufferWithUnretainedReferences() else {
            throw FrameGenError.setup("metal not ready")
        }

        var keep: [CVMetalTexture] = []
        let prevY = try tex(previous, 0, .r8Unorm, &keep), prevC = try tex(previous, 1, .rg8Unorm, &keep)
        let curY = try tex(current, 0, .r8Unorm, &keep), curC = try tex(current, 1, .rg8Unorm, &keep)

        // Pyramids: reuse the one built for `current` last time when `previous` is that same frame.
        let prevPyr: Pyramid, curPyr: Pyramid
        var buildPrev = false
        if let src = pyrBSource, src === previous, let b = pyrB, b.levels.count == levelCount {
            prevPyr = b
            curPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
        } else {
            prevPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
            curPyr = (pyrB?.levels.count == levelCount ? pyrB : nil) ?? makePyramid(w, h, levelCount)
            buildPrev = true
        }

        var enc = makeEncoder(cb)
        encodePyramids(enc, prevY: buildPrev ? prevY : nil, prevPyr, curY: curY, curPyr)   // ends with a barrier

        // v3: the temporal prior only applies when this pair continues the last one (prev == last cur) and the
        // flow anchor matches; the GPU additionally zeroes it after a scene cut.
        let temporalOK = optimized && psPrior != nil && priorValid && !buildPrev

        var hud: MTLTexture = _hudMask ?? zeroR!
        var hudCalled = false
        var raw: [CVPixelBuffer] = []
        var flowDoneFor: Float = -1
        var renderedSinceFlow = false
        for t in phases {
            // Prediction uses flow anchored at the newest frame (t = 1); interpolation anchors at the output phase.
            let searchT: Float = extrapolate ? 1.0 : t
            if searchT != flowDoneFor {
                if renderedSinceFlow { barrier(enc) }      // previous phase's render still reads flow/confidence
                encodeFlow(enc, prevPyr, curPyr, t: searchT, hp: hp, usePrior: temporalOK && searchT == priorAnchor)
                encodeConfidenceStage(enc, prevPyr, curPyr, t: searchT, hp: hp, extrapolate: extrapolate)
                if !hudCalled, let hook = _hudEncoder {
                    enc.endEncoding()
                    if let m = hook(cb, prevPyr.levels[0], curPyr.levels[0], flows[0]) { hud = m }
                    enc = makeEncoder(cb)
                }
                hudCalled = true
                flowDoneFor = searchT
                renderedSinceFlow = false
            }
            let out = try makeBuffer(pool, like: current)
            let outY = try tex(out, 0, .r8Unorm, &keep), outC = try tex(out, 1, .rg8Unorm, &keep)
            encodeRender(enc, t: t, extrapolate: extrapolate, hp: hp, hud: hud,
                         usePrior: temporalOK && searchT == priorAnchor,
                         prevY: prevY, curY: curY, outY: outY, prevC: prevC, curC: curC, outC: outC)
            renderedSinceFlow = true
            raw.append(out)
        }

        // v3: store this frame's final flow as next frame's temporal prior (zeroed on a scene cut). Runs after all
        // renders (which read the old prior) and concurrently with the picture pass.
        var updatedPrior = false
        if let pp = psPrior, let pt = priorTex, let ct = cutTex, flowDoneFor >= 0 {
            barrier(enc)
            enc.setComputePipelineState(pp)
            enc.setTexture(flows[0], index: 0)
            enc.setTexture(ct, index: 1)
            enc.setTexture(pt, index: 2)
            dispatch(enc, pp, pt)
            updatedPrior = true
        }

        var frames = raw
        var cur: CVPixelBuffer? = nil
        if post.active {
            barrier(enc)                                    // post reads the rendered frames
            frames = try raw.map { try encodePost(enc, $0, post, &keep) }
            if includeCurrent { cur = try encodePost(enc, current, post, &keep) }
        }
        enc.endEncoding()

        cb.commit()
        // Everything the next call needs is decided once the work is queued: commit it, then release the lock so the
        // picture pass for the next real frame (postProcess on the capture queue) never waits for this GPU work.
        pyrA = prevPyr; pyrB = curPyr; pyrBSource = current
        if updatedPrior { priorValid = true; priorAnchor = flowDoneFor }
        if psGlobal != nil && flowDoneFor >= 0 { globalValid = true }
        lock.unlock(); locked = false
        cb.waitUntilCompleted()
        withExtendedLifetime(keep) {}
        if let e = cb.error {
            // GPU timeout / page fault: nothing from this submission may feed the next frame.
            lock.lock(); pyrA = nil; pyrB = nil; pyrBSource = nil; priorValid = false; priorAnchor = -1; globalValid = false; lock.unlock()
            if let c = cache { CVMetalTextureCacheFlush(c, 0) }
            throw FrameGenError.processing("GPU: \(e.localizedDescription)")
        }
        lastGPUms = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        lastWallMs = Double(DispatchTime.now().uptimeNanoseconds &- wallStart) / 1_000_000
        GPUTimeline.shared.note(.gen, cb)
        genCount &+= 1
        if genCount % 120 == 0, let c = cache { CVMetalTextureCacheFlush(c, 0) }
        return (frames, cur)
    }

    /// Encode pyramids + flow for (prev, cur) anchored at cur (t = 1) into `cb`; returns the half-res flow texture
    /// (rg16Float, half-res px, prev(x - v) ≈ cur(x)). Valid until the next generate()/encodeMotion() call.
    func encodeMotion(previous: CVPixelBuffer, current: CVPixelBuffer, into cb: MTLCommandBuffer) throws -> MTLTexture {
        lock.lock(); defer { lock.unlock() }
        if tier == .v4 { return try encodeMotionV4(previous: previous, current: current, into: cb) }
        let hp = _highPerformance
        let w = CVPixelBufferGetWidth(current), h = CVPixelBufferGetHeight(current)
        try prepare(width: w, height: h, format: CVPixelBufferGetPixelFormatType(current), levels: hp ? 4 : 3)
        var keep: [CVMetalTexture] = []
        let prevY = try tex(previous, 0, .r8Unorm, &keep), curY = try tex(current, 0, .r8Unorm, &keep)
        let prevPyr: Pyramid, curPyr: Pyramid
        var buildPrev = false
        if let src = pyrBSource, src === previous, let b = pyrB, b.levels.count == levelCount {
            prevPyr = b
            curPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
        } else {
            prevPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
            curPyr = (pyrB?.levels.count == levelCount ? pyrB : nil) ?? makePyramid(w, h, levelCount)
            buildPrev = true
        }
        let enc = makeEncoder(cb)
        encodePyramids(enc, prevY: buildPrev ? prevY : nil, prevPyr, curY: curY, curPyr)
        encodeFlow(enc, prevPyr, curPyr, t: 1.0, hp: hp)
        enc.endEncoding()
        cb.addCompletedHandler { _ in _ = keep }
        pyrA = prevPyr; pyrB = curPyr; pyrBSource = current
        return flows[0]
    }

    /// Picture pass on a single frame (deband + levels + saturation) → 10-bit buffer.
    func postProcess(_ src: CVPixelBuffer, _ post: PostSettings) throws -> CVPixelBuffer {
        lock.lock()
        guard let cb = postQueue.makeCommandBufferWithUnretainedReferences() else {
            lock.unlock(); throw FrameGenError.setup("metal not ready")
        }
        var keep: [CVMetalTexture] = []
        let enc = makeEncoder(cb)
        let out: CVPixelBuffer
        do { out = try encodePost(enc, src, post, &keep) } catch { enc.endEncoding(); lock.unlock(); throw error }
        enc.endEncoding()
        lock.unlock()                                   // postPool / frameSeed / cache work is done; the wait needs no lock
        cb.commit()
        cb.waitUntilCompleted()
        withExtendedLifetime(keep) {}
        GPUTimeline.shared.note(.post, cb)
        if let e = cb.error { throw FrameGenError.processing("GPU: \(e.localizedDescription)") }
        return out
    }

    func reset() {
        lock.lock(); defer { lock.unlock() }
        pyrA = nil; pyrB = nil; pyrBSource = nil; key = ""
        priorValid = false; priorAnchor = -1; globalValid = false
        _lastSceneCut = false; _lastSceneChange = 0
        if let cache { CVMetalTextureCacheFlush(cache, 0) }      // release textures of the old stream's buffers
    }

    // MARK: Encoding

    private struct SearchParams {
        var t: Float; var radius: Int32; var lambda: Float; var hasInit: Int32
        var patch: Int32; var step: Float; var zeroCand: Int32
        // v3 (appended so the v1 shaders, which only read the prefix, keep working)
        var priorW: Float = 0; var hasPrior: Int32 = 0; var gScale: Float = 1; var hasGlobal: Int32 = 0; var pad: Int32 = 0
    }
    /// `usePrior` sits where v1 had `pad` (same layout); the v1 shaders ignore it.
    private struct RenderParams { var t: Float; var extrap: Int32; var maxShift: Float; var usePrior: Int32 }
    private struct ConsistParams { var t: Float; var extrap: Int32 }
    private struct ConfParams { var t: Float; var strict: Float }
    private struct PostParams {
        var threshold: Float; var radius: Float; var grain: Float; var frame: UInt32
        var black: Float; var white: Float; var sat: Float; var contrast: Float
        var lo: Float; var hi: Float; var chroma: Int32; var deband: Int32
    }

    private func makeEncoder(_ cb: MTLCommandBuffer) -> MTLComputeCommandEncoder {
        cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    }

    /// In a concurrent encoder Metal doesn't order dispatches: every dependent step needs a barrier.
    private func barrier(_ enc: MTLComputeCommandEncoder) {
        enc.memoryBarrier(scope: .textures)
    }

    /// Both pyramids level by level (prev and cur of the same level run concurrently). Ends with a barrier.
    private func encodePyramids(_ enc: MTLComputeCommandEncoder, prevY: MTLTexture?, _ pa: Pyramid, curY: MTLTexture, _ pb: Pyramid) {
        enc.setComputePipelineState(psDown)
        var srcP: MTLTexture? = prevY
        var srcC: MTLTexture = curY
        for i in 0..<pb.levels.count {
            if let sp = srcP {
                enc.setTexture(sp, index: 0); enc.setTexture(pa.levels[i], index: 1)
                dispatch(enc, psDown, pa.levels[i])
                srcP = pa.levels[i]
            }
            enc.setTexture(srcC, index: 0); enc.setTexture(pb.levels[i], index: 1)
            dispatch(enc, psDown, pb.levels[i])
            srcC = pb.levels[i]
            barrier(enc)
        }
    }

    private func encodeSearch(_ enc: MTLComputeCommandEncoder, prev: MTLTexture, cur: MTLTexture, initFlow: MTLTexture,
                              out: MTLTexture, _ p: SearchParams) {
        var p = p
        enc.setComputePipelineState(psSearch)
        enc.setTexture(prev, index: 0)
        enc.setTexture(cur, index: 1)
        enc.setTexture(initFlow, index: 2)
        enc.setTexture(out, index: 3)
        enc.setTexture((p.hasPrior != 0 ? priorTex : nil) ?? zeroRGBA, index: 4)
        enc.setTexture(globalTex ?? zeroRGBA, index: 5)
        enc.setBytes(&p, length: MemoryLayout<SearchParams>.stride, index: 0)
        dispatch(enc, psSearch, out)
    }

    /// Single-thread helper kernels (global motion, scene cut).
    private func dispatchOne(_ enc: MTLComputeCommandEncoder) {
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }

    /// Tiled coarsest-level search (integer offsets, t = 0 or 1, no initial vector).
    private func encodeSearchTop(_ enc: MTLComputeCommandEncoder, _ pst: MTLComputePipelineState, prev: MTLTexture, cur: MTLTexture,
                                 out: MTLTexture, _ p: SearchParams) {
        var p = p
        enc.setComputePipelineState(pst)
        enc.setTexture(prev, index: 0)
        enc.setTexture(cur, index: 1)
        enc.setTexture(out, index: 3)
        enc.setBytes(&p, length: MemoryLayout<SearchParams>.stride, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: (out.width + 15) / 16, height: (out.height + 15) / 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    }

    private func encodeMedian(_ enc: MTLComputeCommandEncoder, from: MTLTexture, to: MTLTexture) {
        enc.setComputePipelineState(psMedian)
        enc.setTexture(from, index: 0)
        enc.setTexture(to, index: 1)
        dispatch(enc, psMedian, to)
    }

    /// Coarse-to-fine symmetric search; result in flows[0] (1/2 res). Ends with a barrier.
    private func encodeFlow(_ enc: MTLComputeCommandEncoder, _ pa: Pyramid, _ pb: Pyramid, t: Float, hp: Bool, usePrior: Bool = false) {
        let top = levelCount - 1
        let half0 = Float(flows[0].width)
        for lvl in stride(from: top, through: 0, by: -1) {
            let radius: Int32 = lvl == top ? (hp ? 6 : 4) : (lvl == 0 ? 1 : 2)
            let patch: Int32 = lvl == 0 ? (hp ? 2 : 1) : 2
            let lambda: Float = lvl == top ? 0.004 : (lvl == 0 ? (hp ? 0.007 : 0.0025) : 0.006)   // 5x5 patch sums ~25/9 larger
            var sp = SearchParams(t: t, radius: radius, lambda: lambda, hasInit: lvl == top ? 0 : 1,
                                  patch: patch, step: 1, zeroCand: 1)
            // v3 extra candidates: camera motion (every level; the coarsest uses last frame's estimate) and the
            // temporal prior (fine levels only), plus a mild pull toward the prior.
            if optimized {
                sp.gScale = Float(flows[lvl].width) / half0
                sp.hasGlobal = (psGlobal != nil && (lvl != top || globalValid)) ? 1 : 0
                if usePrior && lvl <= 1 && priorTex != nil {
                    sp.hasPrior = 1
                    sp.priorW = lambda * 0.6
                }
            }
            if lvl == top, let pst = psSearchTop, t == 0 || t == 1, radius + patch <= 8 {
                encodeSearchTop(enc, pst, prev: pa.levels[lvl], cur: pb.levels[lvl], out: flowTmp[lvl], sp)
            } else {
                encodeSearch(enc, prev: pa.levels[lvl], cur: pb.levels[lvl],
                             initFlow: lvl == top ? flows[top] : flows[lvl + 1], out: flowTmp[lvl], sp)
            }
            barrier(enc)
            encodeMedian(enc, from: flowTmp[lvl], to: flows[lvl])
            barrier(enc)
            if lvl == top, let pg = psGlobal, let gt = globalTex {
                // Robust camera motion from the coarsest flow → candidate for every finer level (and next frame).
                var toHalf = half0 / Float(flows[top].width)
                enc.setComputePipelineState(pg)
                enc.setTexture(flows[top], index: 0)
                enc.setTexture(gt, index: 1)
                enc.setBytes(&toHalf, length: MemoryLayout<Float>.stride, index: 0)
                dispatchOne(enc)
                barrier(enc)
            }
        }
        if hp {
            // Quarter-pixel refinement (±0.5 px around the integer result), then an extra smoothing pass.
            encodeSearch(enc, prev: pa.levels[0], cur: pb.levels[0], initFlow: flows[0], out: flowTmp[0],
                         SearchParams(t: t, radius: 2, lambda: 0.001, hasInit: 1, patch: 1, step: 0.25, zeroCand: 0))
            barrier(enc)
            encodeMedian(enc, from: flowTmp[0], to: flows[0])
            barrier(enc)
        }
    }

    /// Per-pixel trust in the motion vectors (HUD, text, minimap and anything the search can't explain get 0, so
    /// the renderer shows the real frame there), its neighbourhood minimum, and in max mode the forward/backward
    /// consistency (occlusion) mask. Ends with a barrier.
    private func encodeConfidenceStage(_ enc: MTLComputeCommandEncoder, _ pa: Pyramid, _ pb: Pyramid,
                                       t: Float, hp: Bool, extrapolate: Bool) {
        var cp = ConfParams(t: t, strict: _strictness)
        enc.setComputePipelineState(psConf)
        enc.setTexture(pa.levels[0], index: 0)
        enc.setTexture(pb.levels[0], index: 1)
        enc.setTexture(flows[0], index: 2)
        enc.setTexture(confMask!, index: 3)
        enc.setBytes(&cp, length: MemoryLayout<ConfParams>.stride, index: 0)
        dispatch(enc, psConf, confMask!)
        if let ps = psSceneCut, let ct = cutTex {
            // v3: cut / flash / menu detector (mean motion-compensated error) → renderer shows the real frame.
            var tt = t
            enc.setComputePipelineState(ps)
            enc.setTexture(pa.levels[0], index: 0)
            enc.setTexture(pb.levels[0], index: 1)
            enc.setTexture(flows[0], index: 2)
            enc.setTexture(ct, index: 3)
            enc.setBytes(&tt, length: MemoryLayout<Float>.stride, index: 0)
            dispatchOne(enc)
        }

        let consist = hp && flowF != nil && flowB != nil && flowTmpF != nil && flowTmpB != nil && occMask != nil
        if consist {
            // Forward (anchored at prev) and backward (anchored at cur) flow, seeded from the main flow; these run
            // concurrently with the confidence pass (separate scratch textures).
            encodeSearch(enc, prev: pa.levels[0], cur: pb.levels[0], initFlow: flows[0], out: flowTmpF!,
                         SearchParams(t: 0, radius: 1, lambda: 0.0025, hasInit: 1, patch: 1, step: 1, zeroCand: 1))
            encodeSearch(enc, prev: pa.levels[0], cur: pb.levels[0], initFlow: flows[0], out: flowTmpB!,
                         SearchParams(t: 1, radius: 1, lambda: 0.0025, hasInit: 1, patch: 1, step: 1, zeroCand: 1))
        }
        barrier(enc)
        if let pe = psErode, let ce = confEroded {
            enc.setComputePipelineState(pe)
            enc.setTexture(confMask!, index: 0)
            enc.setTexture(ce, index: 1)
            dispatch(enc, pe, ce)
        }
        if consist {
            encodeMedian(enc, from: flowTmpF!, to: flowF!)
            encodeMedian(enc, from: flowTmpB!, to: flowB!)
        }
        barrier(enc)
        if consist {
            var cs = ConsistParams(t: t, extrap: extrapolate ? 1 : 0)
            enc.setComputePipelineState(psConsist)
            enc.setTexture(flows[0], index: 0)
            enc.setTexture(flowF!, index: 1)
            enc.setTexture(flowB!, index: 2)
            enc.setTexture(occMask!, index: 3)
            enc.setBytes(&cs, length: MemoryLayout<ConsistParams>.stride, index: 0)
            dispatch(enc, psConsist, occMask!)
            barrier(enc)
        }
    }

    /// Luma and chroma planes of one generated frame (independent → run concurrently).
    private func encodeRender(_ enc: MTLComputeCommandEncoder, t: Float, extrapolate: Bool, hp: Bool, hud: MTLTexture,
                              usePrior: Bool = false,
                              prevY: MTLTexture, curY: MTLTexture, outY: MTLTexture,
                              prevC: MTLTexture, curC: MTLTexture, outC: MTLTexture) {
        // Optimized shaders read the pre-eroded confidence (1 tap); v1 shaders do the 9-tap minimum themselves.
        let confTex: MTLTexture = (optimized && psErode != nil && confEroded != nil) ? confEroded! : confMask!
        enc.setComputePipelineState(psRender)
        enc.setTexture(flows[0], index: 2)
        enc.setTexture(confTex, index: 4)
        enc.setTexture(hp ? (occMask ?? onesRG) : onesRG, index: 5)
        enc.setTexture(hud, index: 6)
        let up: Int32 = (usePrior && priorTex != nil && optimized) ? 1 : 0
        enc.setTexture((up != 0 ? priorTex : nil) ?? zeroRGBA, index: 7)
        enc.setTexture((optimized ? cutTex : nil) ?? zeroRGBA, index: 8)
        // Cap how far a predicted frame may move content: ~72 px at 1080p, scaled to each plane.
        var ry = RenderParams(t: t, extrap: extrapolate ? 1 : 0, maxShift: 72.0 * Float(outY.width) / 1920.0, usePrior: up)
        enc.setBytes(&ry, length: MemoryLayout<RenderParams>.stride, index: 0)
        enc.setTexture(prevY, index: 0); enc.setTexture(curY, index: 1); enc.setTexture(outY, index: 3)
        dispatch(enc, psRender, outY)
        var rc = RenderParams(t: t, extrap: extrapolate ? 1 : 0, maxShift: 72.0 * Float(outC.width) / 1920.0, usePrior: up)
        enc.setBytes(&rc, length: MemoryLayout<RenderParams>.stride, index: 0)
        enc.setTexture(prevC, index: 0); enc.setTexture(curC, index: 1); enc.setTexture(outC, index: 3)
        dispatch(enc, psRender, outC)
    }

    private func encodePost(_ enc: MTLComputeCommandEncoder, _ src: CVPixelBuffer, _ post: PostSettings,
                            _ keep: inout [CVMetalTexture]) throws -> CVPixelBuffer {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        let full = CVPixelBufferGetPixelFormatType(src) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        let outFmt = full ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        let k = "\(w)x\(h)x\(outFmt)"
        if postPool == nil || postKey != k {
            postPool = makePool(w, h, outFmt, min: 14)
            postKey = k
        }
        guard let pool = postPool else { throw FrameGenError.setup("post pool") }
        let out = try makeBuffer(pool, like: src)
        let sy = try tex(src, 0, .r8Unorm, &keep), sc = try tex(src, 1, .rg8Unorm, &keep)
        let dy = try tex(out, 0, .r16Unorm, &keep), dc = try tex(out, 1, .rg16Unorm, &keep)
        frameSeed &+= 1
        let lo: Float = full ? 0 : 16.0 / 255.0, hi: Float = full ? 1 : 235.0 / 255.0
        enc.setComputePipelineState(psPost)
        var py = PostParams(threshold: 0.011, radius: 14, grain: 0.0016, frame: frameSeed, black: post.black, white: post.white,
                            sat: post.saturation, contrast: post.contrast, lo: lo, hi: hi, chroma: 0, deband: post.deband ? 1 : 0)
        enc.setBytes(&py, length: MemoryLayout<PostParams>.stride, index: 0)
        enc.setTexture(sy, index: 0); enc.setTexture(dy, index: 1)
        dispatch(enc, psPost, dy)
        var pc = py
        pc.threshold = 0.009; pc.radius = 7; pc.grain = 0.0008; pc.frame = frameSeed &+ 7919; pc.chroma = 1
        enc.setBytes(&pc, length: MemoryLayout<PostParams>.stride, index: 0)
        enc.setTexture(sc, index: 0); enc.setTexture(dc, index: 1)
        dispatch(enc, psPost, dc)
        return out
    }

    // MARK: v4 engine (bidirectional flow, resolve + render per phase)

    private struct Search4Params {
        var sgn: Float; var radius: Int32; var lambda: Float; var hasInit: Int32
        var patch: Int32; var hasPrior: Int32; var hasGlobal: Int32; var subpix: Int32
        var globalScale: Float; var priorPull: Float; var devW: Float; var pad: Float
    }
    private struct Resolve4Params {
        var t: Float; var extrap: Int32; var hasF: Int32; var hasPrior: Int32
        var strict: Float; var maxShift: Float; var speedLimit: Float; var occTol: Float
    }
    private struct Render4Params { var t: Float; var extrap: Int32; var pad0: Float; var pad1: Float }
    private struct Cut4Params { var threshold: Float; var hasHist: Int32; var pad0: Float; var pad1: Float }

    /// Compiles the v4 library (self-contained: includes `post`). Logs the compiler output / missing kernels.
    private func buildV4(_ src: String) -> Bool {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let lib: MTLLibrary
        do {
            lib = try device.makeLibrary(source: src, options: nil)
        } catch {
            vlog("Metal shaders (v4) FAILED to compile — falling back to v3. Compiler output:\n\(error)")
            return false
        }
        var missing: [String] = []
        func ps(_ name: String) -> MTLComputePipelineState? {
            guard let f = lib.makeFunction(name: name) else {
                missing.append(name)
                vlog("Metal shaders (v4): makeFunction(\"\(name)\") returned nil. Library has: \(lib.functionNames.sorted().joined(separator: ", "))")
                return nil
            }
            do { return try device.makeComputePipelineState(function: f) }
            catch {
                missing.append(name)
                vlog("Metal shaders (v4): pipeline \"\(name)\" failed: \(error)")
                return nil
            }
        }
        let down = ps("down2"), search = ps("search4"), median = ps("vmedian4"), glob = ps("globalMotion4")
        let cut = ps("sceneCut4"), resolve = ps("resolve4"), render = ps("render4"), post = ps("post")
        let pyr = ps("pyr4"), hist = ps("sceneHist4")
        guard let down, let search, let median, let glob, let cut, let resolve, let render, let post else {
            vlog("Metal shaders (v4): required kernels missing (\(missing.joined(separator: ", "))) — falling back to v3")
            return false
        }
        guard glob.maxTotalThreadsPerThreadgroup >= 64 else {
            vlog("Metal shaders (v4): globalMotion4 can't run 64 threads per threadgroup — falling back to v3")
            return false
        }
        p4Down = down; p4Search = search; p4Median = median; p4Global = glob
        p4Cut = cut; p4Resolve = resolve; p4Render = render
        psPost = post
        // Optional kernels (need 256-thread threadgroups); without them: 4-pass pyramid / no histogram cut test.
        p4Pyr = (pyr?.maxTotalThreadsPerThreadgroup ?? 0) >= 256 ? pyr : nil
        p4Hist = (hist?.maxTotalThreadsPerThreadgroup ?? 0) >= 256 ? hist : nil
        if p4Pyr == nil { vlog("Metal shaders (v4): fused pyramid unavailable — using 4-pass pyramid") }
        if p4Hist == nil { vlog("Metal shaders (v4): histogram scene-cut test unavailable — motion test only") }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        vlog(String(format: "Metal shaders (v4) compiled in %.0f ms", ms))
        return true
    }

    private func prepareV4(width w: Int, height h: Int, format: OSType, key k: String) throws {
        levelCount = 4
        fB = []; fF = []; tB = []; tF = []
        var lw = w, lh = h
        for _ in 0..<4 {
            lw = (lw + 1) / 2; lh = (lh + 1) / 2
            fB.append(makeTex(lw, lh, .rg16Float)); fF.append(makeTex(lw, lh, .rg16Float))
            tB.append(makeTex(lw, lh, .rg16Float)); tF.append(makeTex(lw, lh, .rg16Float))
        }
        let hw = fB[0].width, hh = fB[0].height
        fBprev = makeTex(hw, hh, .rg16Float)
        resTex = [makeTex(hw, hh, .rgba16Float), makeTex(hw, hh, .rgba16Float)]
        histTex = makeTex(9, 1, .rgba32Float)
        globalTex = makeTex(1, 1, .rg32Float)
        cutTex = makeTex(1, 1, .rgba32Float)
        // v3-only resources are not used by v4.
        flows = []; flowTmp = []; confMask = nil; confEroded = nil; priorTex = nil
        flowF = nil; flowB = nil; flowTmpF = nil; flowTmpB = nil; occMask = nil
        priorValid = false; priorAnchor = -1; globalValid = false
        guard let pool = makePool(w, h, format, min: 10) else { throw FrameGenError.setup("output pool") }
        outPool = pool
        pyrA = nil; pyrB = nil; pyrBSource = nil
        key = k
        vlog("Metal frame gen ready \(w)x\(h) on \(device.name) [v4\(p4Pyr != nil ? ", fused pyramid" : "")\(p4Hist != nil ? ", histogram cut" : "")]")
    }

    /// v4 generate (lock held by the caller). One command buffer: pyramid → forward+backward flow (4 levels,
    /// both directions concurrently) → scene cut → HUD hook → per phase: resolve (half res) + render (2 planes)
    /// → picture pass. The flow is computed once per input frame regardless of how many phases are requested.
    private func generateV4(previous: CVPixelBuffer, current: CVPixelBuffer, phases: [Float], extrapolate: Bool,
                            post: PostSettings, includeCurrent: Bool) throws -> (frames: [CVPixelBuffer], current: CVPixelBuffer?) {
        let hp = _highPerformance
        let w = CVPixelBufferGetWidth(current), h = CVPixelBufferGetHeight(current)
        try prepare(width: w, height: h, format: CVPixelBufferGetPixelFormatType(current), levels: 4)
        guard let pool = outPool, let cb = queue.makeCommandBufferWithUnretainedReferences() else {
            throw FrameGenError.setup("metal not ready")
        }
        var keep: [CVMetalTexture] = []
        let prevY = try tex(previous, 0, .r8Unorm, &keep), prevC = try tex(previous, 1, .rg8Unorm, &keep)
        let curY = try tex(current, 0, .r8Unorm, &keep), curC = try tex(current, 1, .rg8Unorm, &keep)

        let prevPyr: Pyramid, curPyr: Pyramid
        var buildPrev = false
        if let src = pyrBSource, src === previous, let b = pyrB, b.levels.count == levelCount {
            prevPyr = b
            curPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
        } else {
            prevPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
            curPyr = (pyrB?.levels.count == levelCount ? pyrB : nil) ?? makePyramid(w, h, levelCount)
            buildPrev = true
        }

        var enc = makeEncoder(cb)
        encodePyramids4(enc, prevY: buildPrev ? prevY : nil, prevPyr, curY: curY, curPyr)     // ends with a barrier

        // Temporal reuse only when this pair continues the last one (prev == last cur) and no cut happened.
        let temporalOK = _temporalReuse && priorValid && !buildPrev
        let needF = !extrapolate || hp           // forward flow: always for interpolation, for prediction in max mode
        let doFlow = !phases.isEmpty
        var hud: MTLTexture = _hudMask ?? zeroR!
        var raw: [CVPixelBuffer] = []
        var frames: [CVPixelBuffer] = []
        var cur: CVPixelBuffer? = nil
        // Anything below can throw (buffer pools, texture cache): always close the open encoder before rethrowing
        // so an exhausted pool can't trip Metal's "encoder released without endEncoding" assertion.
        do {
            if doFlow {
                let histOK = encodeFlow4(enc, prevPyr, curPyr, needF: needF, hp: hp, usePrior: temporalOK, withHist: true)
                encodeCut4(enc, prevPyr, curPyr, histOK: histOK)
                barrier(enc)
                if let hook = _hudEncoder {
                    enc.endEncoding()
                    if let m = hook(cb, prevPyr.levels[0], curPyr.levels[0], fB[0]) { hud = m }
                    enc = makeEncoder(cb)
                }
                for (i, t) in phases.enumerated() {
                    // Two resolve textures alternate, so phase i+1's resolve overlaps phase i's render.
                    let rt = resTex[i & 1]
                    encodeResolve4(enc, prevPyr, curPyr, out: rt, t: t, extrapolate: extrapolate, hasF: needF, usePrior: temporalOK)
                    barrier(enc)
                    let out = try makeBuffer(pool, like: current)
                    let outY = try tex(out, 0, .r8Unorm, &keep), outC = try tex(out, 1, .rg8Unorm, &keep)
                    encodeRender4(enc, res: rt, t: t, extrapolate: extrapolate, hud: hud,
                                  prevY: prevY, curY: curY, outY: outY, prevC: prevC, curC: curC, outC: outC)
                    raw.append(out)
                }
            }

            frames = raw
            if post.active {
                barrier(enc)
                frames = try raw.map { try encodePost(enc, $0, post, &keep) }
                if includeCurrent { cur = try encodePost(enc, current, post, &keep) }
            }
        } catch {
            enc.endEncoding()
            priorValid = false
            throw error
        }
        enc.endEncoding()

        cb.commit()
        // Wait WITHOUT the lock (generate() holds it): the next real frame's picture pass (postProcess, capture queue)
        // must never block behind this GPU work. Only the serial frame-gen queue touches the pyramid/flow state, so it
        // can't change meanwhile; re-take the lock for the bookkeeping below (generate()'s defer releases it).
        lock.unlock()
        cb.waitUntilCompleted()
        lock.lock()
        if let e = cb.error {
            priorValid = false; globalValid = false; pyrBSource = nil
            throw FrameGenError.processing("GPU: \(e.localizedDescription)")
        }
        lastGPUms = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        GPUTimeline.shared.note(.gen, cb)
        withExtendedLifetime(keep) {}
        genCount &+= 1
        if genCount % 120 == 0, let c = cache { CVMetalTextureCacheFlush(c, 0) }
        pyrA = prevPyr; pyrB = curPyr; pyrBSource = current
        if doFlow {
            if let cbuf = cutBuf {
                let c = cbuf.contents().bindMemory(to: Float.self, capacity: 4)
                _lastSceneCut = c[0] > 0.5
                _lastSceneChange = c[1]
            }
            // This frame's backward flow becomes next frame's temporal prior (pointer swap, no copy).
            if let p = fBprev { let tmp = fB[0]; fB[0] = p; fBprev = tmp }
            priorValid = !_lastSceneCut
            globalValid = !_lastSceneCut
        } else {
            priorValid = false                   // no flow this call → the stored prior is now two frames old
        }
        return (frames, cur)
    }

    /// v4 encodeMotion (lock held by the caller): backward flow only, anchored at `current`.
    private func encodeMotionV4(previous: CVPixelBuffer, current: CVPixelBuffer, into cb: MTLCommandBuffer) throws -> MTLTexture {
        let hp = _highPerformance
        let w = CVPixelBufferGetWidth(current), h = CVPixelBufferGetHeight(current)
        try prepare(width: w, height: h, format: CVPixelBufferGetPixelFormatType(current), levels: 4)
        var keep: [CVMetalTexture] = []
        let prevY = try tex(previous, 0, .r8Unorm, &keep), curY = try tex(current, 0, .r8Unorm, &keep)
        let prevPyr: Pyramid, curPyr: Pyramid
        var buildPrev = false
        if let src = pyrBSource, src === previous, let b = pyrB, b.levels.count == levelCount {
            prevPyr = b
            curPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
        } else {
            prevPyr = (pyrA?.levels.count == levelCount ? pyrA : nil) ?? makePyramid(w, h, levelCount)
            curPyr = (pyrB?.levels.count == levelCount ? pyrB : nil) ?? makePyramid(w, h, levelCount)
            buildPrev = true
        }
        let temporalOK = _temporalReuse && priorValid && !buildPrev
        let enc = makeEncoder(cb)
        encodePyramids4(enc, prevY: buildPrev ? prevY : nil, prevPyr, curY: curY, curPyr)
        encodeFlow4(enc, prevPyr, curPyr, needF: false, hp: hp, usePrior: temporalOK, withHist: false)
        enc.endEncoding()
        cb.addCompletedHandler { _ in _ = keep }
        pyrA = prevPyr; pyrB = curPyr; pyrBSource = current
        let out = fB[0]
        if let p = fBprev { fB[0] = p; fBprev = out }
        priorValid = true; globalValid = true
        return out
    }

    /// Both pyramids (4 levels). Fused single pass per image when available, else 4 chained 2x2 passes.
    /// Ends with a barrier.
    private func encodePyramids4(_ enc: MTLComputeCommandEncoder, prevY: MTLTexture?, _ pa: Pyramid, curY: MTLTexture, _ pb: Pyramid) {
        if let pp = p4Pyr, pb.levels.count == 4, pa.levels.count == 4 {
            enc.setComputePipelineState(pp)
            func run(_ src: MTLTexture, _ p: Pyramid) {
                enc.setTexture(src, index: 0)
                for i in 0..<4 { enc.setTexture(p.levels[i], index: 1 + i) }
                let l0 = p.levels[0]
                enc.dispatchThreadgroups(MTLSize(width: (l0.width + 15) / 16, height: (l0.height + 15) / 16, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            }
            if let sp = prevY { run(sp, pa) }
            run(curY, pb)
            barrier(enc)
            return
        }
        enc.setComputePipelineState(p4Down)
        var srcP: MTLTexture? = prevY
        var srcC: MTLTexture = curY
        for i in 0..<pb.levels.count {
            if let sp = srcP {
                enc.setTexture(sp, index: 0); enc.setTexture(pa.levels[i], index: 1)
                dispatch(enc, p4Down, pa.levels[i])
                srcP = pa.levels[i]
            }
            enc.setTexture(srcC, index: 0); enc.setTexture(pb.levels[i], index: 1)
            dispatch(enc, p4Down, pb.levels[i])
            srcC = pb.levels[i]
            barrier(enc)
        }
    }

    private func encodeSearch4(_ enc: MTLComputeCommandEncoder, fix: MTLTexture, mov: MTLTexture, initF: MTLTexture,
                               out: MTLTexture, prior: MTLTexture, _ p: Search4Params) {
        var p = p
        enc.setComputePipelineState(p4Search)
        enc.setTexture(fix, index: 0)
        enc.setTexture(mov, index: 1)
        enc.setTexture(initF, index: 2)
        enc.setTexture(out, index: 3)
        enc.setTexture(prior, index: 4)
        enc.setTexture(globalTex ?? zeroRGBA, index: 5)
        enc.setBytes(&p, length: MemoryLayout<Search4Params>.stride, index: 0)
        dispatch(enc, p4Search, out)
    }

    private func encodeMedian4(_ enc: MTLComputeCommandEncoder, from: MTLTexture, to: MTLTexture) {
        enc.setComputePipelineState(p4Median)
        enc.setTexture(from, index: 0)
        enc.setTexture(to, index: 1)
        dispatch(enc, p4Median, to)
    }

    /// Coarse-to-fine flow over 4 levels (1/16 … 1/2 res): backward flow F_b (anchored at cur) into fB, and when
    /// `needF` forward flow F_f (anchored at prev) into fF; the two directions run concurrently level by level.
    /// Also dispatches the scene histogram (independent work that overlaps the coarse levels). Ends with a barrier.
    /// Returns whether the histogram was encoded.
    @discardableResult
    private func encodeFlow4(_ enc: MTLComputeCommandEncoder, _ pa: Pyramid, _ pb: Pyramid, needF: Bool, hp: Bool,
                             usePrior: Bool, withHist: Bool) -> Bool {
        var histOK = false
        if withHist, let ph = p4Hist, let ht = histTex, pa.levels.count > 1 {
            enc.setComputePipelineState(ph)
            enc.setTexture(pa.levels[1], index: 0)
            enc.setTexture(pb.levels[1], index: 1)
            enc.setTexture(ht, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 3, height: 3, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            histOK = true
        }
        let top = fB.count - 1
        let halfW = Float(fB[0].width)
        let prior: MTLTexture = (usePrior ? fBprev : nil) ?? zeroRGBA
        for lvl in stride(from: top, through: 0, by: -1) {
            let isTop = lvl == top
            // Top (1/16): wide search around {0, last camera motion, last flow}; then ±2 at 1/8 and ±1 below
            // (stage-1 candidates carry the coarse/temporal/camera hypotheses, so small radii suffice).
            let radius: Int32 = isTop ? (hp ? 6 : 5) : (lvl == top - 1 ? 2 : 1)
            let patch: Int32 = lvl == 0 ? (hp ? 2 : 1) : 2
            let lambda: Float = isTop ? 0.004 : (lvl == 0 ? (hp ? 0.007 : 0.0025) : 0.006)
            var sp = Search4Params(sgn: -1, radius: radius, lambda: lambda, hasInit: isTop ? 0 : 1,
                                   patch: patch, hasPrior: usePrior ? 1 : 0,
                                   hasGlobal: (!isTop || globalValid) ? 1 : 0, subpix: lvl == 0 ? 1 : 0,
                                   globalScale: Float(fB[lvl].width) / halfW,
                                   priorPull: (usePrior && lvl <= 1) ? lambda * 0.6 : 0,
                                   devW: isTop ? 0.5 : 1.2, pad: 0)
            encodeSearch4(enc, fix: pb.levels[lvl], mov: pa.levels[lvl], initF: isTop ? zeroRGBA : fB[lvl + 1],
                          out: tB[lvl], prior: prior, sp)
            if needF {
                sp.sgn = 1
                encodeSearch4(enc, fix: pa.levels[lvl], mov: pb.levels[lvl], initF: isTop ? zeroRGBA : fF[lvl + 1],
                              out: tF[lvl], prior: prior, sp)
            }
            barrier(enc)
            encodeMedian4(enc, from: tB[lvl], to: fB[lvl])
            if needF { encodeMedian4(enc, from: tF[lvl], to: fF[lvl]) }
            barrier(enc)
            if isTop, let gt = globalTex {
                // Robust camera motion from the coarsest backward flow → candidate for every finer level (and the
                // next frame's top level).
                var toHalf = halfW / Float(fB[top].width)
                enc.setComputePipelineState(p4Global)
                enc.setTexture(fB[top], index: 0)
                enc.setTexture(gt, index: 1)
                enc.setBytes(&toHalf, length: MemoryLayout<Float>.stride, index: 0)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                barrier(enc)
            }
        }
        return histOK
    }

    private func encodeCut4(_ enc: MTLComputeCommandEncoder, _ pa: Pyramid, _ pb: Pyramid, histOK: Bool) {
        guard let ct = cutTex, let cbuf = cutBuf else { return }
        var p = Cut4Params(threshold: _sceneCutThreshold, hasHist: histOK ? 1 : 0, pad0: 0, pad1: 0)
        enc.setComputePipelineState(p4Cut)
        enc.setTexture(pa.levels[0], index: 0)
        enc.setTexture(pb.levels[0], index: 1)
        enc.setTexture(fB[0], index: 2)
        enc.setTexture(histTex ?? zeroRGBA, index: 3)
        enc.setTexture(ct, index: 4)
        enc.setBytes(&p, length: MemoryLayout<Cut4Params>.stride, index: 0)
        enc.setBuffer(cbuf, offset: 0, index: 1)
        dispatchOne(enc)
    }

    private func encodeResolve4(_ enc: MTLComputeCommandEncoder, _ pa: Pyramid, _ pb: Pyramid, out: MTLTexture, t: Float,
                                extrapolate: Bool, hasF: Bool, usePrior: Bool) {
        // Cap how far a predicted frame may move content: ~72 px at 1080p (= 36 half-res px).
        var p = Resolve4Params(t: t, extrap: extrapolate ? 1 : 0, hasF: hasF ? 1 : 0, hasPrior: (usePrior && fBprev != nil) ? 1 : 0,
                               strict: _strictness, maxShift: 36.0 * Float(out.width) / 960.0,
                               speedLimit: _speedLimit, occTol: 0.8)
        enc.setComputePipelineState(p4Resolve)
        enc.setTexture(pa.levels[0], index: 0)
        enc.setTexture(pb.levels[0], index: 1)
        enc.setTexture(fB[0], index: 2)
        enc.setTexture(hasF ? fF[0] : fB[0], index: 3)
        enc.setTexture(out, index: 4)
        enc.setTexture(globalTex ?? zeroRGBA, index: 5)
        enc.setTexture((p.hasPrior != 0 ? fBprev : nil) ?? zeroRGBA, index: 6)
        enc.setBytes(&p, length: MemoryLayout<Resolve4Params>.stride, index: 0)
        dispatch(enc, p4Resolve, out)
    }

    private func encodeRender4(_ enc: MTLComputeCommandEncoder, res: MTLTexture, t: Float, extrapolate: Bool, hud: MTLTexture,
                               prevY: MTLTexture, curY: MTLTexture, outY: MTLTexture,
                               prevC: MTLTexture, curC: MTLTexture, outC: MTLTexture) {
        var rp = Render4Params(t: t, extrap: extrapolate ? 1 : 0, pad0: 0, pad1: 0)
        enc.setComputePipelineState(p4Render)
        enc.setTexture(res, index: 2)
        enc.setTexture(hud, index: 4)
        enc.setTexture(cutTex ?? zeroRGBA, index: 5)
        enc.setBytes(&rp, length: MemoryLayout<Render4Params>.stride, index: 0)
        enc.setTexture(prevY, index: 0); enc.setTexture(curY, index: 1); enc.setTexture(outY, index: 3)
        dispatch(enc, p4Render, outY)
        enc.setTexture(prevC, index: 0); enc.setTexture(curC, index: 1); enc.setTexture(outC, index: 3)
        dispatch(enc, p4Render, outC)
    }

    // MARK: Setup / helpers

    private func tex(_ pb: CVPixelBuffer, _ plane: Int, _ fmt: MTLPixelFormat, _ keep: inout [CVMetalTexture]) throws -> MTLTexture {
        guard let cache else { throw FrameGenError.setup("no texture cache") }
        var cv: CVMetalTexture?
        let st = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, fmt,
                    CVPixelBufferGetWidthOfPlane(pb, plane), CVPixelBufferGetHeightOfPlane(pb, plane), plane, &cv)
        guard st == kCVReturnSuccess, let cv, let t = CVMetalTextureGetTexture(cv) else { throw FrameGenError.processing("texture \(st)") }
        keep.append(cv)
        return t
    }

    private func makePool(_ w: Int, _ h: Int, _ fmt: OSType, min: Int) -> CVPixelBufferPool? {
        var pool: CVPixelBufferPool?
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: fmt,
            kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: min] as CFDictionary, attrs as CFDictionary, &pool)
        return pool
    }

    private func makeBuffer(_ pool: CVPixelBufferPool, like src: CVPixelBuffer) throws -> CVPixelBuffer {
        var out: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &out) == kCVReturnSuccess, let out else {
            throw FrameGenError.processing("out of buffers")
        }
        Self.tagColor(out)
        return out
    }

    private func prepare(width w: Int, height h: Int, format: OSType, levels: Int) throws {
        let k = "\(w)x\(h)x\(format)x\(levels)"
        guard k != key else { return }
        if tier == .v4 { try prepareV4(width: w, height: h, format: format, key: k); return }
        levelCount = levels
        flows = []; flowTmp = []
        var lw = w, lh = h
        for _ in 0..<levels {
            lw = (lw + 1) / 2; lh = (lh + 1) / 2
            flows.append(makeTex(lw, lh, .rg16Float))
            flowTmp.append(makeTex(lw, lh, .rg16Float))
        }
        let hw = flows[0].width, hh = flows[0].height
        confMask = makeTex(hw, hh, .r16Float)
        confEroded = makeTex(hw, hh, .r16Float)
        priorTex = makeTex(hw, hh, .rgba16Float)
        globalTex = makeTex(1, 1, .rg32Float)
        cutTex = makeTex(1, 1, .rgba32Float)
        priorValid = false; priorAnchor = -1; globalValid = false
        if levels > 3 {
            flowF = makeTex(hw, hh, .rg16Float)
            flowB = makeTex(hw, hh, .rg16Float)
            flowTmpF = makeTex(hw, hh, .rg16Float)
            flowTmpB = makeTex(hw, hh, .rg16Float)
            occMask = makeTex(hw, hh, .rg16Float)
        } else {
            flowF = nil; flowB = nil; flowTmpF = nil; flowTmpB = nil; occMask = nil
        }
        guard let pool = makePool(w, h, format, min: 10) else { throw FrameGenError.setup("output pool") }
        outPool = pool
        pyrA = nil; pyrB = nil; pyrBSource = nil
        key = k
        vlog("Metal frame gen ready \(w)x\(h) on \(device.name)\(levels > 3 ? " (max mode)" : "")\(optimized ? " [optimized]" : " [v1 shaders]")")
    }

    private func makeTex(_ w: Int, _ h: Int, _ fmt: MTLPixelFormat) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return device.makeTexture(descriptor: d)!
    }

    private func makeConstTex(_ fmt: MTLPixelFormat, bytes: [UInt8]) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: 1, height: 1, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        let t = device.makeTexture(descriptor: d)!
        bytes.withUnsafeBytes { raw in
            t.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: bytes.count)
        }
        return t
    }

    private func makePyramid(_ w: Int, _ h: Int, _ n: Int) -> Pyramid {
        var lv: [MTLTexture] = []
        var lw = w, lh = h
        for _ in 0..<n { lw = (lw + 1) / 2; lh = (lh + 1) / 2; lv.append(makeTex(lw, lh, .r16Float)) }
        return Pyramid(levels: lv)
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ ps: MTLComputePipelineState, _ target: MTLTexture) {
        let tw = ps.threadExecutionWidth
        let th = max(1, ps.maxTotalThreadsPerThreadgroup / tw)
        enc.dispatchThreads(MTLSize(width: target.width, height: target.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: min(th, 16), depth: 1))
    }

    // MARK: Shaders (v4 — preferred; self-contained library)

    private static let shaderSourceV4 = """
    #include <metal_stdlib>
    using namespace metal;

    // Flux frame-gen shaders v4. Ideas ported (re-implemented, no code copied verbatim) from:
    //  - AMD FidelityFX SDK / FSR 3 optical flow + frame interpolation (MIT): candidate-based flow upscaling
    //    (pick the best of the 4 nearest coarse vectors instead of bilinear blending), vector-median flow filter,
    //    3x3 regional luma histograms + symmetric KL divergence for scene-change detection, bidirectional
    //    (prev/cur) sampling with per-side disocclusion weights.
    //  - RIFE (MIT): backward warping of both frames toward time t with a per-pixel fusion weight.

    constexpr sampler lin(coord::pixel, address::clamp_to_edge, filter::linear);
    constexpr sampler nlin(coord::normalized, address::clamp_to_edge, filter::linear);

    struct Search4Params { float sgn; int radius; float lambda; int hasInit;
                           int patch; int hasPrior; int hasGlobal; int subpix;
                           float globalScale; float priorPull; float devW; float pad; };
    struct Resolve4Params { float t; int extrap; int hasF; int hasPrior;
                            float strict; float maxShift; float speedLimit; float occTol; };
    struct Render4Params { float t; int extrap; float pad0; float pad1; };
    struct Cut4Params { float threshold; int hasHist; float pad0; float pad1; };
    struct PostParams { float threshold; float radius; float grain; uint frame;
                        float black; float white; float sat; float contrast;
                        float lo; float hi; int chroma; int deband; };

    inline float rnd(uint2 p, uint seed) {
        uint h = p.x * 1973u + p.y * 9277u + seed * 26699u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h ^= h >> 16;
        return float(h & 0xFFFFFFu) / 16777216.0;
    }

    // 1 well inside the picture, falling to 0 at the border (avoids smearing/stretching edge pixels).
    inline float inside(float2 p, float2 sz) {
        float e = min(min(p.x, p.y), min(sz.x - p.x, sz.y - p.y));
        return smoothstep(0.0, 2.0, e);
    }

    // 2x2 box downsample (one bilinear tap at the block centre). Used only if pyr4 is unavailable.
    kernel void down2(texture2d<half, access::sample> src [[texture(0)]],
                      texture2d<half, access::write>  dst [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 p = float2(gid) * 2.0 + 1.0;
        dst.write(half4(src.sample(lin, p).r, 0.0h, 0.0h, 1.0h), gid);
    }

    // Whole 4-level luma pyramid in one pass (FSR3 "luminance pyramid" / SPD idea): each 16x16 threadgroup
    // writes 16x16 texels of level 0 (1/2 res) and reduces them in threadgroup memory to 8x8, 4x4 and 2x2 texels
    // of levels 1..3. Out-of-range texels are edge-clamped so the box filters match clamp-to-edge sampling.
    kernel void pyr4(texture2d<half, access::sample> src [[texture(0)]],
                     texture2d<half, access::write>  l0  [[texture(1)]],
                     texture2d<half, access::write>  l1  [[texture(2)]],
                     texture2d<half, access::write>  l2  [[texture(3)]],
                     texture2d<half, access::write>  l3  [[texture(4)]],
                     uint2 tid [[thread_position_in_threadgroup]],
                     uint2 tg  [[threadgroup_position_in_grid]]) {
        threadgroup half t0[16][16];
        threadgroup half t1[8][8];
        threadgroup half t2[4][4];
        const uint2 s0 = uint2(l0.get_width(), l0.get_height());
        const uint2 g0 = tg * 16u + tid;
        const uint2 c0 = min(g0, s0 - 1u);
        const half v0 = src.sample(lin, float2(c0) * 2.0 + 1.0).r;
        t0[tid.y][tid.x] = v0;
        if (g0.x < s0.x && g0.y < s0.y) { l0.write(half4(v0, 0.0h, 0.0h, 1.0h), g0); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid.x < 8u && tid.y < 8u) {
            const uint2 b = tid * 2u;
            const half v1 = (t0[b.y][b.x] + t0[b.y][b.x + 1u] + t0[b.y + 1u][b.x] + t0[b.y + 1u][b.x + 1u]) * 0.25h;
            t1[tid.y][tid.x] = v1;
            const uint2 g1 = tg * 8u + tid;
            if (g1.x < l1.get_width() && g1.y < l1.get_height()) { l1.write(half4(v1, 0.0h, 0.0h, 1.0h), g1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid.x < 4u && tid.y < 4u) {
            const uint2 b = tid * 2u;
            const half v2 = (t1[b.y][b.x] + t1[b.y][b.x + 1u] + t1[b.y + 1u][b.x] + t1[b.y + 1u][b.x + 1u]) * 0.25h;
            t2[tid.y][tid.x] = v2;
            const uint2 g2 = tg * 4u + tid;
            if (g2.x < l2.get_width() && g2.y < l2.get_height()) { l2.write(half4(v2, 0.0h, 0.0h, 1.0h), g2); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid.x < 2u && tid.y < 2u) {
            const uint2 b = tid * 2u;
            const half v3 = (t2[b.y][b.x] + t2[b.y][b.x + 1u] + t2[b.y + 1u][b.x] + t2[b.y + 1u][b.x + 1u]) * 0.25h;
            const uint2 g3 = tg * 2u + tid;
            if (g3.x < l3.get_width() && g3.y < l3.get_height()) { l3.write(half4(v3, 0.0h, 0.0h, 1.0h), g3); }
        }
    }

    // ---------------------------------------------------------------------------------------------------------
    // Asymmetric block matching (one side's patch is fixed and held in registers, only the moving side is sampled
    // per candidate). Backward flow F_b: fixed = cur, moving = prev, prev(x - v) ~ cur(x)  (sgn = -1).
    // Forward flow  F_f: fixed = prev, moving = cur, cur(x + v) ~ prev(x)  (sgn = +1).
    // Both store v = prev->cur displacement, in this level's pixels.
    // ---------------------------------------------------------------------------------------------------------

    // SAD of the fixed patch against the moving texture around p; early exit (1e9) once it reaches `limit`.
    template <int K>
    inline float patchCost(texture2d<half, access::sample> movT, thread const half* fp, float2 p, float limit) {
        float cost = 0.0;
        int k = 0;
        for (int dy = -K; dy <= K; dy++) {
            for (int dx = -K; dx <= K; dx++) {
                half b = movT.sample(lin, p + float2(float(dx), float(dy))).r;
                cost += float(abs(fp[k] - b));
                k++;
            }
            if (cost >= limit) { return 1e9; }
        }
        return cost;
    }

    inline float offPenalty(float2 p, float2 dim) {
        bool outside = any(p < float2(0.0)) || any(p > dim);
        return outside ? 0.5 : 0.0;
    }

    // Keep the best cost and the best cost among vectors clearly different from the winner (ambiguity test).
    inline void consider(thread float& best, thread float& best2, thread float2& bestV, float fc, float2 v, float farD) {
        if (fc < best) {
            if (length(v - bestV) > farD) { best2 = best; }
            best = fc;
            bestV = v;
        } else if (fc < best2 && length(v - bestV) > farD) {
            best2 = fc;
        }
    }

    // Two-stage search.
    //  Stage 1 (candidate selection, FSR3 "scale optical flow" idea + temporal reuse): bilinear coarse vector,
    //  the 4 nearest coarse vectors (edge-aware: a vector from one side of a motion edge is never blended with the
    //  other side), zero motion, last frame's flow (temporal prior) and the camera-motion vector.
    //  Stage 2: integer search of radius R around the winner; at level 0 the 4 cross neighbours are kept exact so an
    //  equiangular (V-shape) fit gives the sub-pixel offset for free (better suited to SAD than a parabola).
    template <int K>
    inline float2 searchCore4(texture2d<half, access::sample> fixT, texture2d<half, access::sample> movT,
                              texture2d<float, access::sample> initF, texture2d<float, access::sample> priorT,
                              float2 vg, float2 x, float2 outSize, constant Search4Params& P) {
        const int PN = (2 * K + 1) * (2 * K + 1);
        half fp[PN];
        {
            int k = 0;
            for (int dy = -K; dy <= K; dy++) {
                for (int dx = -K; dx <= K; dx++) {
                    fp[k] = fixT.sample(lin, x + float2(float(dx), float(dy))).r;
                    k++;
                }
            }
        }
        const float2 dim = float2(float(movT.get_width()), float(movT.get_height()));
        const float sg = P.sgn;
        const bool hasInit = (P.hasInit != 0);
        const bool hasPrior = (P.hasPrior != 0);
        const bool hasGlobal = (P.hasGlobal != 0);

        float2 v0 = float2(0.0);
        float2 nb[4] = { float2(0.0), float2(0.0), float2(0.0), float2(0.0) };
        if (hasInit) {
            const float2 isz = float2(float(initF.get_width()), float(initF.get_height()));
            const float2 s = isz / outSize;
            const float2 cx = x * s;
            v0 = initF.sample(lin, cx).xy / s;
            const int2 base = int2(floor(cx - 0.5));
            const int2 mx = int2(isz) - 1;
            for (int i = 0; i < 4; i++) {
                int2 q = clamp(base + int2(i & 1, i >> 1), int2(0), mx);
                nb[i] = initF.read(uint2(q)).xy / s;
            }
        }
        float2 vp = float2(0.0);
        if (hasPrior) {
            const float2 psz = float2(float(priorT.get_width()), float(priorT.get_height()));
            const float2 ps = psz / outSize;
            vp = priorT.sample(lin, x * ps).xy / ps;
        }
        const float lam = P.lambda;
        const float pull = hasPrior ? P.priorPull : 0.0;
        const float farD = 1.5;

        float best = 1e9;
        float best2 = 1e9;
        float2 bestV = v0;
        // Stage 1
        for (int c = 0; c < 8; c++) {
            float2 v = float2(0.0);
            if (c == 0) { if (!hasInit) { continue; } v = v0; }
            else if (c <= 4) { if (!hasInit) { continue; } v = nb[c - 1]; }
            else if (c == 5) { v = float2(0.0); }
            else if (c == 6) { if (!hasPrior) { continue; } v = vp; }
            else { if (!hasGlobal) { continue; } v = vg; }
            if (best < 1e8 && length(v - bestV) < 0.25) { continue; }     // duplicate of the current winner
            const float2 p = x + sg * v;
            float fc = patchCost<K>(movT, fp, p, best2);
            if (fc >= 1e8) { continue; }
            fc += offPenalty(p, dim) + lam * 0.5 * length(v) + pull * length(v - vp);
            consider(best, best2, bestV, fc, v, farD);
        }
        // Stage 2
        const float2 cv = bestV;
        const int R = P.radius;
        const int N = 2 * R + 1;
        const bool fit = (P.subpix != 0);
        float cl = 1e9, cr = 1e9, cu = 1e9, cd = 1e9;
        bool moved = false;
        for (int c = 0; c < N * N; c++) {
            const int ix = c % N - R;
            const int iy = c / N - R;
            if (ix == 0 && iy == 0) { continue; }
            const float2 v = cv + float2(float(ix), float(iy));
            const bool cross = fit && (abs(ix) + abs(iy) == 1);
            const float2 p = x + sg * v;
            float fc = patchCost<K>(movT, fp, p, cross ? 1e9 : best2);
            if (fc >= 1e8) { continue; }
            fc += offPenalty(p, dim) + lam * 0.5 * length(v) + lam * P.devW * length(v - cv) + pull * length(v - vp);
            if (cross) {
                if (iy == 0) { if (ix < 0) { cl = fc; } else { cr = fc; } }
                else { if (iy < 0) { cu = fc; } else { cd = fc; } }
            }
            const float before = best;
            consider(best, best2, bestV, fc, v, farD);
            if (best < before) { moved = true; }
        }
        if (fit && !moved) {
            if (cl < 1e8 && cr < 1e8) {
                const float a = max(cl, cr) - best;
                if (a > 1e-5) { bestV.x += clamp((cl - cr) / (2.0 * a), -0.5, 0.5); }
            }
            if (cu < 1e8 && cd < 1e8) {
                const float a = max(cu, cd) - best;
                if (a > 1e-5) { bestV.y += clamp((cu - cd) / (2.0 * a), -0.5, 0.5); }
            }
        }
        // Ambiguous match (a clearly different vector fits almost as well: repeating windows, fences): don't gamble
        // on a lookalike - fall back toward the coarse vector, blended with last frame's motion when we have it.
        if (hasInit && best2 < 1e8) {
            const float ratio = best / max(best2, 1e-4);
            const float amb = smoothstep(0.80, 0.97, ratio);
            const float2 target = hasPrior ? mix(v0, vp, 0.6) : v0;
            bestV = mix(bestV, target, amb);
        }
        return bestV;
    }

    kernel void search4(texture2d<half, access::sample>  fixT   [[texture(0)]],
                        texture2d<half, access::sample>  movT   [[texture(1)]],
                        texture2d<float, access::sample> initF  [[texture(2)]],
                        texture2d<float, access::write>  outF   [[texture(3)]],
                        texture2d<float, access::sample> priorT [[texture(4)]],
                        texture2d<float, access::read>   globT  [[texture(5)]],
                        constant Search4Params& P [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outF.get_width() || gid.y >= outF.get_height()) return;
        const float2 outSize = float2(float(outF.get_width()), float(outF.get_height()));
        const float2 x = float2(gid) + 0.5;
        const float2 vg = (P.hasGlobal != 0) ? globT.read(uint2(0, 0)).xy * P.globalScale : float2(0.0);
        float2 v;
        if (P.patch >= 2) { v = searchCore4<2>(fixT, movT, initF, priorT, vg, x, outSize, P); }
        else              { v = searchCore4<1>(fixT, movT, initF, priorT, vg, x, outSize, P); }
        outF.write(float4(v.x, v.y, 0.0, 0.0), gid);
    }

    // 3x3 vector median (L1), as in FSR3's flow filter: removes outliers but, unlike a per-component median,
    // only ever outputs a vector that exists in the neighbourhood (no made-up blends across motion edges).
    kernel void vmedian4(texture2d<float, access::read>  inF  [[texture(0)]],
                         texture2d<float, access::write> outF [[texture(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
        const int w = int(inF.get_width());
        const int h = int(inF.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        float2 v[9];
        float d[9];
        int k = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int2 p = clamp(int2(gid) + int2(dx, dy), int2(0), int2(w - 1, h - 1));
                v[k] = inF.read(uint2(p)).xy;
                d[k] = 0.0;
                k++;
            }
        }
        for (int i = 0; i < 9; i++) {
            for (int j = i + 1; j < 9; j++) {
                float2 q = abs(v[i] - v[j]);
                float e = q.x + q.y;
                d[i] += e;
                d[j] += e;
            }
        }
        int bi = 4;
        float bd = d[4];
        for (int i = 0; i < 9; i++) {
            if (d[i] < bd - 1e-4) { bd = d[i]; bi = i; }
        }
        outF.write(float4(v[bi].x, v[bi].y, 0.0, 0.0), gid);
    }

    // Camera motion = L1 vector median of an 8x8 grid of coarsest-level vectors (64 threads, one per candidate).
    kernel void globalMotion4(texture2d<float, access::read>  topF [[texture(0)]],
                              texture2d<float, access::write> outG [[texture(1)]],
                              constant float& toHalf [[buffer(0)]],
                              uint tid [[thread_index_in_threadgroup]]) {
        threadgroup float2 vs[64];
        threadgroup float ds[64];
        const uint W = topF.get_width();
        const uint H = topF.get_height();
        const uint i = tid % 8u;
        const uint j = tid / 8u;
        const uint2 p = uint2(min(W - 1u, (i * W) / 8u + W / 16u), min(H - 1u, (j * H) / 8u + H / 16u));
        vs[tid] = topF.read(p).xy;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float2 me = vs[tid];
        float d = 0.0;
        for (uint b = 0u; b < 64u; b++) {
            float2 q = abs(me - vs[b]);
            d += q.x + q.y;
        }
        ds[tid] = d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best = ds[0];
            uint bi = 0u;
            for (uint b = 1u; b < 64u; b++) {
                if (ds[b] < best) { best = ds[b]; bi = b; }
            }
            const float2 g = vs[bi] * toHalf;
            outG.write(float4(g.x, g.y, 0.0, 1.0), uint2(0, 0));
        }
    }

    // Scene-change detection (FSR3 idea): per region of a 3x3 grid, 64-bin luma histograms of prev and cur
    // (1/4-res level), [1 2 1]-smoothed and normalised, symmetric KL divergence for bin shifts -1/0/+1 (so a small
    // global brightness change isn't a cut). One threadgroup of 256 threads per region; writes 1 - exp(-|KL|)
    // for the three shifts to texel (region, 0).
    kernel void sceneHist4(texture2d<float, access::read>  prevT [[texture(0)]],
                           texture2d<float, access::read>  curT  [[texture(1)]],
                           texture2d<float, access::write> outH  [[texture(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 tg [[threadgroup_position_in_grid]]) {
        threadgroup atomic_uint hp[64];
        threadgroup atomic_uint hc[64];
        threadgroup float sp[64];
        threadgroup float sc[64];
        threadgroup float tq0[64];
        threadgroup float tq1[64];
        threadgroup float tq2[64];
        threadgroup float tot[2];
        if (tid < 64u) {
            atomic_store_explicit(&hp[tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hc[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint W = prevT.get_width();
        const uint H = prevT.get_height();
        const uint x0 = (tg.x * W) / 3u;
        const uint x1 = ((tg.x + 1u) * W) / 3u;
        const uint y0 = (tg.y * H) / 3u;
        const uint y1 = ((tg.y + 1u) * H) / 3u;
        const uint rw = (x1 > x0) ? (x1 - x0) : 1u;
        const uint rh = (y1 > y0) ? (y1 - y0) : 1u;
        const uint n = rw * rh;
        for (uint i = tid; i < n; i += 256u) {
            const uint2 p = uint2(min(x0 + i % rw, W - 1u), min(y0 + i / rw, H - 1u));
            const uint bp = min(uint(saturate(prevT.read(p).r) * 64.0), 63u);
            const uint bc = min(uint(saturate(curT.read(p).r) * 64.0), 63u);
            atomic_fetch_add_explicit(&hp[bp], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&hc[bc], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            sp[tid] = float(atomic_load_explicit(&hp[tid], memory_order_relaxed));
            sc[tid] = float(atomic_load_explicit(&hc[tid], memory_order_relaxed));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fpv = 0.0;
        float fcv = 0.0;
        if (tid < 64u) {
            const uint a = (tid == 0u) ? 0u : tid - 1u;
            const uint b = min(tid + 1u, 63u);
            fpv = (sp[a] + 2.0 * sp[tid] + sp[b]) * 0.25 + 1.0;
            fcv = (sc[a] + 2.0 * sc[tid] + sc[b]) * 0.25 + 1.0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) { sp[tid] = fpv; sc[tid] = fcv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float a = 0.0;
            float b = 0.0;
            for (uint i = 0u; i < 64u; i++) { a += sp[i]; b += sc[i]; }
            tot[0] = a;
            tot[1] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const float pv = sp[tid] / tot[0];
            const float c0 = sc[(tid == 0u) ? 0u : tid - 1u] / tot[1];
            const float c1 = sc[tid] / tot[1];
            const float c2 = sc[min(tid + 1u, 63u)] / tot[1];
            tq0[tid] = c0 * log(c0 / pv) + pv * log(pv / c0);
            tq1[tid] = c1 * log(c1 / pv) + pv * log(pv / c1);
            tq2[tid] = c2 * log(c2 / pv) + pv * log(pv / c2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float k0 = 0.0;
            float k1 = 0.0;
            float k2 = 0.0;
            for (uint i = 0u; i < 64u; i++) { k0 += tq0[i]; k1 += tq1[i]; k2 += tq2[i]; }
            const float4 r = float4(1.0 - exp(-fabs(k0)), 1.0 - exp(-fabs(k1)), 1.0 - exp(-fabs(k2)), 0.0);
            outH.write(r, uint2(tg.y * 3u + tg.x, 0u));
        }
    }

    // Scene cut / flash decision (1 thread): histogram divergence (min over shifts of the region average, FSR3
    // threshold 0.45) OR the v3 test (motion-compensated error still high). Written to a texture for the renderer
    // and to a shared buffer the CPU reads after the frame.
    kernel void sceneCut4(texture2d<float, access::sample> prevT [[texture(0)]],
                          texture2d<float, access::sample> curT  [[texture(1)]],
                          texture2d<float, access::sample> flowB [[texture(2)]],
                          texture2d<float, access::read>   histT [[texture(3)]],
                          texture2d<float, access::write>  outC  [[texture(4)]],
                          constant Cut4Params& P [[buffer(0)]],
                          device float4* cpuOut [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
        if (gid.x != 0u || gid.y != 0u) return;
        const float W = float(prevT.get_width());
        const float H = float(prevT.get_height());
        float err = 0.0;
        float raw = 0.0;
        for (int j = 0; j < 9; j++) {
            for (int i = 0; i < 16; i++) {
                const float2 x = float2((float(i) + 0.5) * W / 16.0, (float(j) + 0.5) * H / 9.0);
                const float2 v = flowB.sample(lin, x).xy;
                const float c = curT.sample(lin, x).r;
                err += fabs(prevT.sample(lin, x - v).r - c);
                raw += fabs(prevT.sample(lin, x).r - c);
            }
        }
        err /= 144.0;
        raw /= 144.0;
        float hv = 0.0;
        if (P.hasHist != 0) {
            float3 s = float3(0.0);
            for (uint r = 0u; r < 9u; r++) { s += histT.read(uint2(r, 0u)).xyz; }
            s /= 9.0;
            hv = min(s.x, min(s.y, s.z));
        }
        const bool cut = (P.hasHist != 0 && hv > P.threshold && raw > 0.02) || (err > 0.09 && raw > 0.06);
        const float4 o = float4(cut ? 1.0 : 0.0, hv, err, raw);
        outC.write(o, uint2(0, 0));
        cpuOut[0] = o;
    }

    // Per output phase, at half res: decide which motion lands on each pixel at time t and which frame(s) see it.
    // Interpolation: fixed points of the backward flow (content of cur) and forward flow (content of prev), plus
    // camera motion and the unshifted vectors as candidates. Each candidate is checked against both flows
    // (forward/backward consistency); the best one wins - visible in both frames beats visible in one. A side that
    // fails its check is dropped (disocclusion: sample only the frame that sees it) instead of ghost-blending.
    // Extrapolation: fixed point of the backward flow, checked for consistency, shortened where it is not trusted.
    // Output rgba16F: interpolation (v.x, v.y, curWeight, confidence); extrapolation (d.x, d.y, 1, confidence).
    kernel void resolve4(texture2d<float, access::sample> prevL  [[texture(0)]],
                         texture2d<float, access::sample> curL   [[texture(1)]],
                         texture2d<float, access::sample> fb     [[texture(2)]],
                         texture2d<float, access::sample> ff     [[texture(3)]],
                         texture2d<float, access::write>  outR   [[texture(4)]],
                         texture2d<float, access::read>   globT  [[texture(5)]],
                         texture2d<float, access::sample> priorT [[texture(6)]],
                         constant Resolve4Params& P [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outR.get_width() || gid.y >= outR.get_height()) return;
        const float2 x = float2(gid) + 0.5;
        const float2 dim = float2(float(outR.get_width()), float(outR.get_height()));
        const float2 vg = globT.read(uint2(0, 0)).xy;
        const float st = max(P.strict, 0.5);
        const float tol = P.occTol;
        const float lim = P.speedLimit / st;

        if (P.extrap != 0) {
            const float k = P.t - 1.0;
            float2 v = fb.sample(lin, x).xy;
            for (int it = 0; it < 3; it++) { v = fb.sample(lin, x - k * v).xy; }
            float2 cand[3];
            cand[0] = v;
            cand[1] = fb.sample(lin, x).xy;
            cand[2] = vg;
            float bestR = 1e9;
            float2 c = v;
            for (int i = 0; i < 3; i++) {
                const float2 ci = cand[i];
                const float r = length(fb.sample(lin, x - k * ci).xy - ci) * ((i == 0) ? 0.85 : 1.0);
                if (r < bestR) { bestR = r; c = ci; }
            }
            const float lc = length(c);
            const float thr = tol + 0.06 * lc;
            float val = 1.0 - smoothstep(thr, thr + 1.2 + 0.05 * lc, bestR);
            const float2 q = x - k * c;                          // where the content is in cur
            if (P.hasF != 0) {
                const float thrF = tol + 0.08 * lc;
                const float rf = length(ff.sample(lin, q - c).xy - c);
                val *= 1.0 - smoothstep(thrF, thrF + 1.2, rf);
            }
            float err = 0.0, stat = 0.0, tex = 0.0;
            const float cq = curL.sample(lin, q).r;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    const float2 o = float2(float(dx), float(dy));
                    const float b = curL.sample(lin, q + o).r;
                    err += fabs(prevL.sample(lin, q + o - c).r - b);
                    stat += fabs(prevL.sample(lin, q + o).r - b);
                    tex += fabs(b - cq);
                }
            }
            err /= 9.0; stat /= 9.0; tex /= 9.0;
            const float trust = 1.0 - smoothstep(0.025 / st, 0.07 / st, err - 0.25 * tex);
            const float moving = smoothstep(0.004, 0.015, stat) * smoothstep(0.15, 0.6, lc);
            const float slow = 1.0 - smoothstep(lim * 0.55, lim, lc);
            const float m = saturate(trust * moving * slow * val);
            float2 d = k * c;
            const float len = length(d);
            if (len > P.maxShift) { d *= P.maxShift / len; }
            if (P.hasPrior != 0) {
                // Motion disagrees with last frame's (camera turning / accelerating): predict less far ahead.
                const float2 pr = priorT.sample(lin, q).xy;
                d *= 1.0 - 0.7 * smoothstep(1.0, 4.0, length(c - pr));
            }
            d *= smoothstep(0.0, 1.0, m);
            outR.write(float4(d.x, d.y, 1.0, m), gid);
            return;
        }

        const float t = P.t;
        float2 vb = fb.sample(lin, x).xy;
        float2 vf = ff.sample(lin, x).xy;
        for (int it = 0; it < 3; it++) {
            vb = fb.sample(lin, x + (1.0 - t) * vb).xy;          // motion of the cur content that lands on x
            vf = ff.sample(lin, x - t * vf).xy;                  // motion of the prev content that lands on x
        }
        float2 cand[5];
        cand[0] = vb;
        cand[1] = vf;
        cand[2] = vg;
        cand[3] = fb.sample(lin, x).xy;
        cand[4] = ff.sample(lin, x).xy;
        float bestS = 1e9;
        float2 c = vb;
        float rbB = 1e9;
        float rfB = 1e9;
        for (int i = 0; i < 5; i++) {
            const float2 ci = cand[i];
            const float rb = length(fb.sample(lin, x + (1.0 - t) * ci).xy - ci);
            const float rf = length(ff.sample(lin, x - t * ci).xy - ci);
            const float s = min(rb, rf) + 0.3 * max(rb, rf) + ((i >= 2) ? 0.15 : 0.0);
            if (s < bestS) { bestS = s; c = ci; rbB = rb; rfB = rf; }
        }
        const float lc = length(c);
        const float thr = tol + 0.06 * lc;
        const float wid = 1.2 + 0.05 * lc;
        const float2 pa = x - t * c;
        const float2 pb = x + (1.0 - t) * c;
        const float valF = (1.0 - smoothstep(thr, thr + wid, rfB)) * inside(pa, dim);
        const float valB = (1.0 - smoothstep(thr, thr + wid, rbB)) * inside(pb, dim);
        const float wa = (1.0 - t) * valF;
        const float wb = t * valB;
        const float ws = wa + wb;
        const float sb = (ws > 1e-4) ? (wb / ws) : t;
        const float both = valF * valB;

        float err = 0.0, stat = 0.0, tex = 0.0;
        const float cc = curL.sample(lin, x).r;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                const float2 o = float2(float(dx), float(dy));
                const float a = prevL.sample(lin, pa + o).r;
                const float b = curL.sample(lin, pb + o).r;
                err += fabs(a - b);
                const float cs = curL.sample(lin, x + o).r;
                stat += fabs(prevL.sample(lin, x + o).r - cs);
                tex += fabs(cs - cc);
            }
        }
        err /= 9.0; stat /= 9.0; tex /= 9.0;
        const float trust = 1.0 - smoothstep(0.025 / st, 0.07 / st, err - 0.25 * tex);
        const float moving = smoothstep(0.004, 0.015, stat) * smoothstep(0.15, 0.6, lc);
        const float slow = 1.0 - smoothstep(lim * 0.55, lim, lc);
        const float vis = max(valF, valB);
        // Photometric trust and the "static -> show the real frame" rule only apply where both frames see the
        // content; a one-sided (disoccluded) area is warped from its single source.
        const float m = saturate(vis * slow * mix(1.0, trust, both) * (1.0 - (1.0 - moving) * both));
        outR.write(float4(c.x, c.y, sb, m), gid);
    }

    // One plane (luma at full res or chroma at half res) of a generated frame from the resolved half-res field.
    kernel void render4(texture2d<float, access::sample> prevP [[texture(0)]],
                        texture2d<float, access::sample> curP  [[texture(1)]],
                        texture2d<float, access::sample> resT  [[texture(2)]],
                        texture2d<float, access::write>  outP  [[texture(3)]],
                        texture2d<float, access::sample> hud   [[texture(4)]],
                        texture2d<float, access::read>   cutT  [[texture(5)]],
                        constant Render4Params& P [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outP.get_width() || gid.y >= outP.get_height()) return;
        const float2 sz = float2(float(outP.get_width()), float(outP.get_height()));
        const float2 x = float2(gid) + 0.5;
        const float2 uv = x / sz;
        const float2 s = float2(float(resT.get_width()), float(resT.get_height())) / sz;
        const float4 r = resT.sample(lin, x * s);
        const float2 v = r.xy / s;
        float m = saturate(r.w);
        m *= 1.0 - saturate(hud.sample(nlin, uv).r);
        m *= 1.0 - saturate(cutT.read(uint2(0, 0)).r);
        float4 outc;
        if (P.extrap != 0) {
            const float2 p = x - v;
            m *= inside(p, sz);
            outc = mix(curP.sample(lin, x), curP.sample(lin, p), m);
        } else {
            const float t = P.t;
            const float sb = saturate(r.z);
            const float2 pa = x - t * v;
            const float2 pb = x + (1.0 - t) * v;
            const float wa = (1.0 - sb) * inside(pa, sz);
            const float wb = sb * inside(pb, sz);
            const float ws = wa + wb;
            const float4 a = prevP.sample(lin, pa);
            const float4 b = curP.sample(lin, pb);
            const float4 warped = (ws > 1e-3) ? ((a * wa + b * wb) / ws) : ((sb < 0.5) ? a : b);
            const float4 fbk = (sb < 0.5) ? prevP.sample(lin, x) : curP.sample(lin, x);
            m *= step(1e-3, ws);
            outc = mix(fbk, warped, m);
        }
        outP.write(outc, gid);
    }

    // Final picture pass: optional deband, then levels/contrast (luma) or saturation (chroma), plus faint grain.
    kernel void post(texture2d<float, access::sample> src [[texture(0)]],
                     texture2d<float, access::write>  dst [[texture(1)]],
                     constant PostParams& P [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 x = float2(gid) + 0.5;
        float4 c = src.sample(lin, x);
        float4 r = c;
        if (P.deband != 0) {
            for (int it = 1; it <= 2; it++) {
                float rad = P.radius * float(it) * (0.5 + 0.5 * rnd(gid, P.frame * 3u + uint(it)));
                float ang = rnd(gid, P.frame * 5u + uint(it) * 17u) * 6.2831853;
                float2 o = float2(cos(ang), sin(ang)) * rad;
                float2 o2 = float2(-o.y, o.x);
                float4 a = src.sample(lin, x + o), b = src.sample(lin, x - o);
                float4 e = src.sample(lin, x + o2), d = src.sample(lin, x - o2);
                float4 avg = (a + b + e + d) * 0.25;
                float4 diff = max(max(fabs(a - c), fabs(b - c)), max(fabs(e - c), fabs(d - c)));
                r = mix(r, avg, step(diff, float4(P.threshold / float(it))));
            }
            r += (rnd(gid, P.frame * 11u + 101u) - 0.5) * P.grain;
        }
        float span = max(P.white - P.black, 0.1);
        if (P.chroma == 0) {
            float y = (r.r - P.black) / span;
            y = (y - 0.5) * P.contrast + 0.5;
            r.r = P.lo + y * (P.hi - P.lo);
        } else {
            float g = min((P.hi - P.lo) / span, 1.6) * P.sat;
            r.rg = (r.rg - 0.5) * g + 0.5;
        }
        dst.write(clamp(r, 0.0, 1.0), gid);
    }
    """

    // MARK: Shaders (v3 "optimized" — previous engine, used if v4 fails to compile)

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    constexpr sampler lin(coord::pixel, address::clamp_to_edge, filter::linear);
    constexpr sampler nlin(coord::normalized, address::clamp_to_edge, filter::linear);

    struct SearchParams { float t; int radius; float lambda; int hasInit; int patch; float step; int zeroCand;
                          float priorW; int hasPrior; float gScale; int hasGlobal; int pad; };
    struct ConfParams { float t; float strict; };
    struct RenderParams { float t; int extrap; float maxShift; int usePrior; };
    struct ConsistParams { float t; int extrap; };
    struct PostParams { float threshold; float radius; float grain; uint frame;
                        float black; float white; float sat; float contrast;
                        float lo; float hi; int chroma; int deband; };

    #define TILE 16
    #define APRON 8
    #define TILEW 32

    inline float rnd(uint2 p, uint seed) {
        uint h = p.x * 1973u + p.y * 9277u + seed * 26699u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h ^= h >> 16;
        return float(h & 0xFFFFFFu) / 16777216.0;
    }

    // 1 well inside the picture, falling to 0 at the border (avoids smearing/stretching edge pixels).
    inline float inside(float2 p, float2 sz) {
        float e = min(min(p.x, p.y), min(sz.x - p.x, sz.y - p.y));
        return smoothstep(0.0, 2.0, e);
    }

    // 2x2 box downsample (one bilinear tap at the block centre), half precision.
    kernel void down2(texture2d<half, access::sample> src [[texture(0)]],
                      texture2d<half, access::write>  dst [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 p = float2(gid) * 2.0 + 1.0;
        dst.write(half4(src.sample(lin, p).r, 0.0h, 0.0h, 1.0h), gid);
    }

    // Symmetric block matching around v0 (patch size K is a compile-time constant so loops unroll).
    // For t == 1 (cur side fixed) or t == 0 (prev side fixed) the fixed patch is fetched once into registers.
    // Cost of one candidate vector (half-precision SAD over the patch, early exit once it reaches `limit`),
    // plus the off-screen penalty.
    template <int K>
    inline float candCost(texture2d<half, access::sample> prevT, texture2d<half, access::sample> curT,
                          thread const half* fixedP, bool fixA, bool fixB,
                          float2 x, float2 v, float t, float limit, float2 dim) {
        float2 pa = x - t * v;
        float2 pb = x + (1.0 - t) * v;
        half cost = 0.0h;
        int k = 0;
        for (int dy = -K; dy <= K; dy++) {
            for (int dx = -K; dx <= K; dx++) {
                float2 o = float2(dx, dy);
                half a = fixA ? fixedP[k] : prevT.sample(lin, pa + o).r;
                half b = fixB ? fixedP[k] : curT.sample(lin, pb + o).r;
                cost += abs(a - b);
                k++;
            }
            if (float(cost) >= limit) { return 1e9; }     // can neither win nor be the runner-up
        }
        bool outside = any(pa < 0.0) || any(pa > dim) || any(pb < 0.0) || any(pb > dim);
        return float(cost) + (outside ? 0.5 : 0.0);
    }

    // Symmetric block matching around v0 (patch size K is a compile-time constant so loops unroll).
    // For t == 1 (cur side fixed) or t == 0 (prev side fixed) the fixed patch is fetched once into registers.
    // v3: also tries the temporal prior vp (weight pw = its validity) and the camera-motion vector vg, adds a mild
    // pull toward the prior, and when the match is ambiguous (repeating texture) falls back toward the prior.
    template <int K>
    inline float2 searchCore(texture2d<half, access::sample> prevT, texture2d<half, access::sample> curT,
                             float2 x, float2 v0, float2 vp, float pw, float2 vg, bool hg,
                             constant SearchParams& P, float2 dim) {
        const int PN = (2 * K + 1) * (2 * K + 1);
        const float t = P.t;
        const bool fixB = (t >= 1.0);
        const bool fixA = (t <= 0.0);
        half fixedP[PN];
        for (int i = 0; i < PN; i++) { fixedP[i] = 0.0h; }
        if (fixA || fixB) {
            int k = 0;
            for (int dy = -K; dy <= K; dy++) {
                for (int dx = -K; dx <= K; dx++) {
                    float2 p = x + float2(dx, dy);
                    fixedP[k] = fixB ? curT.sample(lin, p).r : prevT.sample(lin, p).r;
                    k++;
                }
            }
        }
        const bool usePrior = (P.hasPrior != 0) && (pw > 0.05);
        float best = 1e9;
        float best2 = 1e9;              // best cost among candidates clearly different from the winner
        float2 bestV = v0;
        const int R = P.radius;
        const int N = 2 * R + 1;
        const float farD = max(1.5 * P.step, 1.0);
        const int startC = (P.zeroCand != 0) ? -1 : 0;
        const int nExtra = 2;           // c = N*N → prior, c = N*N+1 → camera motion
        for (int c = startC; c < N * N + nExtra; c++) {
            float2 v = v0;
            float devW = 1.2;           // pull toward the coarse-level vector
            if (c < 0) { v = float2(0.0); }
            else if (c < N * N) { v = v0 + float2(float(c % N - R), float(c / N - R)) * P.step; }
            else if (c == N * N) { if (!usePrior) { continue; } v = vp; devW = 0.5; }
            else { if (!hg) { continue; } v = vg; devW = 0.5; }
            float fc = candCost<K>(prevT, curT, fixedP, fixA, fixB, x, v, t, best2, dim);
            if (fc >= best2) { continue; }
            // Stronger pull toward the coarse-level vector keeps repeating textures (windows, fences) on track.
            fc += P.lambda * length(v) + (c < 0 ? 0.0 : P.lambda * devW * length(v - v0));
            if (usePrior) { fc += pw * P.priorW * length(v - vp); }
            if (fc < best) {
                if (length(v - bestV) > farD) { best2 = best; }
                best = fc; bestV = v;
            } else if (fc < best2 && length(v - bestV) > farD) {
                best2 = fc;
            }
        }
        // Ambiguous match (a clearly different motion fits almost as well = repeating pattern, e.g. building
        // windows): don't gamble on a lookalike — keep the coarse-level motion (blended with last frame's motion
        // when we have it), which the pattern can't fool.
        if (P.hasInit != 0 && best2 < 1e8) {
            float ratio = best / max(best2, 1e-4);
            float amb = smoothstep(0.80, 0.97, ratio);
            float2 target = usePrior ? mix(v0, vp, 0.6 * pw) : v0;
            bestV = mix(bestV, target, amb);
        }
        return bestV;
    }

    kernel void search(texture2d<half, access::sample>  prevT [[texture(0)]],
                       texture2d<half, access::sample>  curT  [[texture(1)]],
                       texture2d<float, access::sample> initF [[texture(2)]],
                       texture2d<float, access::write>  outF  [[texture(3)]],
                       texture2d<float, access::sample> priorT [[texture(4)]],
                       texture2d<float, access::read>   globT  [[texture(5)]],
                       constant SearchParams& P [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outF.get_width() || gid.y >= outF.get_height()) return;
        float2 dim = float2(prevT.get_width(), prevT.get_height());
        float2 x = float2(gid) + 0.5;
        float2 v0 = float2(0.0);
        if (P.hasInit != 0) {
            float2 s = float2(initF.get_width(), initF.get_height()) / float2(outF.get_width(), outF.get_height());
            v0 = initF.sample(lin, x * s).xy / s;
        }
        // v3: temporal prior (last frame's final half-res flow, same anchor) and camera motion, both scaled to
        // this level's pixels.
        float2 vp = float2(0.0);
        float pw = 0.0;
        if (P.hasPrior != 0) {
            float2 sp = float2(priorT.get_width(), priorT.get_height()) / float2(outF.get_width(), outF.get_height());
            float4 pr = priorT.sample(lin, x * sp);
            vp = pr.xy / sp;
            pw = saturate(pr.z);
        }
        bool hg = (P.hasGlobal != 0);
        float2 vg = hg ? globT.read(uint2(0, 0)).xy * P.gScale : float2(0.0);
        float2 bv;
        if (P.patch >= 2) { bv = searchCore<2>(prevT, curT, x, v0, vp, pw, vg, hg, P, dim); }
        else              { bv = searchCore<1>(prevT, curT, x, v0, vp, pw, vg, hg, P, dim); }
        outF.write(float4(bv, 0.0, 0.0), gid);
    }

    // v3: robust camera motion = vector median (L1) of an 8x8 grid of coarsest-level vectors, in 1/2-res px.
    kernel void globalMotion(texture2d<float, access::read>  topF [[texture(0)]],
                             texture2d<float, access::write> outG [[texture(1)]],
                             constant float& toHalf [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
        if (gid.x != 0 || gid.y != 0) return;
        uint W = topF.get_width(), H = topF.get_height();
        float2 v[64];
        for (uint j = 0; j < 8; j++) {
            for (uint i = 0; i < 8; i++) {
                uint2 p = uint2(min(W - 1, (i * W) / 8 + W / 16), min(H - 1, (j * H) / 8 + H / 16));
                v[j * 8 + i] = topF.read(p).xy;
            }
        }
        float best = 1e9;
        float2 bv = float2(0.0);
        for (int a = 0; a < 64; a++) {
            float d = 0.0;
            for (int b = 0; b < 64; b++) { float2 q = v[a] - v[b]; d += fabs(q.x) + fabs(q.y); }
            if (d < best) { best = d; bv = v[a]; }
        }
        outG.write(float4(bv * toHalf, 0.0, 1.0), uint2(0, 0));
    }

    // v3: scene cut / flash / menu detector. Mean motion-compensated error over a 16x9 grid; if the best
    // motion still can't explain the change, the renderer shows the real frame and the temporal prior resets.
    kernel void sceneCut(texture2d<float, access::sample> prevT [[texture(0)]],
                         texture2d<float, access::sample> curT  [[texture(1)]],
                         texture2d<float, access::sample> flow  [[texture(2)]],
                         texture2d<float, access::write>  outC  [[texture(3)]],
                         constant float& t [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
        if (gid.x != 0 || gid.y != 0) return;
        float W = float(prevT.get_width()), H = float(prevT.get_height());
        float err = 0.0, raw = 0.0;
        for (int j = 0; j < 9; j++) {
            for (int i = 0; i < 16; i++) {
                float2 x = float2((float(i) + 0.5) * W / 16.0, (float(j) + 0.5) * H / 9.0);
                float2 v = flow.sample(lin, x).xy;
                float a = prevT.sample(lin, x - t * v).r;
                float b = curT.sample(lin, x + (1.0 - t) * v).r;
                err += fabs(a - b);
                raw += fabs(prevT.sample(lin, x).r - curT.sample(lin, x).r);
            }
        }
        err /= 144.0; raw /= 144.0;
        float cut = (err > 0.09 && raw > 0.06) ? 1.0 : 0.0;
        outC.write(float4(cut, err, raw, 1.0), uint2(0, 0));
    }

    // v3: next frame's temporal prior = this frame's final flow (validity 1), or nothing after a scene cut.
    kernel void priorUpdate(texture2d<float, access::read>  flow [[texture(0)]],
                            texture2d<float, access::read>  cutT [[texture(1)]],
                            texture2d<float, access::write> outP [[texture(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outP.get_width() || gid.y >= outP.get_height()) return;
        float cut = cutT.read(uint2(0, 0)).r;
        float2 v = flow.read(gid).xy;
        outP.write(cut > 0.5 ? float4(0.0) : float4(v, 1.0, 0.0), gid);
    }

    // Coarsest level, tiled: integer candidate offsets (no initial vector, t == 0 or t == 1), so the moving side
    // is read from a 32x32 threadgroup tile (16x16 pixels + 8 px apron, edge-clamped like the sampler).
    template <int K>
    inline float2 searchTopCore(threadgroup const half* tile,
                                texture2d<half, access::read> prevT, texture2d<half, access::read> curT,
                                uint2 gid, uint2 tid, bool moveA, constant SearchParams& P, float2 dim, int W, int H) {
        const int PN = (2 * K + 1) * (2 * K + 1);
        half fixedP[PN];
        int k = 0;
        for (int dy = -K; dy <= K; dy++) {
            for (int dx = -K; dx <= K; dx++) {
                uint2 p = uint2(clamp(int2(gid) + int2(dx, dy), int2(0), int2(W - 1, H - 1)));
                fixedP[k] = moveA ? curT.read(p).r : prevT.read(p).r;
                k++;
            }
        }
        const int R = min(P.radius, APRON - K);
        const int N = 2 * R + 1;
        const float2 x = float2(gid) + 0.5;
        float best = 1e9;
        float2 bestV = float2(0.0);
        for (int c = -1; c < N * N; c++) {
            int2 v = (c < 0) ? int2(0) : int2(c % N - R, c / N - R);
            int2 base = int2(tid) + APRON + (moveA ? -v : v);
            half cost = 0.0h;
            int kk = 0;
            for (int dy = -K; dy <= K; dy++) {
                for (int dx = -K; dx <= K; dx++) {
                    int2 q = base + int2(dx, dy);
                    cost += abs(tile[q.y * TILEW + q.x] - fixedP[kk]);
                    kk++;
                }
            }
            float fc = float(cost);
            float2 fv = float2(v);
            float2 pa = x - P.t * fv;
            float2 pb = x + (1.0 - P.t) * fv;
            bool outside = any(pa < 0.0) || any(pa > dim) || any(pb < 0.0) || any(pb > dim);
            fc += outside ? 0.5 : 0.0;
            fc += P.lambda * length(fv) + (c < 0 ? 0.0 : P.lambda * 0.5 * length(fv));
            if (fc < best) { best = fc; bestV = fv; }
        }
        return bestV;
    }

    kernel void searchTop(texture2d<half, access::read>   prevT [[texture(0)]],
                          texture2d<half, access::read>   curT  [[texture(1)]],
                          texture2d<float, access::write> outF  [[texture(3)]],
                          constant SearchParams& P [[buffer(0)]],
                          uint2 gid  [[thread_position_in_grid]],
                          uint2 tid  [[thread_position_in_threadgroup]],
                          uint2 tgid [[threadgroup_position_in_grid]]) {
        threadgroup half tile[TILEW * TILEW];
        const int W = int(prevT.get_width());
        const int H = int(prevT.get_height());
        // t == 1: prev moves (x - v), cur is fixed.  t == 0: cur moves (x + v), prev is fixed.
        const bool moveA = (P.t >= 1.0);
        const int2 origin = int2(tgid) * TILE - APRON;
        const uint li = tid.y * TILE + tid.x;
        for (uint i = li; i < uint(TILEW * TILEW); i += uint(TILE * TILE)) {
            int2 q = origin + int2(int(i % uint(TILEW)), int(i / uint(TILEW)));
            uint2 p = uint2(clamp(q, int2(0), int2(W - 1, H - 1)));
            tile[i] = moveA ? prevT.read(p).r : curT.read(p).r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gid.x >= outF.get_width() || gid.y >= outF.get_height()) return;
        float2 dim = float2(float(W), float(H));
        float2 bv;
        if (P.patch >= 2) { bv = searchTopCore<2>(tile, prevT, curT, gid, tid, moveA, P, dim, W, H); }
        else              { bv = searchTopCore<1>(tile, prevT, curT, gid, tid, moveA, P, dim, W, H); }
        outF.write(float4(bv, 0.0, 0.0), gid);
    }

    // Component-wise median of 9 (Devillard's 19-step sorting network) — removes stray vectors cheaply.
    #define MED_SORT(a, b) { float lo_ = min(p[a], p[b]); float hi_ = max(p[a], p[b]); p[a] = lo_; p[b] = hi_; }
    inline float med9(thread float* p) {
        MED_SORT(1, 2); MED_SORT(4, 5); MED_SORT(7, 8); MED_SORT(0, 1); MED_SORT(3, 4); MED_SORT(6, 7);
        MED_SORT(1, 2); MED_SORT(4, 5); MED_SORT(7, 8); MED_SORT(0, 3); MED_SORT(5, 8); MED_SORT(4, 7);
        MED_SORT(3, 6); MED_SORT(1, 4); MED_SORT(2, 5); MED_SORT(4, 7); MED_SORT(4, 2); MED_SORT(6, 4);
        MED_SORT(4, 2);
        return p[4];
    }

    kernel void median3(texture2d<float, access::read>  inF  [[texture(0)]],
                        texture2d<float, access::write> outF [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
        int w = inF.get_width(), h = inF.get_height();
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        float px[9];
        float py[9];
        int k = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int2 p = clamp(int2(gid) + int2(dx, dy), int2(0), int2(w - 1, h - 1));
                float2 v = inF.read(uint2(p)).xy;
                px[k] = v.x; py[k] = v.y;
                k++;
            }
        }
        outF.write(float4(med9(px), med9(py), 0.0, 0.0), gid);
    }

    // Confidence: 1 where the motion vector explains the change well and the pixel actually moves, else 0.
    kernel void confidence(texture2d<float, access::sample> prevT [[texture(0)]],
                           texture2d<float, access::sample> curT  [[texture(1)]],
                           texture2d<float, access::sample> flow  [[texture(2)]],
                           texture2d<float, access::write>  outM  [[texture(3)]],
                           constant ConfParams& CP [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outM.get_width() || gid.y >= outM.get_height()) return;
        float t = CP.t;
        float2 x = float2(gid) + 0.5;
        float2 v = flow.sample(lin, x).xy;
        float err = 0.0, stat = 0.0, tex = 0.0;
        float c0 = curT.sample(lin, x).r;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                float2 o = float2(dx, dy);
                float a = prevT.sample(lin, x + o - t * v).r;
                float b = curT.sample(lin, x + o + (1.0 - t) * v).r;
                err += fabs(a - b);
                float c = curT.sample(lin, x + o).r;
                stat += fabs(prevT.sample(lin, x + o).r - c);
                tex += fabs(c - c0);
            }
        }
        err /= 9.0; stat /= 9.0; tex /= 9.0;
        float st = max(CP.strict, 0.5);
        float trust = 1.0 - smoothstep(0.025 / st, 0.07 / st, err - 0.25 * tex);
        float moving = smoothstep(0.004, 0.015, stat) * smoothstep(0.15, 0.6, length(v));
        // Very fast motion is where prediction breaks down: fade to the real frame instead of smearing.
        float speedLimit = 56.0 / st;                       // half-res px per frame
        float slow = 1.0 - smoothstep(speedLimit * 0.55, speedLimit, length(v));
        outM.write(float4(trust * moving * slow, 0, 0, 1), gid);
    }

    // Neighbourhood minimum of the confidence (computed once at half res; the renderer takes one tap).
    kernel void erodeConf(texture2d<float, access::sample> conf [[texture(0)]],
                          texture2d<float, access::write>  outM [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outM.get_width() || gid.y >= outM.get_height()) return;
        float2 x = float2(gid) + 0.5;
        float m = 1.0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                m = min(m, conf.sample(lin, x + float2(dx, dy) * 1.5).r);
            }
        }
        outM.write(float4(m, 0, 0, 1), gid);
    }

    // Max mode: is each output pixel visible in prev / in cur? (forward/backward flow agreement)
    kernel void consistency(texture2d<float, access::sample> flowM [[texture(0)]],
                            texture2d<float, access::sample> flowF [[texture(1)]],
                            texture2d<float, access::sample> flowB [[texture(2)]],
                            texture2d<float, access::write>  outO  [[texture(3)]],
                            constant ConsistParams& P [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outO.get_width() || gid.y >= outO.get_height()) return;
        float2 x = float2(gid) + 0.5;
        float2 v = flowM.sample(lin, x).xy;
        float lo = 0.6 + 0.08 * length(v);
        float hi = lo + 1.2;
        float prevVis, curVis;
        if (P.extrap != 0) {
            // Flow is anchored at the newest frame; motion is trustworthy if the forward flow agrees.
            float2 fa = flowF.sample(lin, x - v).xy;
            prevVis = 1.0 - smoothstep(lo, hi, length(fa - v));
            curVis = 1.0;
        } else {
            float2 fa = flowF.sample(lin, x - P.t * v).xy;
            float2 bb = flowB.sample(lin, x + (1.0 - P.t) * v).xy;
            prevVis = 1.0 - smoothstep(lo, hi, length(fa - v));
            curVis = 1.0 - smoothstep(lo, hi, length(bb - v));
            // Neither agrees: that's bad flow, not occlusion — leave it to the confidence mask.
            if (prevVis + curVis < 0.2) { prevVis = 1.0; curVis = 1.0; }
        }
        outO.write(float4(prevVis, curVis, 0, 1), gid);
    }

    kernel void renderPlane(texture2d<float, access::sample> prevP [[texture(0)]],
                            texture2d<float, access::sample> curP  [[texture(1)]],
                            texture2d<float, access::sample> flow  [[texture(2)]],
                            texture2d<float, access::write>  outP  [[texture(3)]],
                            texture2d<float, access::sample> conf  [[texture(4)]],
                            texture2d<float, access::sample> occT  [[texture(5)]],
                            texture2d<float, access::sample> hud   [[texture(6)]],
                            texture2d<float, access::sample> priorT [[texture(7)]],
                            texture2d<float, access::read>   cutT   [[texture(8)]],
                            constant RenderParams& P [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outP.get_width() || gid.y >= outP.get_height()) return;
        float2 sz = float2(outP.get_width(), outP.get_height());
        float2 x = float2(gid) + 0.5;
        float2 uv = x / sz;
        float2 s = float2(flow.get_width(), flow.get_height()) / sz;
        float2 v = flow.sample(lin, x * s).xy / s;
        // Confidence was already eroded (neighbourhood minimum) at half res; then remove HUD areas.
        float m = conf.sample(lin, x * s).r;
        m *= 1.0 - saturate(hud.sample(nlin, uv).r);
        m *= 1.0 - saturate(cutT.read(uint2(0, 0)).r);       // v3: scene cut / flash → show the real frame
        float2 occ = occT.sample(nlin, uv).rg;
        float4 outc;
        if (P.extrap != 0) {
            float k = P.t - 1.0;
            // Fixed point: use the motion of the content that lands here, not of whatever was here before.
            float2 v2 = flow.sample(lin, (x - k * v) * s).xy / s;
            float2 d = k * v2;
            float len = length(d);
            if (len > P.maxShift) d *= P.maxShift / len;
            if (P.usePrior != 0) {
                // v3: where this frame's motion disagrees with last frame's (camera turning / accelerating),
                // predict less far ahead — that's where extrapolation wobbles.
                float4 pr = priorT.sample(lin, (x - k * v) * s);
                float dis = length(v2 * s - pr.xy);            // in 1/2-res px
                d *= 1.0 - 0.7 * smoothstep(1.0, 4.0, dis) * saturate(pr.z);
            }
            float mm = m * occ.r;
            d *= smoothstep(0.0, 1.0, mm);          // shorten the prediction where it isn't trustworthy
            float2 p = x - d;
            mm *= inside(p, sz);
            outc = mix(curP.sample(lin, x), curP.sample(lin, p), mm);
        } else {
            float2 pa = x - P.t * v;
            float2 pb = x + (1.0 - P.t) * v;
            float4 a = prevP.sample(lin, pa);
            float4 b = curP.sample(lin, pb);
            // Occlusion-aware weights: an area only one frame can see comes from that frame alone.
            float wa = (1.0 - P.t) * occ.r * inside(pa, sz);
            float wb = P.t * occ.g * inside(pb, sz);
            float ws = wa + wb;
            float4 warped = (ws > 1e-3) ? (a * wa + b * wb) / ws : ((P.t < 0.5) ? a : b);
            float4 fb = (P.t < 0.5) ? prevP.sample(lin, x) : curP.sample(lin, x);
            float mm = m * step(1e-3, ws);
            outc = mix(fb, warped, mm);
        }
        outP.write(outc, gid);
    }

    // Final picture pass: optional deband, then levels/contrast (luma) or saturation (chroma), plus faint grain.
    kernel void post(texture2d<float, access::sample> src [[texture(0)]],
                     texture2d<float, access::write>  dst [[texture(1)]],
                     constant PostParams& P [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 x = float2(gid) + 0.5;
        float4 c = src.sample(lin, x);
        float4 r = c;
        if (P.deband != 0) {
            for (int it = 1; it <= 2; it++) {
                float rad = P.radius * float(it) * (0.5 + 0.5 * rnd(gid, P.frame * 3u + uint(it)));
                float ang = rnd(gid, P.frame * 5u + uint(it) * 17u) * 6.2831853;
                float2 o = float2(cos(ang), sin(ang)) * rad;
                float2 o2 = float2(-o.y, o.x);
                float4 a = src.sample(lin, x + o), b = src.sample(lin, x - o);
                float4 e = src.sample(lin, x + o2), d = src.sample(lin, x - o2);
                float4 avg = (a + b + e + d) * 0.25;
                float4 diff = max(max(fabs(a - c), fabs(b - c)), max(fabs(e - c), fabs(d - c)));
                r = mix(r, avg, step(diff, float4(P.threshold / float(it))));
            }
            r += (rnd(gid, P.frame * 11u + 101u) - 0.5) * P.grain;
        }
        float span = max(P.white - P.black, 0.1);
        if (P.chroma == 0) {
            float y = (r.r - P.black) / span;
            y = (y - 0.5) * P.contrast + 0.5;
            r.r = P.lo + y * (P.hi - P.lo);
        } else {
            float g = min((P.hi - P.lo) / span, 1.6) * P.sat;
            r.rg = (r.rg - 0.5) * g + 0.5;
        }
        dst.write(clamp(r, 0.0, 1.0), gid);
    }
    """

    // MARK: Shaders (v1 fallback — the previous, known-good kernels; used only if the optimized ones fail to compile)

    private static let shaderSourceV1 = """
    #include <metal_stdlib>
    using namespace metal;

    constexpr sampler lin(coord::pixel, address::clamp_to_edge, filter::linear);
    constexpr sampler nlin(coord::normalized, address::clamp_to_edge, filter::linear);

    struct SearchParams { float t; int radius; float lambda; int hasInit; int patch; float step; int zeroCand; };
    struct ConfParams { float t; float strict; };
    struct RenderParams { float t; int extrap; float maxShift; int pad; };
    struct ConsistParams { float t; int extrap; };
    struct PostParams { float threshold; float radius; float grain; uint frame;
                        float black; float white; float sat; float contrast;
                        float lo; float hi; int chroma; int deband; };

    inline float rnd(uint2 p, uint seed) {
        uint h = p.x * 1973u + p.y * 9277u + seed * 26699u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h ^= h >> 16;
        return float(h & 0xFFFFFFu) / 16777216.0;
    }

    // 1 well inside the picture, falling to 0 at the border (avoids smearing/stretching edge pixels).
    inline float inside(float2 p, float2 sz) {
        float e = min(min(p.x, p.y), min(sz.x - p.x, sz.y - p.y));
        return smoothstep(0.0, 2.0, e);
    }

    kernel void down2(texture2d<float, access::sample> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 p = float2(gid) * 2.0 + 1.0;
        dst.write(float4(src.sample(lin, p).r, 0, 0, 1), gid);
    }

    // Symmetric block matching around an initial vector. step < 1 gives sub-pixel refinement.
    kernel void search(texture2d<float, access::sample> prevT [[texture(0)]],
                       texture2d<float, access::sample> curT  [[texture(1)]],
                       texture2d<float, access::sample> initF [[texture(2)]],
                       texture2d<float, access::write>  outF  [[texture(3)]],
                       constant SearchParams& P [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outF.get_width() || gid.y >= outF.get_height()) return;
        float2 dim = float2(prevT.get_width(), prevT.get_height());
        float2 x = float2(gid) + 0.5;
        float t = P.t;
        float2 v0 = float2(0.0);
        if (P.hasInit != 0) {
            float2 s = float2(initF.get_width(), initF.get_height()) / float2(outF.get_width(), outF.get_height());
            v0 = initF.sample(lin, x * s).xy / s;
        }
        float best = 1e9;
        float2 bestV = v0;
        int R = P.radius;
        int K = P.patch;
        int N = 2 * R + 1;
        int startC = (P.zeroCand != 0) ? -1 : 0;
        for (int c = startC; c < N * N; c++) {
            float2 v = (c < 0) ? float2(0.0) : v0 + float2(float(c % N - R), float(c / N - R)) * P.step;
            float2 pa = x - t * v;
            float2 pb = x + (1.0 - t) * v;
            float cost = 0.0;
            for (int dy = -K; dy <= K; dy++) {
                for (int dx = -K; dx <= K; dx++) {
                    float2 o = float2(dx, dy);
                    cost += fabs(prevT.sample(lin, pa + o).r - curT.sample(lin, pb + o).r);
                }
            }
            bool outside = any(pa < 0.0) || any(pa > dim) || any(pb < 0.0) || any(pb > dim);
            cost += outside ? 0.5 : 0.0;
            cost += P.lambda * length(v) + (c < 0 ? 0.0 : P.lambda * 0.5 * length(v - v0));
            if (cost < best) { best = cost; bestV = v; }
        }
        outF.write(float4(bestV, 0, 0), gid);
    }

    kernel void median3(texture2d<float, access::read>  inF  [[texture(0)]],
                        texture2d<float, access::write> outF [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
        int w = inF.get_width(), h = inF.get_height();
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        float2 v[9];
        int k = 0;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            int2 p = clamp(int2(gid) + int2(dx, dy), int2(0), int2(w - 1, h - 1));
            v[k++] = inF.read(uint2(p)).xy;
        }
        float best = 1e9; float2 bv = v[4];
        for (int i = 0; i < 9; i++) {
            float d = 0.0;
            for (int j = 0; j < 9; j++) d += length(v[i] - v[j]);
            if (d < best) { best = d; bv = v[i]; }
        }
        outF.write(float4(bv, 0, 0), gid);
    }

    // Confidence: 1 where the motion vector explains the change well and the pixel actually moves, else 0.
    kernel void confidence(texture2d<float, access::sample> prevT [[texture(0)]],
                           texture2d<float, access::sample> curT  [[texture(1)]],
                           texture2d<float, access::sample> flow  [[texture(2)]],
                           texture2d<float, access::write>  outM  [[texture(3)]],
                           constant ConfParams& CP [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outM.get_width() || gid.y >= outM.get_height()) return;
        float t = CP.t;
        float2 x = float2(gid) + 0.5;
        float2 v = flow.sample(lin, x).xy;
        float err = 0.0, stat = 0.0, tex = 0.0;
        float c0 = curT.sample(lin, x).r;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            float2 o = float2(dx, dy);
            float a = prevT.sample(lin, x + o - t * v).r;
            float b = curT.sample(lin, x + o + (1.0 - t) * v).r;
            err += fabs(a - b);
            float c = curT.sample(lin, x + o).r;
            stat += fabs(prevT.sample(lin, x + o).r - c);
            tex += fabs(c - c0);
        }
        err /= 9.0; stat /= 9.0; tex /= 9.0;
        float st = max(CP.strict, 0.5);
        float trust = 1.0 - smoothstep(0.025 / st, 0.07 / st, err - 0.25 * tex);
        float moving = smoothstep(0.004, 0.015, stat) * smoothstep(0.15, 0.6, length(v));
        // Very fast motion is where prediction breaks down: fade to the real frame instead of smearing.
        float speedLimit = 56.0 / st;                       // half-res px per frame
        float slow = 1.0 - smoothstep(speedLimit * 0.55, speedLimit, length(v));
        outM.write(float4(trust * moving * slow, 0, 0, 1), gid);
    }

    // Max mode: is each output pixel visible in prev / in cur? (forward/backward flow agreement)
    kernel void consistency(texture2d<float, access::sample> flowM [[texture(0)]],
                            texture2d<float, access::sample> flowF [[texture(1)]],
                            texture2d<float, access::sample> flowB [[texture(2)]],
                            texture2d<float, access::write>  outO  [[texture(3)]],
                            constant ConsistParams& P [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outO.get_width() || gid.y >= outO.get_height()) return;
        float2 x = float2(gid) + 0.5;
        float2 v = flowM.sample(lin, x).xy;
        float lo = 0.6 + 0.08 * length(v);
        float hi = lo + 1.2;
        float prevVis, curVis;
        if (P.extrap != 0) {
            // Flow is anchored at the newest frame; motion is trustworthy if the forward flow agrees.
            float2 fa = flowF.sample(lin, x - v).xy;
            prevVis = 1.0 - smoothstep(lo, hi, length(fa - v));
            curVis = 1.0;
        } else {
            float2 fa = flowF.sample(lin, x - P.t * v).xy;
            float2 bb = flowB.sample(lin, x + (1.0 - P.t) * v).xy;
            prevVis = 1.0 - smoothstep(lo, hi, length(fa - v));
            curVis = 1.0 - smoothstep(lo, hi, length(bb - v));
            // Neither agrees: that's bad flow, not occlusion — leave it to the confidence mask.
            if (prevVis + curVis < 0.2) { prevVis = 1.0; curVis = 1.0; }
        }
        outO.write(float4(prevVis, curVis, 0, 1), gid);
    }

    kernel void renderPlane(texture2d<float, access::sample> prevP [[texture(0)]],
                            texture2d<float, access::sample> curP  [[texture(1)]],
                            texture2d<float, access::sample> flow  [[texture(2)]],
                            texture2d<float, access::write>  outP  [[texture(3)]],
                            texture2d<float, access::sample> conf  [[texture(4)]],
                            texture2d<float, access::sample> occT  [[texture(5)]],
                            texture2d<float, access::sample> hud   [[texture(6)]],
                            constant RenderParams& P [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outP.get_width() || gid.y >= outP.get_height()) return;
        float2 sz = float2(outP.get_width(), outP.get_height());
        float2 x = float2(gid) + 0.5;
        float2 uv = x / sz;
        float2 s = float2(flow.get_width(), flow.get_height()) / sz;
        float2 v = flow.sample(lin, x * s).xy / s;
        // Soft confidence (min over a small neighbourhood so mistrusted areas get a margin), minus HUD areas.
        float m = 1.0;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++)
            m = min(m, conf.sample(lin, x * s + float2(dx, dy) * 1.5).r);
        m *= 1.0 - saturate(hud.sample(nlin, uv).r);
        float2 occ = occT.sample(nlin, uv).rg;
        float4 outc;
        if (P.extrap != 0) {
            float k = P.t - 1.0;
            // Fixed point: use the motion of the content that lands here, not of whatever was here before.
            float2 v2 = flow.sample(lin, (x - k * v) * s).xy / s;
            float2 d = k * v2;
            float len = length(d);
            if (len > P.maxShift) d *= P.maxShift / len;
            float mm = m * occ.r;
            d *= smoothstep(0.0, 1.0, mm);          // shorten the prediction where it isn't trustworthy
            float2 p = x - d;
            mm *= inside(p, sz);
            outc = mix(curP.sample(lin, x), curP.sample(lin, p), mm);
        } else {
            float2 pa = x - P.t * v;
            float2 pb = x + (1.0 - P.t) * v;
            float4 a = prevP.sample(lin, pa);
            float4 b = curP.sample(lin, pb);
            // Occlusion-aware weights: an area only one frame can see comes from that frame alone.
            float wa = (1.0 - P.t) * occ.r * inside(pa, sz);
            float wb = P.t * occ.g * inside(pb, sz);
            float ws = wa + wb;
            float4 warped = (ws > 1e-3) ? (a * wa + b * wb) / ws : ((P.t < 0.5) ? a : b);
            float4 fb = (P.t < 0.5) ? prevP.sample(lin, x) : curP.sample(lin, x);
            float mm = m * step(1e-3, ws);
            outc = mix(fb, warped, mm);
        }
        outP.write(outc, gid);
    }

    // Final picture pass: optional deband, then levels/contrast (luma) or saturation (chroma), plus faint grain.
    kernel void post(texture2d<float, access::sample> src [[texture(0)]],
                     texture2d<float, access::write>  dst [[texture(1)]],
                     constant PostParams& P [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 x = float2(gid) + 0.5;
        float4 c = src.sample(lin, x);
        float4 r = c;
        if (P.deband != 0) {
            for (int it = 1; it <= 2; it++) {
                float rad = P.radius * float(it) * (0.5 + 0.5 * rnd(gid, P.frame * 3u + uint(it)));
                float ang = rnd(gid, P.frame * 5u + uint(it) * 17u) * 6.2831853;
                float2 o = float2(cos(ang), sin(ang)) * rad;
                float2 o2 = float2(-o.y, o.x);
                float4 a = src.sample(lin, x + o), b = src.sample(lin, x - o);
                float4 e = src.sample(lin, x + o2), d = src.sample(lin, x - o2);
                float4 avg = (a + b + e + d) * 0.25;
                float4 diff = max(max(fabs(a - c), fabs(b - c)), max(fabs(e - c), fabs(d - c)));
                r = mix(r, avg, step(diff, float4(P.threshold / float(it))));
            }
            r += (rnd(gid, P.frame * 11u + 101u) - 0.5) * P.grain;
        }
        float span = max(P.white - P.black, 0.1);
        if (P.chroma == 0) {
            float y = (r.r - P.black) / span;
            y = (y - 0.5) * P.contrast + 0.5;
            r.r = P.lo + y * (P.hi - P.lo);
        } else {
            float g = min((P.hi - P.lo) / span, 1.6) * P.sat;
            r.rg = (r.rg - 0.5) * g + 0.5;
        }
        dst.write(clamp(r, 0.0, 1.0), gid);
    }
    """
}
