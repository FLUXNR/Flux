import Foundation
import Metal
import CoreVideo
import Combine

// Stream cleanup: a GPU pre-filter for compressed sources (remote play, streaming, low-bitrate files). It runs once per
// real frame, before frame generation or the Direct view, so the optical flow never sees macroblock edges or noise.
//
//  pass 1: deblock luma and chroma along the detected block grid; every 30th frame also collects grid statistics
//  pass 2: luma gets a bilateral filter, temporal denoise and optional deband (Strong) and anti-flicker;
//          chroma gets a small bilateral filter
//
// The output has the input's pixel format. When cleanup is off, process() returns nil and costs nothing.

/// One axis of a detected coding-block grid. `period` may be fractional when the remote-play app scaled its
/// decoded video to the window (e.g. 8 px blocks shown at 1.5× → 12, at 4/3 → 10.67).
struct CleanupGrid: Equatable {
    var period: Float
    var phase: Float
    var score: Float          // mean flat-step energy on grid columns / overall mean (1 = no grid)
    var spread: Float         // how much of the step leaks into the neighbouring columns (scaled video → wide)
}

final class StreamCleanup {
    // MARK: Settings — set and read on the pipeline queue
    /// 0 off, 1 light, 2 strong, 3 auto.
    var level = 3
    var antiFlicker = false
    /// Auto mode resolves to Light when true (window / display / remote-play capture, low-bitrate files), else Off.
    var autoCompressed = false
    /// Applied to every output buffer after the source's attachments were copied. Defaults to the same Rec.709 tag
    /// copyOut() sets, but only on 8-bit output so a 10-bit (HDR) source keeps its own transfer/primaries tags.
    var colorTagger: ((CVPixelBuffer) -> Void)? = { pb in
        let f = CVPixelBufferGetPixelFormatType(pb)
        if f == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
            MetalInterpolator.tagColor(pb)
        }
    }

    var effectiveLevel: Int { level >= 3 ? (autoCompressed ? 1 : 0) : max(0, level) }
    var isActive: Bool { effectiveLevel > 0 || antiFlicker }

    // MARK: Metal state
    private struct Kernels {
        let detectCols: MTLComputePipelineState
        let detectRows: MTLComputePipelineState
        let deblockY: MTLComputePipelineState
        let deblockC: MTLComputePipelineState
        let finalY: MTLComputePipelineState
        let finalC: MTLComputePipelineState
    }
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private var cache: CVMetalTextureCache?
    private let kLock = NSLock()
    private var _kernels: Kernels?
    private var compileFailed = false

    private var pool: CVPixelBufferPool?
    private var curW = 0, curH = 0
    private var curFmt: OSType = 0
    private var tmpY: MTLTexture?
    private var tmpC: MTLTexture?
    private var hist: [MTLTexture] = []
    private var histIdx = 0
    private var historyValid = false
    private var colBins: MTLBuffer?
    private var rowBins: MTLBuffer?
    private var frameNo = 0
    private var gpuErrors = 0

    // Grid detection (analysis runs on `analysisQueue`; results read under gridLock)
    private let gridLock = NSLock()
    private var trackX = AxisTracker()
    private var trackY = AxisTracker()
    private var analysing = false
    private var gridGen = 0
    private let analysisQueue = DispatchQueue(label: "flux.cleanup.grid", qos: .utility)

    // Stats (pipeline queue)
    private var statN = 0
    private var statGPU = 0.0, statGPUMax = 0.0, statWall = 0.0

    init() {
        device = MTLCreateSystemDefaultDevice()
        queue = device?.makeCommandQueue()
        queue?.label = "flux.cleanup"
        if let device { CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache) }
        // Compile off the launch path; process() returns nil until the kernels are ready (~50–100 ms).
        DispatchQueue.global(qos: .utility).async { [weak self] in self?.compile() }
    }

    /// Forget the temporal history (source switch, seek). The next frame is filtered spatially only.
    func invalidateHistory() { historyValid = false }

    // MARK: Per-frame entry (pipeline queue)

    /// Cleans one real frame. Returns nil when cleanup is off, the format isn't supported or the GPU failed —
    /// the caller then uses its normal path (copyOut / the raw frame).
    func process(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let lvl = effectiveLevel
        guard lvl > 0 || antiFlicker else { historyValid = false; return nil }
        guard let K = kernels(), let device, let queue, let cache, CVPixelBufferGetPlaneCount(src) == 2 else { return nil }
        let fmt = CVPixelBufferGetPixelFormatType(src)
        let tenBit: Bool
        switch fmt {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: tenBit = false
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: tenBit = true
        default: return nil
        }
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        guard w >= 32, h >= 32 else { return nil }
        if w != curW || h != curH || fmt != curFmt {
            guard rebuild(device, cache, src, fmt) else { return nil }
        }
        guard let pool, let tmpY, let tmpC, hist.count == 2 else { return nil }

        var dstOut: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dstOut) == kCVReturnSuccess, let dst = dstOut else { return nil }
        var keep: [CVMetalTexture] = []
        let yF: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm
        let cF: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm
        guard let sy = tex(cache, src, 0, yF, &keep), let sc = tex(cache, src, 1, cF, &keep),
              let dy = tex(cache, dst, 0, yF, &keep), let dc = tex(cache, dst, 1, cF, &keep) else { return nil }

        var P = Params()
        let grids = gridSnapshot()
        if lvl > 0 {
            let strong = lvl >= 2
            if let g = grids.x { P.gx = StreamCleanup.gpuGrid(g) }
            if let g = grids.y { P.gy = StreamCleanup.gpuGrid(g) }
            P.alpha = (strong ? 20 : 12) / 255
            P.beta = (strong ? 4 : 2.5) / 255
            P.strength = strong ? 1.0 : 0.85
            P.spatialOn = 1
            let sr: Float = (strong ? 5 : 3) / 255, ss: Float = strong ? 1.4 : 1.0, scr: Float = (strong ? 7 : 4) / 255
            P.sigmaR = 1 / (2 * sr * sr)
            P.sigmaS2 = 1 / (2 * ss * ss)
            P.chromaSigmaR = 1 / (2 * scr * scr)
            P.tAmount = strong ? 0.45 : 0.25
            P.tThresh = (strong ? 4.5 : 3) / 255
            P.debandOn = strong ? 1 : 0
            P.debandThresh = 2.5 / 255
            P.debandRadius = max(8, min(32, 14 * Float(h) / 1080))
        }
        P.afOn = antiFlicker ? 1 : 0
        P.afThresh = 6 / 255
        P.hasPrev = historyValid ? 1 : 0
        P.ditherAmp = tenBit ? 1 / 1023 : 1 / 255
        var PC = P                                  // chroma plane: half resolution → half the grid period
        PC.gx.period *= 0.5; PC.gx.phase *= 0.5; PC.gx.h = 1
        PC.gy.period *= 0.5; PC.gy.phase *= 0.5; PC.gy.h = 1
        if PC.gx.period < 3.5 { PC.gx.on = 0 }      // a 4:2:0 4-px chroma grid is too fine to treat safely
        if PC.gy.period < 3.5 { PC.gy.on = 0 }

        gridLock.lock()
        let detect = lvl > 0 && frameNo % 30 == 0 && !analysing
        if detect { analysing = true }
        let gen = gridGen
        gridLock.unlock()

        let wall0 = DispatchTime.now().uptimeNanoseconds
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            if detect { gridLock.lock(); analysing = false; gridLock.unlock() }
            return nil
        }
        let cw = CVPixelBufferGetWidthOfPlane(src, 1), ch = CVPixelBufferGetHeightOfPlane(src, 1)
        if detect, let colBins, let rowBins {
            memset(colBins.contents(), 0, colBins.length)
            memset(rowBins.contents(), 0, rowBins.length)
            enc.setComputePipelineState(K.detectCols)
            enc.setTexture(sy, index: 0); enc.setBuffer(colBins, offset: 0, index: 1)
            dispatch(enc, K.detectCols, w, (h + 3) / 4)
            enc.setComputePipelineState(K.detectRows)
            enc.setTexture(sy, index: 0); enc.setBuffer(rowBins, offset: 0, index: 1)
            dispatch(enc, K.detectRows, (w + 3) / 4, h)
        }
        enc.setComputePipelineState(K.deblockY)
        enc.setTexture(sy, index: 0); enc.setTexture(tmpY, index: 1)
        enc.setBytes(&P, length: MemoryLayout<Params>.stride, index: 0)
        dispatch(enc, K.deblockY, w, h)
        enc.setComputePipelineState(K.deblockC)
        enc.setTexture(sc, index: 0); enc.setTexture(tmpC, index: 1)
        enc.setBytes(&PC, length: MemoryLayout<Params>.stride, index: 0)
        dispatch(enc, K.deblockC, cw, ch)
        enc.memoryBarrier(scope: .textures)
        enc.setComputePipelineState(K.finalY)
        enc.setTexture(tmpY, index: 0); enc.setTexture(hist[histIdx], index: 1)
        enc.setTexture(dy, index: 2); enc.setTexture(hist[histIdx ^ 1], index: 3)
        enc.setBytes(&P, length: MemoryLayout<Params>.stride, index: 0)
        dispatch(enc, K.finalY, w, h)
        enc.setComputePipelineState(K.finalC)
        enc.setTexture(tmpC, index: 0); enc.setTexture(dc, index: 1)
        enc.setBytes(&PC, length: MemoryLayout<Params>.stride, index: 0)
        dispatch(enc, K.finalC, cw, ch)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()                     // ~1 ms; the frame is needed right away by frame gen / Direct
        withExtendedLifetime(keep) {}

        if let e = cb.error {
            gpuErrors += 1
            if gpuErrors <= 5 || gpuErrors % 100 == 0 { vlog("cleanup GPU error #\(gpuErrors): \(e.localizedDescription)") }
            historyValid = false
            if detect { gridLock.lock(); analysing = false; gridLock.unlock() }
            return nil
        }
        histIdx ^= 1
        historyValid = true
        frameNo &+= 1
        let gpu = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        if gpu > 0 && gpu < 100 { statGPU += gpu; statGPUMax = max(statGPUMax, gpu) }
        statWall += Double(DispatchTime.now().uptimeNanoseconds &- wall0) / 1_000_000
        statN += 1
        if frameNo % 300 == 0 { CVMetalTextureCacheFlush(cache, 0) }

        CVBufferPropagateAttachments(src, dst)
        colorTagger?(dst)

        if detect, let colBins, let rowBins {
            let cols = Array(UnsafeBufferPointer(start: colBins.contents().assumingMemoryBound(to: UInt32.self), count: w))
            let rows = Array(UnsafeBufferPointer(start: rowBins.contents().assumingMemoryBound(to: UInt32.self), count: h))
            analysisQueue.async { [weak self] in
                let gx = StreamCleanup.analyse(cols), gy = StreamCleanup.analyse(rows)
                guard let self else { return }
                self.gridLock.lock()
                defer { self.gridLock.unlock() }
                self.analysing = false
                guard gen == self.gridGen else { return }          // resolution changed meanwhile
                let bx = self.trackX.current, by = self.trackY.current
                self.trackX.update(gx); self.trackY.update(gy)
                if self.trackX.current?.period != bx?.period || self.trackY.current?.period != by?.period {
                    vlog("cleanup grid: x \(StreamCleanup.describe(self.trackX.current))  y \(StreamCleanup.describe(self.trackY.current))")
                }
            }
        }
        return dst
    }

    /// One stats line per tick (pipeline queue); nil while cleanup is off and idle. Resets the counters.
    func statsLine() -> String? {
        defer { statN = 0; statGPU = 0; statGPUMax = 0; statWall = 0 }
        guard isActive || statN > 0 else { return nil }
        let names = ["off", "light", "strong"]
        let lvlText = (level >= 3 ? "auto→" : "") + names[max(0, min(2, effectiveLevel))]
        let g = gridSnapshot()
        let n = Double(max(statN, 1))
        return String(format: "cleanup %@%@  gpu %.2f ms avg / %.2f max  wall %.2f ms  frames %d  grid x %@ y %@",
                      lvlText, antiFlicker ? " +antiflicker" : "", statGPU / n, statGPUMax, statWall / n, statN,
                      StreamCleanup.describe(g.x), StreamCleanup.describe(g.y))
    }

    // MARK: Setup

    private func kernels() -> Kernels? {
        kLock.lock(); defer { kLock.unlock() }
        return _kernels
    }

    private func compile() {
        guard let device else { return }
        do {
            let lib = try device.makeLibrary(source: StreamCleanup.shaderSource, options: nil)
            func ps(_ n: String) throws -> MTLComputePipelineState {
                guard let f = lib.makeFunction(name: n) else { throw FrameGenError.setup("cleanup kernel \(n) missing") }
                return try device.makeComputePipelineState(function: f)
            }
            let k = Kernels(detectCols: try ps("cl_detect_cols"), detectRows: try ps("cl_detect_rows"),
                            deblockY: try ps("cl_deblock_y"), deblockC: try ps("cl_deblock_c"),
                            finalY: try ps("cl_final_y"), finalC: try ps("cl_final_c"))
            kLock.lock(); _kernels = k; kLock.unlock()
            vlog("stream cleanup kernels ready")
        } catch {
            kLock.lock(); compileFailed = true; kLock.unlock()
            vlog("stream cleanup shaders FAILED to compile — cleanup disabled. Compiler output:\n\(error)")
        }
    }

    private func rebuild(_ device: MTLDevice, _ cache: CVMetalTextureCache, _ src: CVPixelBuffer, _ fmt: OSType) -> Bool {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        let cw = CVPixelBufferGetWidthOfPlane(src, 1), ch = CVPixelBufferGetHeightOfPlane(src, 1)
        CVMetalTextureCacheFlush(cache, 0)
        var p: CVPixelBufferPool?
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: fmt,
            kCVPixelBufferWidthKey as String: w,
            kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 12] as CFDictionary,
                                attrs as CFDictionary, &p)
        func makeTex(_ f: MTLPixelFormat, _ tw: Int, _ th: Int) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: tw, height: th, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
        }
        guard let p, let ty = makeTex(.r16Float, w, h), let tc = makeTex(.rg16Float, cw, ch),
              let h0 = makeTex(.r16Float, w, h), let h1 = makeTex(.r16Float, w, h),
              let cb = device.makeBuffer(length: w * 4, options: .storageModeShared),
              let rb = device.makeBuffer(length: h * 4, options: .storageModeShared) else {
            vlog("cleanup: couldn't allocate buffers for \(w)x\(h)")
            curW = 0; curH = 0; curFmt = 0; pool = nil
            return false
        }
        pool = p; tmpY = ty; tmpC = tc; hist = [h0, h1]; histIdx = 0; historyValid = false
        colBins = cb; rowBins = rb
        curW = w; curH = h; curFmt = fmt
        gridLock.lock(); trackX = AxisTracker(); trackY = AxisTracker(); gridGen += 1; gridLock.unlock()
        vlog("stream cleanup: \(w)x\(h) fmt=\(fmt)")
        return true
    }

    private func tex(_ cache: CVMetalTextureCache, _ pb: CVPixelBuffer, _ plane: Int, _ f: MTLPixelFormat,
                     _ keep: inout [CVMetalTexture]) -> MTLTexture? {
        var t: CVMetalTexture?
        let r = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, f,
                                                          CVPixelBufferGetWidthOfPlane(pb, plane),
                                                          CVPixelBufferGetHeightOfPlane(pb, plane), plane, &t)
        guard r == kCVReturnSuccess, let t, let mt = CVMetalTextureGetTexture(t) else { return nil }
        keep.append(t)
        return mt
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ ps: MTLComputePipelineState, _ w: Int, _ h: Int) {
        let tw = ps.threadExecutionWidth
        let th = max(1, min(8, ps.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    // MARK: Grid detection (CPU side)

    private struct AxisTracker {
        var current: CleanupGrid?
        var candidate: CleanupGrid?
        var misses = 0
        /// Hysteresis: a new period must be seen twice in a row (or once with very strong evidence); a grid is
        /// dropped after three detections without one (~1.5 s at 60 fps).
        mutating func update(_ g: CleanupGrid?) {
            guard let g else {
                misses += 1; candidate = nil
                if misses >= 3 { current = nil }
                return
            }
            misses = 0
            if let c = current, abs(c.period - g.period) < 0.02 { current = g; candidate = nil; return }
            if let c = candidate, abs(c.period - g.period) < 0.02 { current = g; candidate = nil; return }
            if current == nil && g.score >= 2.2 { current = g; candidate = nil; return }
            candidate = g
        }
    }

    private func gridSnapshot() -> (x: CleanupGrid?, y: CleanupGrid?) {
        gridLock.lock(); defer { gridLock.unlock() }
        return (trackX.current, trackY.current)
    }

    private static func describe(_ g: CleanupGrid?) -> String {
        guard let g else { return "-" }
        return String(format: "%.2f@%.2f(s%.1f%@)", g.period, g.phase, g.score, gpuGrid(g).h > 1.5 ? " wide" : "")
    }

    private static func gpuGrid(_ g: CleanupGrid) -> GridParams {
        // Native coding grids (8 / 16 / 32 px) have one-pixel steps; a scaled grid (fractional or 12, 24…) has a
        // 2–3 px ramp from the app's scaler, so the filter reads its levels further out.
        let p = g.period
        let native = abs(p - 8) < 0.05 || abs(p - 16) < 0.05 || abs(p - 32) < 0.05
        let wide = g.spread > 0.35 || (!native && p >= 11.5)
        return GridParams(period: p, phase: g.phase, on: 1, h: wide ? 2 : 1)
    }

    /// Finds a periodic block grid in per-column (or per-row) "small step between flat sides" energy.
    /// Coarse scan of periods 6…34 px (1/16 px steps, best phase per period), then fine refinement and a harmonic
    /// check: if top/2, top/3 or top/4 explains ≥ 85 % as well, the finer grid wins (8 px inside a 16/32 px pattern).
    /// Pure function; ~5–10 ms for 1920 bins in a release build (every 30th frame, on a utility queue).
    static func analyse(_ bins: [UInt32]) -> CleanupGrid? {
        let n = bins.count
        guard n >= 96 else { return nil }
        var v = [Double](repeating: 0, count: n)
        var total = 0.0
        for i in 2..<(n - 1) { v[i] = Double(bins[i]); total += v[i] }
        let mean = total / Double(n - 3)
        guard mean > 0.5 else { return nil }          // flat / black frame: no evidence either way

        func score(_ p: Double) -> (s: Double, ph: Double) {
            var bestS = 0.0, bestPh = 0.0
            var ph = 0.0
            while ph < p - 1e-9 {
                var s = 0.0, c = 0
                var k = 0.0
                while true {
                    let x = Int((ph + k * p - 0.5).rounded(.up))
                    if x >= n - 1 { break }
                    if x >= 2 { s += v[x]; c += 1 }
                    k += 1
                }
                if c >= 6 {
                    let sc = s / Double(c) / mean
                    if sc > bestS { bestS = sc; bestPh = ph }
                }
                ph += 0.25
            }
            return (bestS, bestPh)
        }
        func fine(_ q: Double) -> (p: Double, s: Double, ph: Double) {
            var best = (p: q, s: 0.0, ph: 0.0)
            for t in [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14] {
                let p = q + Double(t) * 0.005
                guard p >= 6 else { continue }
                let r = score(p)
                if r.s > best.s { best = (p, r.s, r.ph) }
            }
            return best
        }

        var top = (p: 0.0, s: 0.0, ph: 0.0)
        var i = 0
        while true {
            let p = 6.0 + Double(i) * 0.0625
            if p > 34.0 + 1e-9 { break }
            let r = score(p)
            if r.s > top.s { top = (p, r.s, r.ph) }
            i += 1
        }
        guard top.s >= 1.6 else { return nil }
        let refined = fine(top.p)
        if refined.s > top.s { top = refined }
        var pick = top
        for k in [4.0, 3.0, 2.0] {
            let q = top.p / k
            guard q >= 6 else { continue }
            let f = fine(q)
            if f.s >= top.s * 0.85 { pick = f; break }
        }
        // Step width: how much the step energy leaks into the neighbouring columns (0 = sharp, native size).
        var sp = 0.0, sc = 0
        var k = 0.0
        while true {
            let x = Int((pick.ph + k * pick.p - 0.5).rounded(.up))
            if x >= n - 2 { break }
            if x >= 3 && v[x] > mean * 1.2 {
                sp += max(0, (v[x - 1] + v[x + 1]) * 0.5 - mean) / (v[x] - mean)
                sc += 1
            }
            k += 1
        }
        return CleanupGrid(period: Float(pick.p), phase: Float(pick.ph), score: Float(pick.s),
                           spread: sc > 0 ? Float(sp / Double(sc)) : 0)
    }

    // MARK: GPU parameter block (mirrors CLParams in the shader; 24 × 4-byte fields)

    struct GridParams { var period: Float = 8; var phase: Float = 0; var on: Float = 0; var h: Float = 1 }
    private struct Params {
        var gx = GridParams(), gy = GridParams()
        var alpha: Float = 0, beta: Float = 1, strength: Float = 0, spatialOn: Float = 0
        var sigmaR: Float = 1, sigmaS2: Float = 1, chromaSigmaR: Float = 1, hasPrev: Float = 0
        var tAmount: Float = 0, tThresh: Float = 1, afOn: Float = 0, afThresh: Float = 1
        var debandOn: Float = 0, debandThresh: Float = 0, debandRadius: Float = 14, ditherAmp: Float = 0
    }

    // MARK: Shaders

    static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct CLGrid { float period; float phase; float on; float h; };
    struct CLParams {
        CLGrid gx; CLGrid gy;
        float alpha; float beta; float strength; float spatialOn;
        float sigmaR; float sigmaS2; float chromaSigmaR; float hasPrev;
        float tAmount; float tThresh; float afOn; float afThresh;
        float debandOn; float debandThresh; float debandRadius; float ditherAmp;
    };

    inline half  fetchv(texture2d<half, access::read> t, int2 p, half)  { return t.read(uint2(p)).r; }
    inline half2 fetchv(texture2d<half, access::read> t, int2 p, half2) { return t.read(uint2(p)).rg; }

    // Block n covers pixels whose centre lies in [phase + nP, phase + (n+1)P). Its first pixel:
    inline int blockStart(float n, float P, float ph) { return int(ceil(ph + n * P - 0.5)); }

    // Nearest block boundary to pixel x. b = first pixel on the q side; j = distance of x from the boundary
    // (0 = touching it); qside = x is on the q side (x >= b).
    inline void nearestBoundary(int x, CLGrid g, thread int &b, thread int &j, thread bool &qside) {
        float n = floor((float(x) + 0.5 - g.phase) / g.period);
        int s0 = blockStart(n, g.period, g.phase);
        int s1 = blockStart(n + 1.0, g.period, g.phase);
        int jq = x - s0, jp = s1 - 1 - x;
        if (jq >= 0 && jq <= jp) { b = s0; j = jq; qside = true; } else { b = s1; j = max(jp, 0); qside = false; }
    }

    // Correction (to add to `center`) for the block edge nearest to `pos` along `dir`.
    // Samples across the edge:  po … pi | qi … qo   (h = 1: p1 p0 | q0 q1, the H.264 taps;
    //                                                h = 2: outside the 2-px ramp a scaler leaves on a scaled grid)
    // Only a *small* step (|qi - pi| < alpha) between two *flat* sides (|pi - po|, |qi - qo| < beta) is treated
    // as a coding artefact; it is replaced by a linear ramp over 2h px either side. Real edges fail one test.
    template <typename T>
    inline T deblockAxis(texture2d<half, access::read> src, int2 pos, int2 dir, int coord, int limit, CLGrid g,
                         T center, half alpha, half beta, half strength) {
        if (g.on < 0.5 || g.period < 3.0) return T(0.0h);
        int b, j; bool q;
        nearestBoundary(coord, g, b, j, q);
        int h = int(g.h);
        int R = 2 * h;
        if (j >= R) return T(0.0h);
        int oi = 2 * h - 2, oo = oi + h;
        if (b - 1 - oo < 0 || b + oo > limit - 1) return T(0.0h);
        int2 base = pos - dir * coord;
        T pi = fetchv(src, base + dir * (b - 1 - oi), T(0.0h));
        T qi = fetchv(src, base + dir * (b + oi), T(0.0h));
        T po = fetchv(src, base + dir * (b - 1 - oo), T(0.0h));
        T qo = fetchv(src, base + dir * (b + oo), T(0.0h));
        T stp = qi - pi;
        T flat = saturate(T(1.0h) - max(abs(pi - po), abs(qi - qo)) / beta);
        T small = saturate((T(alpha) - abs(stp)) / (T(alpha) * 0.5h));
        T gate = flat * small * strength;
        half t = q ? (half(j) + 0.5h) : -(half(j) + 0.5h);
        half f = saturate((t + half(R)) / half(2 * R));
        T ramp = mix(pi, qi, T(f));
        T level = q ? qi : pi;
        T target = (j < oi) ? ramp : center + (ramp - level);
        return (target - center) * gate;
    }

    // Static per-pixel hash (frame-independent on purpose: a moving dither would be temporal noise for frame gen).
    inline float3 hash3(uint2 p) {
        uint3 v = uint3(p.x, p.y, p.x ^ (p.y << 7)) * uint3(1664525u, 1013904223u, 2654435761u) + uint3(1013904223u, 1664525u, 374761393u);
        v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
        v ^= v >> 16u;
        v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
        return float3(v) * (1.0 / 4294967296.0);
    }

    // Grid detector: small step between flat sides, accumulated per column / per row.
    inline uint stepEnergy(float a2, float a1, float b0, float b1) {
        float s = abs(b0 - a1);
        float side = max(abs(a1 - a2), abs(b1 - b0));
        if (s > 0.75 / 255.0 && s < 24.0 / 255.0 && side <= s * 0.6) return uint(s * 255.0 * 16.0 + 0.5);
        return 0u;
    }
    kernel void cl_detect_cols(texture2d<half, access::read> src [[texture(0)]],
                               device atomic_uint* bins [[buffer(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
        uint w = src.get_width(), h = src.get_height();
        uint x = gid.x, y = gid.y * 4u + 2u;
        if (x < 2u || x + 1u >= w || y >= h) return;
        uint e = stepEnergy(float(src.read(uint2(x - 2u, y)).r), float(src.read(uint2(x - 1u, y)).r),
                            float(src.read(uint2(x, y)).r), float(src.read(uint2(x + 1u, y)).r));
        if (e > 0u) atomic_fetch_add_explicit(&bins[x], e, memory_order_relaxed);
    }
    kernel void cl_detect_rows(texture2d<half, access::read> src [[texture(0)]],
                               device atomic_uint* bins [[buffer(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
        uint w = src.get_width(), h = src.get_height();
        uint x = gid.x * 4u + 2u, y = gid.y;
        if (y < 2u || y + 1u >= h || x >= w) return;
        uint e = stepEnergy(float(src.read(uint2(x, y - 2u)).r), float(src.read(uint2(x, y - 1u)).r),
                            float(src.read(uint2(x, y)).r), float(src.read(uint2(x, y + 1u)).r));
        if (e > 0u) atomic_fetch_add_explicit(&bins[y], e, memory_order_relaxed);
    }

    // Pass 1: deblock.
    kernel void cl_deblock_y(texture2d<half, access::read> src [[texture(0)]],
                             texture2d<half, access::write> dst [[texture(1)]],
                             constant CLParams& P [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
        int w = int(dst.get_width()), h = int(dst.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        int2 p = int2(gid);
        half c = src.read(gid).r;
        half a = half(P.alpha), be = half(P.beta), s = half(P.strength);
        half d = 0.0h;
        if (s > 0.0h) {
            d = deblockAxis<half>(src, p, int2(1, 0), p.x, w, P.gx, c, a, be, s)
              + deblockAxis<half>(src, p, int2(0, 1), p.y, h, P.gy, c, a, be, s);
        }
        dst.write(half4(c + d, 0.0h, 0.0h, 1.0h), gid);
    }
    kernel void cl_deblock_c(texture2d<half, access::read> src [[texture(0)]],
                             texture2d<half, access::write> dst [[texture(1)]],
                             constant CLParams& P [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
        int w = int(dst.get_width()), h = int(dst.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        int2 p = int2(gid);
        half2 c = src.read(gid).rg;
        half a = half(P.alpha * 0.75), be = half(P.beta), s = half(P.strength);
        half2 d = half2(0.0h);
        if (s > 0.0h) {
            d = deblockAxis<half2>(src, p, int2(1, 0), p.x, w, P.gx, c, a, be, s)
              + deblockAxis<half2>(src, p, int2(0, 1), p.y, h, P.gy, c, a, be, s);
        }
        half2 o = c + d;
        dst.write(half4(o.x, o.y, 0.0h, 1.0h), gid);
    }

    // Pass 2, luma: bilateral, deband (Strong), temporal denoise, anti-flicker.
    kernel void cl_final_y(texture2d<half, access::read> src [[texture(0)]],      // deblocked luma
                           texture2d<half, access::read> prev [[texture(1)]],     // previous output (history)
                           texture2d<half, access::write> dst [[texture(2)]],     // output luma plane
                           texture2d<half, access::write> histOut [[texture(3)]],
                           constant CLParams& P [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
        int w = int(dst.get_width()), h = int(dst.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        int2 p = int2(gid);
        int2 hi = int2(w - 1, h - 1);
        float y = float(src.read(gid).r);

        // 5×5 neighbourhood: bilateral weights, 3×3 mean (motion test), 5×5 variance (flatness for deband).
        float sw = 0.0, sv = 0.0, m3 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                float v = float(src.read(uint2(clamp(p + int2(dx, dy), int2(0), hi))).r);
                float d = v - y;
                float wgt = fast::exp(-float(dx * dx + dy * dy) * P.sigmaS2 - d * d * P.sigmaR);
                sw += wgt; sv += wgt * v;
                s1 += v; s2 += v * v;
                if (abs(dx) <= 1 && abs(dy) <= 1) m3 += v;
            }
        }
        float yo = P.spatialOn > 0.5 ? sv / max(sw, 1e-6) : y;
        float mean3 = m3 / 9.0;
        float mean5 = s1 / 25.0;
        float var5 = max(s2 / 25.0 - mean5 * mean5, 0.0);

        // Deband (Strong only): 4 samples on a cross at a static random angle/radius; replace with their mean only
        // where all four agree within a threshold AND the 5×5 area is flat — detail never gets averaged.
        float dither = 0.0;
        if (P.debandOn > 0.5 && var5 < (2.0 / 255.0) * (2.0 / 255.0)) {
            float3 r = hash3(gid);
            float ang = r.x * 6.2831853;
            float rad = P.debandRadius * (0.35 + 0.65 * r.y);
            int2 o = int2(round(float2(cos(ang), sin(ang)) * rad));
            int2 o2 = int2(-o.y, o.x);
            float a0 = float(src.read(uint2(clamp(p + o, int2(0), hi))).r);
            float a1 = float(src.read(uint2(clamp(p - o, int2(0), hi))).r);
            float a2 = float(src.read(uint2(clamp(p + o2, int2(0), hi))).r);
            float a3 = float(src.read(uint2(clamp(p - o2, int2(0), hi))).r);
            float avg = (a0 + a1 + a2 + a3) * 0.25;
            float diff = max(max(abs(a0 - yo), abs(a1 - yo)), max(abs(a2 - yo), abs(a3 - yo)));
            float f = saturate((P.debandThresh - diff) / (P.debandThresh * 0.5));
            yo = mix(yo, avg, f);
            dither = (r.z - 0.5) * P.ditherAmp * f;
        }

        if (P.hasPrev > 0.5) {
            float yp = float(prev.read(gid).r);
            float pm = 0.0, pmin = 1.0, pmax = 0.0;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    float v = float(prev.read(uint2(clamp(p + int2(dx, dy), int2(0), hi))).r);
                    pm += v; pmin = min(pmin, v); pmax = max(pmax, v);
                }
            }
            pm /= 9.0;
            float dmean = mean3 - pm;                     // local brightness change since the last output
            float sad = abs(dmean) + 0.5 * abs(yo - yp); // cheap motion measure (noise averages out in the means)
            // Temporal denoise: blend toward the history only where nothing moves. s² makes it fall off fast; the
            // per-pixel gate stops a static-mean but changed pixel (thin moving line) from ghosting.
            if (P.tAmount > 0.0) {
                float s = saturate(1.0 - sad / P.tThresh);
                float gate = abs(yo - yp) < 2.0 * P.tThresh ? 1.0 : 0.0;
                yo = mix(yo, yp, P.tAmount * s * s * gate);
            }
            // Anti-flicker: clamp to the previous output's 3×3 range (kills sub-pixel shimmer on static detail) and
            // damp small local brightness pumping in dark areas (encoder QP breathing). Static areas only.
            if (P.afOn > 0.5) {
                float s = saturate(1.0 - sad / P.afThresh);
                float e = 1.0 / 255.0;
                yo = mix(yo, clamp(yo, pmin - e, pmax + e), s);
                float dark = saturate((0.30 - pm) / 0.18);
                yo -= clamp(dmean, -4.0 / 255.0, 4.0 / 255.0) * 0.6 * dark * s;
            }
        }
        yo = saturate(yo);
        histOut.write(half4(half(yo), 0.0h, 0.0h, 1.0h), gid);
        dst.write(half4(half(saturate(yo + dither)), 0.0h, 0.0h, 1.0h), gid);
    }

    // Pass 2, chroma: gentle 3×3 bilateral (chroma is half-res, so this already spans 6×6 luma pixels).
    kernel void cl_final_c(texture2d<half, access::read> src [[texture(0)]],
                           texture2d<half, access::write> dst [[texture(1)]],
                           constant CLParams& P [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
        int w = int(dst.get_width()), h = int(dst.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        int2 p = int2(gid);
        int2 hi = int2(w - 1, h - 1);
        float2 c = float2(src.read(gid).rg);
        float2 o = c;
        if (P.spatialOn > 0.5) {
            float2 sw = float2(0.0), sv = float2(0.0);
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    float2 v = float2(src.read(uint2(clamp(p + int2(dx, dy), int2(0), hi))).rg);
                    float2 d = v - c;
                    float ws = (dx == 0 && dy == 0) ? 1.0 : ((dx == 0 || dy == 0) ? 0.6 : 0.36);
                    float2 wgt = ws * fast::exp(-d * d * P.chromaSigmaR);
                    sw += wgt; sv += wgt * v;
                }
            }
            o = sv / max(sw, float2(1e-6));
        }
        dst.write(half4(half(o.x), half(o.y), 0.0h, 1.0h), gid);
    }
    """
}

/// Auto cleanup follows the source kind: Light for window / display capture (remote-play streams), Off for the
/// capture card; files decide by bitrate (Pipeline.openVideoFile). Returns the subscription (keep it alive).
enum CleanupAuto {
    static func bind(_ state: AppState, _ apply: @escaping (SourceKind) -> Void) -> AnyObject {
        state.$sourceKind.removeDuplicates().receive(on: DispatchQueue.main).sink { apply($0) }
    }
}
