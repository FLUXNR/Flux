import Foundation
import Metal
import CoreMedia
import CoreVideo
import CoreGraphics
import CoreImage
import ImageIO
import VideoToolbox

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
// Frame-generation quality benchmark.
//
// From the live feed it takes runs of consecutive UNIQUE real frames (F-1,) F0, F1, F2 whose capture timestamps put
// F1 in the middle of F0..F2 (±15 % of the half gap), then
//   • interpolation: asks the active engine for t = 0.5 between F0 and F2 and compares it with the real F1 it never saw;
//   • extrapolation (GPU / Apple-flow engines only — the ones Low lag / Ultra use): predicts F2 from F0 → F1 one full
//     gap ahead (phase 1 + d12/d01) and compares it with the real F2. For the GPU engine the temporal prior is warmed
//     with the pair (F-1, F0) first, like the live Low-lag path.
// Baselines (vs F1): "repeat" = show F0 again, "blend" = 50/50 mix of F0 and F2. Extrapolation baseline: hold F1.
// Metrics run on the GPU on half-resolution luma: PSNR, block SSIM (8×8 blocks at half res), and an edge error
// (|error| weighted by the reference's Sobel gradient magnitude, in 8-bit code values).
//
// Never touches the live engine: it uses its OWN engine instance on its own queues (utility QoS), only while a run is
// collecting; all engine objects are released when the run ends. Results go to the app log as lines starting with
// "BENCH"; the 3 worst interpolated samples are saved as JPEG triptychs (real | generated | |diff|×4) to the bench folder beside it.
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

final class FrameGenBenchmark {
    struct Config {
        var samples: Int
        var engine: FrameGenerator.Engine
        var highPerformance: Bool
        var strictness: Float
        var scale: Double            // generator.scale — only used by the Apple low-latency engine
        var frameGenActive: Bool
    }

    // MARK: Tunables
    private let phaseTolerance = 0.15     // |d01 − total/2| ≤ 15 % of total/2
    private let maxGap = 0.25             // s, F0 → F2 (bigger = pause / dropped signal)
    private let minSpacing = 0.20         // s between samples (keeps GPU load low, spreads samples over scenes)
    private let staticPSNR = 48.0         // repeat-baseline PSNR above this = nothing moved → skip (would inflate scores)
    private let timeout = 180.0           // s, finish with what we have
    private let stallTimeout = 6.0        // s without any frame → stop
    private let worstToSave = 3

    // MARK: Queues / flags
    private let ingest = DispatchQueue(label: "flux.bench.ingest", qos: .utility)
    private let work = DispatchQueue(label: "flux.bench.work", qos: .utility)
    private let flagLock = NSLock()
    private var _collecting = false
    /// Cheap check for the capture hook (any thread).
    var isCollecting: Bool { flagLock.lock(); defer { flagLock.unlock() }; return _collecting }
    private func setCollecting(_ v: Bool) { flagLock.lock(); _collecting = v; flagLock.unlock() }

    // MARK: Ingest-queue state
    private struct Frame { let pb: CVPixelBuffer; let t: Double }
    private struct Job { let fm1: Frame?; let f0: Frame; let f1: Frame; let f2: Frame }
    private struct Row {
        var interp: BenchScore; var blend: BenchScore; var hold: BenchScore
        var extrap: BenchScore?; var extrapHold: BenchScore?
        var genMs: Double; var gpuMs: Double; var extrapMs: Double; var phase: Double
    }
    private struct Worst { var psnr: Double; var ssim: Double; var index: Int; var real: CVPixelBuffer; var gen: CVPixelBuffer }
    private struct Sample { var row: Row; var real: CVPixelBuffer; var gen: CVPixelBuffer; var extrapError: String? }
    private enum Outcome { case sample(Sample), skipped, failed(String) }

    private var running = false
    private var runID = 0
    private var cfg = Config(samples: 0, engine: .metal, highPerformance: false, strictness: 1.6, scale: 0.5, frameGenActive: false)
    private var window: [Frame] = []
    private var lastSig: [UInt8] = []
    private var workBusy = false
    private var lastSampleT = -1.0
    private var startedAt = 0.0
    private var lastFrameAt = 0.0
    private var rows: [Row] = []
    private var worst: [Worst] = []
    private var skipUneven = 0, skipGap = 0, skipStatic = 0, skipDup = 0, failures = 0
    private var extrapNote = ""
    private var frameSize = ""

    // MARK: Work-queue state (engines are created per run and released afterwards)
    private var device: MTLDevice?
    private var metal: MetalInterpolator?
    private var fx: MetalFXEngine?
    private var flow: VTOpticalFlowEngine?
    private var hq: VTRateConversionEngine?
    private var appleLL: BenchAppleLL?
    private var metrics: BenchMetrics?
    private var conformPool: CVPixelBufferPool?
    private var conformKey = ""
    private var transfer: VTPixelTransferSession?

    private static let noPost: PostSettings = { var p = PostSettings(); p.deband = false; return p }()

    static func name(_ e: FrameGenerator.Engine) -> String {
        switch e {
        case .metal: return "GPU"
        case .apple: return "Apple-LL"
        case .metalFX: return "MetalFX"
        case .appleFlow: return "Apple-flow"
        case .appleHQ: return "Apple-HQ"
        default: return "engine\(e.rawValue)"
        }
    }

    // MARK: Public API

    /// Start a run (samples ≤ 0 cancels a running one). Call from the pipeline queue with a snapshot of its settings.
    func start(_ c: Config) {
        ingest.async {
            if c.samples <= 0 {
                if self.running { self.finish("cancelled") } else { vlog("BENCH nothing to cancel") }
                return
            }
            if self.running {
                vlog("BENCH already running (\(self.rows.count)/\(self.cfg.samples)) — bench=0 cancels")
                return
            }
            guard c.frameGenActive else {
                vlog("BENCH not started: frame generation is off (or failed) — turn it on (e.g. framegen=2), then bench=\(c.samples)")
                return
            }
            var conf = c
            conf.samples = min(2000, max(5, c.samples))
            self.cfg = conf
            self.runID += 1
            let run = self.runID
            self.resetRunState()
            self.running = true
            self.work.async {
                let err = self.setupEngines(conf)
                self.ingest.async {
                    guard self.running, self.runID == run else { return }
                    if let err {
                        vlog("BENCH failed to start: \(err)")
                        self.running = false
                        self.work.async { self.releaseEngines() }
                        return
                    }
                    let now = CFAbsoluteTimeGetCurrent()
                    self.startedAt = now
                    self.lastFrameAt = now
                    self.setCollecting(true)
                    let extrap = FrameGenerator.predicts(conf.engine) ? "on" : "n/a"
                    vlog("BENCH start n=\(conf.samples) engine=\(Self.name(conf.engine))\(conf.highPerformance ? " max" : "") strict=\(conf.strictness) extrap=\(extrap) — collecting unique triplets (F1 within ±\(Int(self.phaseTolerance * 100))% of the middle)")
                    self.scheduleWatchdog(run)
                }
            }
        }
    }

    func cancel() { ingest.async { self.finish("cancelled") } }

    /// Hook: every captured frame that survived the pipeline's repeat filter (pipeline queue). Retains `pb` only
    /// while it sits in the 4-frame window or is being measured; nothing is written into it.
    func offer(_ pb: CVPixelBuffer, pts: CMTime) {
        guard isCollecting, pts.isNumeric else { return }
        let t = pts.seconds
        ingest.async { self.ingestFrame(Frame(pb: pb, t: t)) }
    }

    // MARK: Ingest

    private func resetRunState() {
        window = []; lastSig = []; workBusy = false; lastSampleT = -1
        rows = []; worst = []
        skipUneven = 0; skipGap = 0; skipStatic = 0; skipDup = 0; failures = 0
        extrapNote = ""; frameSize = ""
    }

    private func ingestFrame(_ f: Frame) {
        guard running else { return }
        lastFrameAt = CFAbsoluteTimeGetCurrent()
        if frameSize.isEmpty { frameSize = "\(CVPixelBufferGetWidth(f.pb))x\(CVPixelBufferGetHeight(f.pb))" }

        // Own repeat filter too (the pipeline's can be switched off with repeats=0).
        let sig = Self.signature(f.pb)
        if !sig.isEmpty, sig.count == lastSig.count, Self.isRepeat(sig, lastSig) { skipDup += 1; return }
        lastSig = sig

        if let last = window.last, f.t <= last.t || f.t - last.t > maxGap { window.removeAll() }
        window.append(f)
        if window.count > 4 { window.removeFirst(window.count - 4) }

        guard window.count >= 3, !workBusy, f.t - lastSampleT >= minSpacing else { return }
        let n = window.count
        let f0 = window[n - 3], f1 = window[n - 2], f2 = window[n - 1]
        let fm1: Frame? = n >= 4 ? window[n - 4] : nil
        let total = f2.t - f0.t, d01 = f1.t - f0.t
        guard total > 0.004, total < maxGap else { skipGap += 1; return }
        let half = total / 2
        guard abs(d01 - half) <= phaseTolerance * half else { skipUneven += 1; return }

        workBusy = true
        lastSampleT = f.t
        let run = runID, conf = cfg
        let job = Job(fm1: fm1, f0: f0, f1: f1, f2: f2)
        work.async {
            let outcome = self.measure(job, conf)
            self.ingest.async { self.record(outcome, run: run) }
        }
    }

    private func record(_ o: Outcome, run: Int) {
        guard run == runID else { return }
        workBusy = false
        guard running else { return }
        switch o {
        case .skipped:
            skipStatic += 1
        case .failed(let e):
            failures += 1
            if failures == 1 || failures % 20 == 0 { vlog("BENCH sample failed (\(failures)): \(e)") }
            if failures >= 30 && rows.isEmpty { finish("stopped: every sample fails (\(e))") }
        case .sample(let s):
            rows.append(s.row)
            if let e = s.extrapError, extrapNote.isEmpty { extrapNote = e; vlog("BENCH extrapolation failed: \(e)") }
            let k = rows.count
            if worst.count < worstToSave || s.row.interp.psnr < (worst.last?.psnr ?? .infinity) {
                worst.append(Worst(psnr: s.row.interp.psnr, ssim: s.row.interp.ssim, index: k, real: s.real, gen: s.gen))
                worst.sort { $0.psnr < $1.psnr }
                if worst.count > worstToSave { worst.removeLast(worst.count - worstToSave) }
            }
            if k <= 3 {
                let r = s.row
                var line = "BENCH sample \(k): interp \(num2(r.interp.psnr)) dB / \(num3(r.interp.ssim)) | blend \(num2(r.blend.psnr)) | repeat \(num2(r.hold.psnr))"
                if let e = r.extrap, let h = r.extrapHold { line += " | extrap \(num2(e.psnr)) vs hold \(num2(h.psnr))" }
                line += " | phase \(num3(r.phase)) gen \(num1(r.genMs)) ms"
                vlog(line)
            } else if k % 20 == 0 && k < cfg.samples {
                let m = { (v: [Double]) -> String in self.num1(v.reduce(0, +) / Double(max(1, v.count))) }
                vlog("BENCH \(k)/\(cfg.samples) running mean: interp \(m(rows.map { $0.interp.psnr })) dB, blend \(m(rows.map { $0.blend.psnr })), repeat \(m(rows.map { $0.hold.psnr })) | skipped uneven=\(skipUneven) static=\(skipStatic) dup=\(skipDup)")
            }
            if k >= cfg.samples { finish("done") }
        }
    }

    private func scheduleWatchdog(_ run: Int) {
        ingest.asyncAfter(deadline: .now() + 2) {
            guard self.running, self.runID == run else { return }
            let now = CFAbsoluteTimeGetCurrent()
            if now - self.lastFrameAt > self.stallTimeout {
                self.finish("stopped: no frames for \(Int(self.stallTimeout)) s (clean view, paused or no signal?)")
                return
            }
            if now - self.startedAt > self.timeout {
                self.finish("timed out after \(Int(self.timeout)) s (few usable triplets — static scene or uneven pacing?)")
                return
            }
            self.scheduleWatchdog(run)
        }
    }

    // MARK: Summary

    private func finish(_ why: String) {
        guard running else { return }
        running = false
        setCollecting(false)
        window.removeAll()
        lastSig = []
        let c = cfg
        let rs = rows
        let worstNow = worst
        rows = []; worst = []
        let secs = CFAbsoluteTimeGetCurrent() - startedAt
        let skips = "skipped uneven=\(skipUneven) gap=\(skipGap) static=\(skipStatic) dup=\(skipDup) failed=\(failures)"
        let eng = "\(Self.name(c.engine))\(c.highPerformance ? " max" : "") strict=\(num1(Double(c.strictness)))"

        if rs.isEmpty {
            vlog("BENCH \(why == "done" ? "done" : why) n=0 engine=\(eng) — no usable samples | \(skips)")
        } else {
            let ip = Agg(rs.map { $0.interp.psnr }), isim = Agg(rs.map { $0.interp.ssim }), ie = Agg(rs.map { $0.interp.edge })
            let bp = Agg(rs.map { $0.blend.psnr }), bs = Agg(rs.map { $0.blend.ssim }), be = Agg(rs.map { $0.blend.edge })
            let hp = Agg(rs.map { $0.hold.psnr }), hs = Agg(rs.map { $0.hold.ssim }), he = Agg(rs.map { $0.hold.edge })
            let wins = Double(rs.filter { $0.interp.psnr > $0.blend.psnr }.count) / Double(rs.count) * 100
            let gm = Agg(rs.map { $0.genMs })
            let gpuVals = rs.map { $0.gpuMs }.filter { $0 > 0 }
            let phaseErr = Agg(rs.map { abs($0.phase - 0.5) })

            var s = "BENCH \(why == "done" ? "done" : "partial (\(why))") n=\(rs.count)/\(c.samples) engine=\(eng) \(frameSize)"
            s += " interp PSNR \(num1(ip.mean)) (med \(num1(ip.median)), p5 \(num1(ip.p5))) SSIM \(num3(isim.mean)) (p5 \(num3(isim.p5))) edge \(num1(ie.mean)) (p95 \(num1(ie.p95)))"
            s += " | blend PSNR \(num1(bp.mean)) (p5 \(num1(bp.p5))) SSIM \(num3(bs.mean)) edge \(num1(be.mean))"
            s += " | repeat PSNR \(num1(hp.mean)) SSIM \(num3(hs.mean)) edge \(num1(he.mean))"
            s += " | gain \(signed(ip.mean - bp.mean)) dB vs blend (beats it \(Int(wins.rounded()))%), \(signed(ip.mean - hp.mean)) dB vs repeat"
            let ex = rs.compactMap { r -> (BenchScore, BenchScore)? in
                guard let e = r.extrap, let h = r.extrapHold else { return nil }
                return (e, h)
            }
            if !ex.isEmpty {
                let ep = Agg(ex.map { $0.0.psnr }), es = Agg(ex.map { $0.0.ssim }), ee = Agg(ex.map { $0.0.edge })
                let xp = Agg(ex.map { $0.1.psnr })
                let em = Agg(rs.filter { $0.extrap != nil }.map { $0.extrapMs })
                s += " | extrap PSNR \(num1(ep.mean)) (p5 \(num1(ep.p5))) SSIM \(num3(es.mean)) (p5 \(num3(es.p5))) edge \(num1(ee.mean)) vs hold \(num1(xp.mean)) (\(signed(ep.mean - xp.mean)) dB, n=\(ex.count), \(num1(em.mean)) ms)"
            } else if !FrameGenerator.predicts(c.engine) {
                s += " | extrap n/a (\(Self.name(c.engine)) can't predict ahead; Low lag/Ultra only use the GPU and Apple-flow engines)"
            } else {
                s += " | extrap failed (\(extrapNote.isEmpty ? "no result" : extrapNote))"
            }
            s += " | gen \(num1(gm.mean)) ms (med \(num1(gm.median)), p95 \(num1(gm.p95)))"
            if !gpuVals.isEmpty { s += " gpu \(num1(Agg(gpuVals).mean)) ms" }
            s += " | \(skips) | phase err \(num3(phaseErr.mean)) | \(Int(secs.rounded())) s"
            vlog(s)
        }

        let saveDir = Log.url.deletingLastPathComponent().appendingPathComponent("bench", isDirectory: true)
        let engName = Self.name(c.engine)
        work.async {
            if !worstNow.isEmpty { self.saveTriptychs(worstNow, dir: saveDir, engine: engName) }
            self.releaseEngines()
        }
    }

    // MARK: Work queue — engines

    private func setupEngines(_ c: Config) -> String? {
        releaseEngines()
        guard let dev = MTLCreateSystemDefaultDevice() else { return "no Metal device" }
        device = dev
        switch c.engine {
        case .metal:
            metal = MetalInterpolator()
            if metal == nil { return "GPU engine failed to start" }
        case .metalFX:
            metal = MetalInterpolator()              // MetalFX gets its motion vectors from the GPU engine
            if metal == nil { return "GPU engine (motion for MetalFX) failed to start" }
            fx = MetalFXEngine(device: dev)
            if fx == nil { return "MetalFX frame interpolation isn't available on this Mac" }
        case .appleFlow:
            flow = VTOpticalFlowEngine(device: dev)
            if flow == nil { return "Apple optical flow isn't available on this Mac" }
            flow?.strictness = c.strictness
        case .appleHQ:
            hq = VTRateConversionEngine()
            if hq == nil { return "Apple frame-rate conversion isn't available on this Mac" }
        case .apple:
            let ll = BenchAppleLL()
            ll.scale = c.scale
            appleLL = ll
        default:
            return "unknown engine \(c.engine.rawValue)"
        }
        metal?.highPerformance = c.highPerformance
        metal?.strictness = c.strictness
        metrics = BenchMetrics(device: dev)
        if metrics == nil { return "metric shaders failed to compile" }
        return nil
    }

    private func releaseEngines() {
        metal = nil; fx = nil; flow = nil; hq = nil; appleLL = nil; metrics = nil
        conformPool = nil; conformKey = ""; transfer = nil; device = nil
    }

    /// Midpoint between `prev` and `next` with the configured engine. Returns the frame and GPU ms (−1 = unknown).
    private func interpolate(_ prev: CVPixelBuffer, _ next: CVPixelBuffer, gap: Double, _ c: Config) throws -> (CVPixelBuffer, Double) {
        func first(_ a: [CVPixelBuffer]) throws -> CVPixelBuffer {
            guard let f = a.first else { throw FrameGenError.processing("engine returned no frame") }
            return f
        }
        switch c.engine {
        case .metal:
            guard let m = metal else { throw FrameGenError.setup("GPU engine missing") }
            m.reset()                                 // independent samples: no pyramid / temporal-prior carry-over
            let r = try m.generate(previous: prev, current: next, phases: [0.5], extrapolate: false,
                                   post: Self.noPost, includeCurrent: false)
            return (try first(r.frames), m.lastGPUms)
        case .metalFX:
            guard let e = fx, let m = metal else { throw FrameGenError.setup("MetalFX engine missing") }
            e.reset(); m.reset()
            e.deltaTime = Float(gap)
            e.hudMask = nil
            let frames = try e.generate(previous: prev, current: next, phases: [0.5], extrapolate: false,
                                        flowProvider: { p, cur, cb in try m.encodeMotion(previous: p, current: cur, into: cb) })
            return (try first(frames), e.lastGPUms)
        case .appleFlow:
            guard let e = flow else { throw FrameGenError.setup("Apple-flow engine missing") }
            e.reset()
            return (try first(e.generate(previous: prev, current: next, phases: [0.5], extrapolate: false)), e.lastGPUms)
        case .appleHQ:
            guard let e = hq else { throw FrameGenError.setup("Apple-HQ engine missing") }
            e.reset()
            return (try first(e.generate(previous: prev, current: next, phases: [0.5], extrapolate: false)), -1)
        case .apple:
            guard let e = appleLL else { throw FrameGenError.setup("Apple-LL engine missing") }
            return (try e.interpolate(previous: prev, current: next), -1)
        default:
            throw FrameGenError.unsupported("engine \(c.engine.rawValue)")
        }
    }

    /// Predict F2 from F0 → F1 (one full gap ahead). nil = the engine can't extrapolate.
    private func extrapolate(_ j: Job, _ c: Config) throws -> CVPixelBuffer? {
        let d01 = j.f1.t - j.f0.t, d12 = j.f2.t - j.f1.t
        guard d01 > 0.004 else { throw FrameGenError.processing("bad gap") }
        let phase = Float(1 + d12 / d01)
        switch c.engine {
        case .metal:
            guard let m = metal else { return nil }
            m.reset()
            // Warm the temporal prior with the preceding pair, as the live Low-lag path would have it.
            if let fm1 = j.fm1, j.f0.t - fm1.t > 0.004, j.f0.t - fm1.t < maxGap {
                _ = try? m.generate(previous: fm1.pb, current: j.f0.pb, phases: [1.5], extrapolate: true,
                                    post: Self.noPost, includeCurrent: false)
            }
            let r = try m.generate(previous: j.f0.pb, current: j.f1.pb, phases: [phase], extrapolate: true,
                                   post: Self.noPost, includeCurrent: false)
            guard let f = r.frames.first else { throw FrameGenError.processing("no predicted frame") }
            return f
        case .appleFlow:
            guard let e = flow else { return nil }
            e.reset()
            guard let f = try e.generate(previous: j.f0.pb, current: j.f1.pb, phases: [phase], extrapolate: true).first else {
                throw FrameGenError.processing("no predicted frame")
            }
            return f
        default:
            return nil
        }
    }

    /// Bring an engine's output to the reference's pixel format and size (only copies when they differ).
    private func conform(_ pb: CVPixelBuffer, like ref: CVPixelBuffer) throws -> CVPixelBuffer {
        let w = CVPixelBufferGetWidth(ref), h = CVPixelBufferGetHeight(ref), fmt = CVPixelBufferGetPixelFormatType(ref)
        if CVPixelBufferGetWidth(pb) == w && CVPixelBufferGetHeight(pb) == h && CVPixelBufferGetPixelFormatType(pb) == fmt { return pb }
        let k = "\(w)x\(h)x\(fmt)"
        if conformPool == nil || conformKey != k {
            conformPool = try EngineSupport.makePool(width: w, height: h, format: fmt, minimum: 4)
            conformKey = k
        }
        guard let pool = conformPool else { throw FrameGenError.setup("no conform pool") }
        return try EngineSupport.transferCopy(pb, pool: pool, transfer: &transfer)
    }

    private func measure(_ j: Job, _ c: Config) -> Outcome {
        guard let metrics else { return .failed("metrics not ready") }
        do {
            let gap = j.f2.t - j.f0.t
            let t0 = CFAbsoluteTimeGetCurrent()
            let (raw, gpu) = try interpolate(j.f0.pb, j.f2.pb, gap: gap, c)
            let genMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000
            let gen = try conform(raw, like: j.f1.pb)
            let s = try metrics.evaluate(reference: j.f1.pb, [
                BenchCandidate(a: gen, b: nil, w: 0),                // engine
                BenchCandidate(a: j.f0.pb, b: j.f2.pb, w: 0.5),      // 50/50 blend
                BenchCandidate(a: j.f0.pb, b: nil, w: 0),            // repeat F0
            ])
            if s[2].psnr >= staticPSNR { return .skipped }
            var row = Row(interp: s[0], blend: s[1], hold: s[2], extrap: nil, extrapHold: nil,
                          genMs: genMs, gpuMs: gpu, extrapMs: 0, phase: (j.f1.t - j.f0.t) / gap)
            var extrapError: String? = nil
            if FrameGenerator.predicts(c.engine) {
                do {
                    let t1 = CFAbsoluteTimeGetCurrent()
                    if let praw = try extrapolate(j, c) {
                        row.extrapMs = (CFAbsoluteTimeGetCurrent() - t1) * 1000
                        let pred = try conform(praw, like: j.f2.pb)
                        let e = try metrics.evaluate(reference: j.f2.pb, [
                            BenchCandidate(a: pred, b: nil, w: 0),       // prediction
                            BenchCandidate(a: j.f1.pb, b: nil, w: 0),    // hold F1 (no prediction)
                        ])
                        row.extrap = e[0]
                        row.extrapHold = e[1]
                    }
                } catch {
                    extrapError = "\(error)"
                }
            }
            return .sample(Sample(row: row, real: j.f1.pb, gen: gen, extrapError: extrapError))
        } catch {
            return .failed("\(error)")
        }
    }

    // MARK: Work queue — worst-sample triptychs

    private func saveTriptychs(_ list: [Worst], dir: URL, engine: String) {
        do { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) } catch {
            vlog("BENCH can't create \(dir.path): \(error)"); return
        }
        let ctx = CIContext()
        let df = DateFormatter(); df.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = df.string(from: Date())
        var saved: [String] = []
        for (k, w) in list.enumerated() {
            let name = "\(stamp)_\(engine)_worst\(k + 1)_sample\(w.index)_psnr\(String(format: "%.1f", w.psnr)).jpg"
            let url = dir.appendingPathComponent(name)
            if Self.writeTriptych(real: w.real, gen: w.gen, to: url, ctx: ctx) { saved.append(name) }
        }
        vlog(saved.isEmpty ? "BENCH worst-sample images: none saved" : "BENCH worst samples saved to the bench folder beside it: \(saved.joined(separator: ", "))")
    }

    /// real | generated | |difference| × 4, at half size.
    private static func writeTriptych(real: CVPixelBuffer, gen: CVPixelBuffer, to url: URL, ctx: CIContext) -> Bool {
        let r = CIImage(cvPixelBuffer: real), g = CIImage(cvPixelBuffer: gen)
        let w = r.extent.width
        guard let dF = CIFilter(name: "CIDifferenceBlendMode") else { return false }
        dF.setValue(g, forKey: kCIInputImageKey)
        dF.setValue(r, forKey: kCIInputBackgroundImageKey)
        guard let diff = dF.outputImage, let mF = CIFilter(name: "CIColorMatrix") else { return false }
        mF.setValue(diff, forKey: kCIInputImageKey)
        mF.setValue(CIVector(x: 4, y: 0, z: 0, w: 0), forKey: "inputRVector")
        mF.setValue(CIVector(x: 0, y: 4, z: 0, w: 0), forKey: "inputGVector")
        mF.setValue(CIVector(x: 0, y: 0, z: 4, w: 0), forKey: "inputBVector")
        mF.setValue(CIVector(x: 0, y: 0, z: 0, w: 1), forKey: "inputAVector")
        mF.setValue(CIVector(x: 0, y: 0, z: 0, w: 0), forKey: "inputBiasVector")
        guard let amp = mF.outputImage?.cropped(to: r.extent) else { return false }
        let strip = amp.transformed(by: CGAffineTransform(translationX: 2 * w, y: 0))
            .composited(over: g.transformed(by: CGAffineTransform(translationX: w, y: 0)))
            .composited(over: r)
        let half = strip.transformed(by: CGAffineTransform(scaleX: 0.5, y: 0.5))
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB) else { return false }
        let q = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        guard let data = ctx.jpegRepresentation(of: half, colorSpace: cs, options: [q: 0.85]) else { return false }
        return (try? data.write(to: url)) != nil
    }

    // MARK: Repeat detection (same idea as the pipeline's: 128×72 luma samples)

    private static func signature(_ pb: CVPixelBuffer) -> [UInt8] {
        guard CVPixelBufferLockBaseAddress(pb, .readOnly) == kCVReturnSuccess else { return [] }
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let planar = CVPixelBufferIsPlanar(pb)
        guard let base = planar ? CVPixelBufferGetBaseAddressOfPlane(pb, 0) : CVPixelBufferGetBaseAddress(pb) else { return [] }
        let w = planar ? CVPixelBufferGetWidthOfPlane(pb, 0) : CVPixelBufferGetWidth(pb)
        let h = planar ? CVPixelBufferGetHeightOfPlane(pb, 0) : CVPixelBufferGetHeight(pb)
        let bpr = planar ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0) : CVPixelBufferGetBytesPerRow(pb)
        let f = CVPixelBufferGetPixelFormatType(pb)
        let bpp = (f == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) ? 2 : 1
        guard w >= 256, h >= 144 else { return [] }
        let p = base.assumingMemoryBound(to: UInt8.self)
        var out = [UInt8](repeating: 0, count: 128 * 72)
        for j in 0..<72 {
            let row = ((j * 2 + 1) * h / 144) * bpr
            for i in 0..<128 {
                let x = (i * 2 + 1) * w / 256
                out[j * 128 + i] = p[row + x * bpp + (bpp - 1)]     // 10-bit: high byte (little endian)
            }
        }
        return out
    }

    private static func isRepeat(_ a: [UInt8], _ b: [UInt8]) -> Bool {
        var changed = 0
        for i in 0..<a.count where abs(Int(a[i]) - Int(b[i])) > 3 {
            changed += 1
            if changed > 2 { return false }
        }
        return true
    }

    // MARK: Formatting

    private func num1(_ v: Double) -> String { String(format: "%.1f", v) }
    private func num2(_ v: Double) -> String { String(format: "%.2f", v) }
    private func num3(_ v: Double) -> String { String(format: "%.3f", v) }
    private func signed(_ v: Double) -> String { String(format: "%+.1f", v) }
}

// MARK: - Statistics

private struct Agg {
    var mean = Double.nan, median = Double.nan, p5 = Double.nan, p95 = Double.nan
    init(_ v: [Double]) {
        let s = v.filter { $0.isFinite }.sorted()
        guard !s.isEmpty else { return }
        mean = s.reduce(0, +) / Double(s.count)
        func q(_ x: Double) -> Double { s[min(s.count - 1, max(0, Int((Double(s.count - 1) * x).rounded())))] }
        median = q(0.5); p5 = q(0.05); p95 = q(0.95)
    }
}

// MARK: - GPU metrics

fileprivate struct BenchScore {
    var psnr: Double      // dB on luma (peak = 1.0 = 255 code values), capped at 60
    var ssim: Double      // mean of 8×8-block SSIM at half resolution
    var edge: Double      // gradient-weighted mean |error|, 8-bit code values (lower = better)
}

fileprivate struct BenchCandidate {
    var a: CVPixelBuffer
    var b: CVPixelBuffer?   // when set, the candidate is mix(a, b, w)
    var w: Float
}

/// Half-res luma, then one thread per 8×8 block: SSE, block SSIM, Σ g·|e| and Σ g (g = Sobel magnitude of the
/// reference). The CPU sums ~8k blocks per candidate.
fileprivate final class BenchMetrics {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var cache: CVMetalTextureCache?
    private var psDown: MTLComputePipelineState?
    private var psScore: MTLComputePipelineState?
    private var halves: [MTLTexture] = []
    private var halfW = 0, halfH = 0
    private var outBuf: MTLBuffer?

    private struct ScoreParams { var w: Float; var bw: UInt32; var bh: UInt32; var pad: UInt32 }

    init?(device: MTLDevice) {
        guard let q = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = q
        do {
            let lib = try device.makeLibrary(source: Self.source, options: nil)
            guard let d = lib.makeFunction(name: "benchDown"), let s = lib.makeFunction(name: "benchScore") else { return nil }
            psDown = try device.makeComputePipelineState(function: d)
            psScore = try device.makeComputePipelineState(function: s)
        } catch {
            vlog("BENCH metric shaders failed: \(error)")
            return nil
        }
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
    }

    private func lumaTexture(_ pb: CVPixelBuffer, _ keep: inout [CVMetalTexture]) throws -> MTLTexture {
        guard let cache else { throw FrameGenError.setup("no texture cache") }
        let f = CVPixelBufferGetPixelFormatType(pb)
        let fmt: MTLPixelFormat
        if f == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
            fmt = .r8Unorm
        } else if f == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange {
            fmt = .r16Unorm
        } else {
            throw FrameGenError.unsupported("bench: pixel format \(f)")
        }
        return try EngineSupport.texture(pb, plane: 0, format: fmt, cache: cache, keep: &keep)
    }

    func evaluate(reference: CVPixelBuffer, _ cands: [BenchCandidate]) throws -> [BenchScore] {
        guard let psDown, let psScore, !cands.isEmpty else { throw FrameGenError.setup("bench metrics not ready") }
        let w = CVPixelBufferGetWidth(reference), h = CVPixelBufferGetHeight(reference)
        let hw = w / 2, hh = h / 2
        let bw = hw / 8, bh = hh / 8
        guard bw > 0, bh > 0 else { throw FrameGenError.unsupported("bench: frame too small") }

        // Unique source buffers (reference first); everything must match the reference size.
        var srcs: [CVPixelBuffer] = [reference]
        func slot(_ pb: CVPixelBuffer) throws -> Int {
            guard CVPixelBufferGetWidth(pb) == w, CVPixelBufferGetHeight(pb) == h else {
                throw FrameGenError.processing("bench: size mismatch \(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb)) vs \(w)x\(h)")
            }
            if let i = srcs.firstIndex(where: { $0 === pb }) { return i }
            srcs.append(pb)
            return srcs.count - 1
        }
        var plan: [(a: Int, b: Int, w: Float)] = []
        for c in cands {
            let ia = try slot(c.a)
            let ib = try c.b.map { try slot($0) } ?? ia
            plan.append((ia, ib, c.b == nil ? 0 : c.w))
        }

        // Scratch: half-res r32Float textures (reused) + per-block output buffer.
        if halfW != hw || halfH != hh { halves = []; halfW = hw; halfH = hh }
        while halves.count < srcs.count {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: hw, height: hh, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            guard let t = device.makeTexture(descriptor: d) else { throw FrameGenError.setup("bench: texture") }
            halves.append(t)
        }
        let blockStride = bw * bh * MemoryLayout<SIMD4<Float>>.stride
        let need = blockStride * cands.count
        if outBuf == nil || outBuf!.length < need { outBuf = device.makeBuffer(length: need, options: .storageModeShared) }
        guard let out = outBuf else { throw FrameGenError.setup("bench: buffer") }

        // All textures first, so nothing can throw while an encoder is open.
        var keep: [CVMetalTexture] = []
        let lumas = try srcs.map { try lumaTexture($0, &keep) }
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw FrameGenError.setup("bench: command buffer")
        }
        enc.setComputePipelineState(psDown)
        for (i, t) in lumas.enumerated() {
            enc.setTexture(t, index: 0)
            enc.setTexture(halves[i], index: 1)
            EngineSupport.dispatch(enc, psDown, width: hw, height: hh)
        }
        enc.setComputePipelineState(psScore)       // serial encoder: the score passes see the finished downsamples
        for (k, p) in plan.enumerated() {
            var sp = ScoreParams(w: p.w, bw: UInt32(bw), bh: UInt32(bh), pad: 0)
            enc.setTexture(halves[0], index: 0)
            enc.setTexture(halves[p.a], index: 1)
            enc.setTexture(halves[p.b], index: 2)
            enc.setBuffer(out, offset: k * blockStride, index: 0)
            enc.setBytes(&sp, length: MemoryLayout<ScoreParams>.stride, index: 1)
            EngineSupport.dispatch(enc, psScore, width: bw, height: bh)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        _ = keep
        if let e = cb.error { throw FrameGenError.processing("bench GPU: \(e.localizedDescription)") }

        let nBlocks = bw * bh
        let ptr = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: nBlocks * cands.count)
        var scores: [BenchScore] = []
        for k in 0..<cands.count {
            var sse = 0.0, ssim = 0.0, ge = 0.0, gs = 0.0
            let base = k * nBlocks
            for i in 0..<nBlocks {
                let v = ptr[base + i]
                sse += Double(v.x); ssim += Double(v.y); ge += Double(v.z); gs += Double(v.w)
            }
            let mse = sse / Double(nBlocks * 64)
            let psnr = mse < 1e-6 ? 60.0 : min(60.0, 10 * log10(1.0 / mse))
            scores.append(BenchScore(psnr: psnr, ssim: ssim / Double(nBlocks), edge: gs > 1e-9 ? ge / gs * 255.0 : 0))
        }
        return scores
    }

    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void benchDown(texture2d<float, access::read> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        uint2 m = uint2(src.get_width() - 1, src.get_height() - 1);
        uint2 p = gid * 2;
        float s = src.read(min(p, m)).r + src.read(min(p + uint2(1, 0), m)).r
                + src.read(min(p + uint2(0, 1), m)).r + src.read(min(p + uint2(1, 1), m)).r;
        dst.write(float4(s * 0.25, 0.0, 0.0, 1.0), gid);
    }

    struct ScoreParams { float w; uint bw; uint bh; uint pad; };

    static inline float lumaAt(texture2d<float, access::read> t, int2 p, int2 m) {
        return t.read(uint2(clamp(p, int2(0), m))).r;
    }

    // One thread per 8x8 block of the half-res images. out = (sse, blockSSIM, sum g*|e|, sum g)
    kernel void benchScore(texture2d<float, access::read> ref [[texture(0)]],
                           texture2d<float, access::read> candA [[texture(1)]],
                           texture2d<float, access::read> candB [[texture(2)]],
                           device float4 *out [[buffer(0)]],
                           constant ScoreParams &P [[buffer(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= P.bw || gid.y >= P.bh) return;
        int2 m = int2(int(ref.get_width()) - 1, int(ref.get_height()) - 1);
        int2 o = int2(gid) * 8;
        float sse = 0.0, sr = 0.0, sx = 0.0, srr = 0.0, sxx = 0.0, srx = 0.0, ge = 0.0, gs = 0.0;
        for (int y = 0; y < 8; y++) {
            for (int x = 0; x < 8; x++) {
                int2 p = o + int2(x, y);
                float r = lumaAt(ref, p, m);
                float v = mix(candA.read(uint2(p)).r, candB.read(uint2(p)).r, P.w);
                float e = v - r;
                sse += e * e;
                sr += r; sx += v; srr += r * r; sxx += v * v; srx += r * v;
                float tl = lumaAt(ref, p + int2(-1, -1), m), tc = lumaAt(ref, p + int2(0, -1), m), tr = lumaAt(ref, p + int2(1, -1), m);
                float ml = lumaAt(ref, p + int2(-1, 0), m),                                          mr = lumaAt(ref, p + int2(1, 0), m);
                float bl = lumaAt(ref, p + int2(-1, 1), m),  bc = lumaAt(ref, p + int2(0, 1), m),  br = lumaAt(ref, p + int2(1, 1), m);
                float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
                float gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
                float g = sqrt(gx * gx + gy * gy);
                ge += g * abs(e);
                gs += g;
            }
        }
        const float n = 64.0;
        const float C1 = 0.0001;      // (0.01 * L)^2, L = 1
        const float C2 = 0.0009;      // (0.03 * L)^2
        float mr_ = sr / n, mx = sx / n;
        float vr = max(srr / n - mr_ * mr_, 0.0), vx = max(sxx / n - mx * mx, 0.0);
        float cov = srx / n - mr_ * mx;
        float ssim = ((2.0 * mr_ * mx + C1) * (2.0 * cov + C2)) / ((mr_ * mr_ + mx * mx + C1) * (vr + vx + C2));
        out[gid.y * P.bw + gid.x] = float4(sse, ssim, ge, gs);
    }
    """
}

// MARK: - Apple low-latency frame interpolation (own session, same setup as FrameGenerator's private one)

fileprivate final class BenchAppleLL {
    var scale: Double = 0.5
    private var processor: VTFrameProcessor?
    private var key = ""
    private var srcPool: CVPixelBufferPool?
    private var dstPool: CVPixelBufferPool?
    private var fullPool: CVPixelBufferPool?
    private var transfer: VTPixelTransferSession?

    deinit { processor?.endSession() }

    func interpolate(previous: CVPixelBuffer, current: CVPixelBuffer) throws -> CVPixelBuffer {
        guard VTLowLatencyFrameInterpolationConfiguration.isSupported else {
            throw FrameGenError.unsupported("Apple low-latency frame interpolation")
        }
        let fullW = CVPixelBufferGetWidth(current), fullH = CVPixelBufferGetHeight(current)
        let sc = min(1.0, max(0.25, scale))
        let w = sc < 1 ? (Int(Double(fullW) * sc) / 16) * 16 : fullW
        let h = sc < 1 ? (Int(Double(fullH) * sc) / 2) * 2 : fullH
        let scaled = (w != fullW || h != fullH)
        let k = "\(w)x\(h)x\(CVPixelBufferGetPixelFormatType(current))"
        if k != key || processor == nil {
            processor?.endSession(); processor = nil
            guard let cfg = VTLowLatencyFrameInterpolationConfiguration(frameWidth: w, frameHeight: h, numberOfInterpolatedFrames: 1) else {
                throw FrameGenError.unsupported("\(w)×\(h)")
            }
            let p = VTFrameProcessor()
            do { try p.startSession(configuration: cfg) } catch { throw FrameGenError.setup(error.localizedDescription) }
            processor = p
            dstPool = try EngineSupport.makePool(cfg.destinationPixelBufferAttributes, width: w, height: h, minimum: 4)
            srcPool = scaled ? try EngineSupport.makePool(cfg.sourcePixelBufferAttributes, width: w, height: h, minimum: 4) : nil
            fullPool = scaled ? try EngineSupport.makePool(width: fullW, height: fullH, format: CVPixelBufferGetPixelFormatType(current), minimum: 4) : nil
            key = k
        }
        guard let p = processor, let dst = dstPool else { throw FrameGenError.setup("no Apple-LL session") }
        var src = current, prv = previous
        if scaled {
            guard let sp = srcPool else { throw FrameGenError.setup("no scale pool") }
            src = try EngineSupport.transferCopy(current, pool: sp, transfer: &transfer)
            prv = try EngineSupport.transferCopy(previous, pool: sp, transfer: &transfer)
        }
        guard let s = VTFrameProcessorFrame(buffer: src, presentationTimeStamp: CMTime(value: 2, timescale: 2)),
              let pf = VTFrameProcessorFrame(buffer: prv, presentationTimeStamp: .zero) else {
            throw FrameGenError.processing("bad source frame")
        }
        let outBuf = try EngineSupport.buffer(from: dst)
        guard let d = VTFrameProcessorFrame(buffer: outBuf, presentationTimeStamp: CMTime(value: 1, timescale: 2)) else {
            throw FrameGenError.processing("bad destination frame")
        }
        guard let params = VTLowLatencyFrameInterpolationParameters(sourceFrame: s, previousFrame: pf,
                                                                    interpolationPhase: [0.5], destinationFrames: [d]) else {
            throw FrameGenError.processing("bad parameters")
        }
        try EngineSupport.vtProcess(p, params)
        guard scaled, let fp = fullPool else { return outBuf }
        return try EngineSupport.transferCopy(outBuf, pool: fp, transfer: &transfer)
    }
}
