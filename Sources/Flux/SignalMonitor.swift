import Foundation
import CoreMedia
import CoreVideo

// Watches what the capture card delivers. Confined to the pipeline queue.
//
//  • format, size and colour tags of the incoming buffers, read before copyOut
//  • a guess for HDR10 that arrives without PQ tags (UVC 1.5's colour descriptor has no code for ST 2084)
//  • a one-off tip when there's no picture (HDCP on a PS5, or the cable in the wrong port)
//  • the gaps between unique frames while probing for a 120 Hz signal

final class SignalMonitor {
    // Latest raw-buffer facts
    private(set) var format: OSType = 0
    private(set) var width = 0, height = 0
    private(set) var tags = ColorDetect.Tags()
    private(set) var suspectHDR = false
    private(set) var lastFrameAt: Double = 0
    private(set) var black = false

    var consoleProfile = 0                 // 0 auto, 1 Xbox, 2 PS5 (set by the pipeline)
    var deviceAttached = false

    private var frameCount = 0
    private var formatKey = ""

    // Picture statistics (every `sampleEvery`th frame) for the black and HDR heuristics
    private let sampleEvery = 8
    private struct Sample { var t: Double; var p995: Int; var p50: Int; var chroma: Double; var black: Bool }
    private var samples: [Sample] = []
    private var lumaScratch = [UInt8](repeating: 0, count: 32 * 18)
    private var blackSince: Double = 0
    private var hdrCandidateSince: Double = 0
    private var hdrClearSince: Double = 0

    // No-picture tip
    private(set) var hadPicture = false
    private var attachedAt: Double = 0
    private var tipShown = false

    // 120 Hz probe
    struct RateProbe {
        var phase = 0                       // 0 idle, 1 settling, 2 measuring, 3 finished
        var until: Double = 0
        var gaps: [Int] = []
        var lastUnique: Double = -1
        var key = ""
        var attempts = 0
        var lastFinished: Double = 0
        var verdict = ""                    // "120", "60", "inconclusive"
    }
    var rate = RateProbe()

    // MARK: Per frame

    /// Call for every video buffer straight from the capture card (clean and processed modes).
    /// Returns true when something the colour decision depends on changed (format, tags, HDR heuristic).
    func observe(_ pb: CVPixelBuffer, pts: CMTime, now: Double) -> Bool {
        lastFrameAt = now
        frameCount &+= 1
        var changed = false
        let f = CVPixelBufferGetPixelFormatType(pb)
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let key = "\(f)-\(w)-\(h)"
        if key != formatKey {
            formatKey = key; format = f; width = w; height = h
            samples.removeAll(keepingCapacity: true)
            hdrCandidateSince = 0; hdrClearSince = 0
            changed = true
            vlog("signal: buffers \(fccString(f)) \(w)x\(h)")
        }
        // Tags are cheap but not free (dictionary copy): check on format change and every 30 frames.
        if changed || frameCount % 30 == 0 {
            let t = ColorDetect.tags(of: pb)
            if t != tags {
                tags = t; changed = true
                vlog("signal: colour tags transfer=\(t.transferName) matrix=\(t.matrixName) primaries=\(t.primariesName)")
            }
        }
        if frameCount % sampleEvery == 0, let s = sample(pb, now: now) {
            samples.append(s)
            while let first = samples.first, now - first.t > 5 { samples.removeFirst() }
            _ = updateBlack(s, now: now)          // black state is read by tick()
            if updateHDRHeuristic(now: now) { changed = true }
        }
        return changed
    }

    /// Unique (non-repeat) frame timestamps, for the 120 Hz probe.
    func noteUnique(_ pts: CMTime) {
        guard rate.phase == 2 else { return }
        let t = pts.seconds
        guard t.isFinite else { return }
        if rate.lastUnique >= 0 {
            let g = Int(((t - rate.lastUnique) * 120).rounded())
            if g >= 1 && g <= 8 { rate.gaps.append(g) }
        }
        rate.lastUnique = t
    }

    // MARK: Sampling

    /// 32×18 luma grid + mean chroma deviation, in 8-bit codes. nil for formats we can't read cheaply (v210).
    private func sample(_ pb: CVPixelBuffer, now: Double) -> Sample? {
        let f = CVPixelBufferGetPixelFormatType(pb)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let planar = CVPixelBufferIsPlanar(pb)
        var lumaStep = 1, lumaOff = 0, cStep = 2, cOffB = 0, cOffR = 1
        let sixteen = ColorDetect.is16Bit(f)
        if f == fcc("v210") { return nil }
        if planar {
            guard CVPixelBufferGetPlaneCount(pb) >= 2 else { return nil }
            if sixteen { lumaStep = 2; lumaOff = 1; cStep = 4; cOffB = 1; cOffR = 3 }
        } else if f == fcc("2vuy") {          // Cb Y0 Cr Y1
            lumaStep = 2; lumaOff = 1; cStep = 4; cOffB = 0; cOffR = 2
        } else if f == fcc("yuvs") || f == fcc("yuvf") {   // Y0 Cb Y1 Cr
            lumaStep = 2; lumaOff = 0; cStep = 4; cOffB = 1; cOffR = 3
        } else if f == fcc("BGRA") {
            lumaStep = 4; lumaOff = 1; cStep = 0       // green ≈ luma, no chroma statistic
        } else { return nil }

        guard let yBase = planar ? CVPixelBufferGetBaseAddressOfPlane(pb, 0) : CVPixelBufferGetBaseAddress(pb) else { return nil }
        let yw = planar ? CVPixelBufferGetWidthOfPlane(pb, 0) : CVPixelBufferGetWidth(pb)
        let yh = planar ? CVPixelBufferGetHeightOfPlane(pb, 0) : CVPixelBufferGetHeight(pb)
        let yStride = planar ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0) : CVPixelBufferGetBytesPerRow(pb)
        guard yw > 32, yh > 18, yStride > 0 else { return nil }
        let yp = yBase.assumingMemoryBound(to: UInt8.self)
        let yLimit = yStride * yh
        var hist = [Int](repeating: 0, count: 256)
        var n = 0
        for gy in 0..<18 {
            let row = ((gy * yh) / 18 + yh / 36) * yStride
            for gx in 0..<32 {
                let k = row + ((gx * yw) / 32 + yw / 64) * lumaStep + lumaOff
                guard k < yLimit else { continue }
                let v = yp[k]
                lumaScratch[n] = v; n += 1
                hist[Int(v)] += 1
            }
        }
        guard n > 0 else { return nil }
        func pct(_ q: Double) -> Int {
            let target = Int(Double(n) * q); var acc = 0
            for i in 0..<256 { acc += hist[i]; if acc > target { return i } }
            return 255
        }
        var chroma = 0.0, cn = 0
        if cStep > 0 {
            let cBase = planar ? CVPixelBufferGetBaseAddressOfPlane(pb, 1) : CVPixelBufferGetBaseAddress(pb)
            let cw = planar ? CVPixelBufferGetWidthOfPlane(pb, 1) : CVPixelBufferGetWidth(pb) / 2
            let ch = planar ? CVPixelBufferGetHeightOfPlane(pb, 1) : CVPixelBufferGetHeight(pb)
            let cStride = planar ? CVPixelBufferGetBytesPerRowOfPlane(pb, 1) : CVPixelBufferGetBytesPerRow(pb)
            if let cBase, cw > 16, ch > 9 {
                let cp = cBase.assumingMemoryBound(to: UInt8.self)
                let cLimit = cStride * ch
                for gy in 0..<9 {
                    let row = ((gy * ch) / 9 + ch / 18) * cStride
                    for gx in 0..<16 {
                        let k = row + ((gx * cw) / 16 + cw / 32) * cStep
                        guard k + cOffR < cLimit else { continue }
                        chroma += abs(Double(cp[k + cOffB]) - 128) + abs(Double(cp[k + cOffR]) - 128)
                        cn += 1
                    }
                }
            }
        }
        let cAvg = cn > 0 ? chroma / Double(cn * 2) : 0
        let full = ColorDetect.isFullRange(f)
        let blackCode = full ? 0 : 16
        let p995 = pct(0.995), p50 = pct(0.5)
        let isBlack = p995 <= blackCode + 6 && cAvg < 3
        return Sample(t: now, p995: p995, p50: p50, chroma: cAvg, black: isBlack)
    }

    private func updateBlack(_ s: Sample, now: Double) -> Bool {
        if s.black {
            if blackSince == 0 { blackSince = now }
        } else {
            blackSince = 0
            if !hadPicture { hadPicture = true; vlog("signal: first real picture") }
        }
        let b = blackSince > 0 && now - blackSince > 2
        if b != black { black = b; return true }
        return false
    }

    /// PQ data shown as BT.709: dim, flat and desaturated — highlights stop around code 180–200 (≈1000 nits in PQ)
    /// and SDR-white UI sits near code 145 (203 nits). Real SDR content reaches 225+ regularly.
    private func updateHDRHeuristic(now: Double) -> Bool {
        let old = suspectHDR
        let full = ColorDetect.isFullRange(format)
        let ceilCode = full ? 215 : 200, sdrWhite = full ? 245 : 225
        let recent = samples.filter { now - $0.t <= 4 && !$0.black }
        if let last = samples.last, !last.black, last.p995 >= sdrWhite {
            if hdrClearSince == 0 { hdrClearSince = now }
        } else { hdrClearSince = 0 }
        if suspectHDR {
            if hdrClearSince > 0 && now - hdrClearSince > 1.0 { suspectHDR = false }
        } else if recent.count >= 20 {
            let maxTop = recent.map(\.p995).max() ?? 255
            let mids = recent.map(\.p50).sorted()
            let mid = mids[mids.count / 2]
            let chroma = recent.map(\.chroma).reduce(0, +) / Double(recent.count)
            let looks = maxTop <= ceilCode && mid >= (full ? 25 : 40) && maxTop - mid >= 12 && chroma < 14
            if looks { if hdrCandidateSince == 0 { hdrCandidateSince = now } } else { hdrCandidateSince = 0 }
            if hdrCandidateSince > 0 && now - hdrCandidateSince > 4 { suspectHDR = true }
        }
        if suspectHDR != old {
            hdrCandidateSince = 0
            vlog("signal: HDR heuristic → \(suspectHDR ? "looks like PQ (untagged HDR10)" : "SDR")")
            return true
        }
        return false
    }

    // MARK: Device / session events

    func deviceSelected(now: Double) {
        deviceAttached = true
        attachedAt = now
        hadPicture = false
        blackSince = 0; black = false
        samples.removeAll(keepingCapacity: true)
        formatKey = ""
        rate = RateProbe()
    }

    /// 0.5 s tick from publishStats. Returns a one-off tip for state.statusMessage, or nil.
    func tick(now: Double, framesThisTick: Int) -> String? {
        guard deviceAttached, !tipShown, !hadPicture, attachedAt > 0, now - attachedAt > 6 else { return nil }
        let noFrames = framesThisTick == 0 && now - max(lastFrameAt, attachedAt) > 3
        let stuckBlack = black && framesThisTick > 0
        guard noFrames || stuckBlack else { return nil }
        tipShown = true
        vlog("signal: no picture (\(noFrames ? "no frames for > 3 s" : "uniformly black for > 2 s")) → tip")
        if consoleProfile == 1 {
            return "No picture from the capture card. Check that the console is on and the HDMI cable is in the card's IN port."
        }
        return "No picture from the capture card. On PS5, turn off Enable HDCP in Settings › System › HDMI. Also check that the HDMI cable is in the card's IN port."
    }

    // MARK: 120 Hz probe

    func probeBegin(now: Double, key: String) {
        rate.phase = 1; rate.until = now + 1.0; rate.gaps = []; rate.lastUnique = -1
        rate.key = key; rate.attempts += 1
    }
    /// Advances the probe; returns the verdict when it finishes ("120", "60" or "inconclusive").
    func probeTick(now: Double) -> String? {
        if rate.phase == 1 && now >= rate.until { rate.phase = 2; rate.until = now + 2.5; rate.gaps = []; rate.lastUnique = -1 }
        guard rate.phase == 2, now >= rate.until else { return nil }
        rate.phase = 3; rate.lastFinished = now
        let g = rate.gaps
        let odd = g.filter { $0 % 2 == 1 }.count
        rate.verdict = g.count < 20 ? "inconclusive" : (odd * 5 > g.count ? "120" : "60")
        let hist = Dictionary(grouping: g, by: { $0 }).mapValues(\.count).sorted { $0.key < $1.key }.map { "\($0.key):\($0.value)" }.joined(separator: " ")
        vlog("signal: 120 Hz probe gaps [\(hist)] odd \(odd)/\(g.count) → \(rate.verdict)")
        return rate.verdict
    }

    // MARK: Text

    func statsLine(_ d: ColorDecision, fps: Double) -> String {
        let full = d.dataIsFull(format)
        return String(format: "hdr %@ range %@ fmt %@ %dx%d@%.0f out %@ src %@ tags %@/%@%@",
                      d.transfer.label, full ? "full" : "limited", fccString(format), width, height, fps,
                      d.output.label, d.source, tags.transfer?.label ?? "-", tags.matrix?.label ?? "-",
                      suspectHDR ? " pqGuess" : "")
    }

    /// "PS5 · 1440p120 · HDR10" for the UI.
    func signalInfo(_ d: ColorDecision, fps: Double) -> String {
        guard width > 0, fps >= 1 else { return "" }
        let console = consoleProfile == 2 ? "PS5" : consoleProfile == 1 ? "Xbox" : "Console"
        let rates: [Double] = [24, 25, 30, 50, 60, 100, 120, 144, 240]
        let r = rates.min(by: { abs($0 - fps) < abs($1 - fps) }) ?? fps
        let res = height == 2160 ? "4K" : "\(height)p"
        var hdr: String
        switch d.transfer {
        case .pq: hdr = "HDR10"
        case .hlg: hdr = "HLG"
        case .sdr: hdr = "SDR"
        }
        if d.transfer != .sdr {
            if d.source == "heuristic" { hdr += " (auto)" } else if d.source == "forced" { hdr += " (manual)" }
            hdr += d.output == .edr ? " · shown in HDR" : " · converted to SDR"
        } else if suspectHDR && d.source != "off" {
            hdr = "SDR (may be HDR)"
        }
        return "\(console) · \(res)\(Int(r)) · \(hdr)"
    }
}
