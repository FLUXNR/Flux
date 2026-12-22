import Foundation
import CoreMedia
import CoreVideo
import Metal

// Colour handling. ColorDetect reads what a buffer says about itself (range from the pixel format, colour space from
// the attachments), ColorPolicy combines that with the settings and the screen into one ColorDecision, ColorMSL holds the
// shared shader code, and ColorStage prepares HDR frames for the display layer.

enum HDRTransfer: Int { case sdr = 0, pq = 1, hlg = 2
    var label: String { ["SDR", "PQ", "HLG"][rawValue] }
}
enum ColorMatrix: Int { case bt601 = 0, bt709 = 1, bt2020 = 2
    var label: String { ["601", "709", "2020"][rawValue] }
}
/// What frames are turned into for the screen.
enum HDROutput: Int { case sdr = 0, edr = 1, toneMap = 2
    var label: String { ["sdr", "edr", "tonemap"][rawValue] }
}

/// Four-char-code helpers (string literals avoid depending on newer kCVPixelFormatType_* constant names).
@inline(__always) func fcc(_ s: String) -> OSType {
    var r: OSType = 0
    for u in s.utf8.prefix(4) { r = (r << 8) | OSType(u) }
    return r
}
func fccString(_ t: OSType) -> String {
    let bytes = [24, 16, 8, 0].map { UInt8((t >> $0) & 0xff) }
    if bytes.allSatisfy({ $0 >= 32 && $0 < 127 }) { return String(bytes.map { Character(UnicodeScalar($0)) }) }
    return String(t)            // e.g. 32 (kCVPixelFormatType_32ARGB) has no printable code
}

enum ColorDetect {
    static let biPlanar8: Set<OSType> = [fcc("420v"), fcc("420f"), fcc("422v"), fcc("422f"), fcc("444v"), fcc("444f")]
    static let biPlanar16: Set<OSType> = [fcc("x420"), fcc("xf20"), fcc("x422"), fcc("xf22"), fcc("x444"), fcc("xf44")]
    static let fullRange: Set<OSType> = [fcc("420f"), fcc("422f"), fcc("444f"), fcc("xf20"), fcc("xf22"), fcc("xf44"),
                                         fcc("f420"), fcc("yuvf")]

    static func isFullRange(_ f: OSType) -> Bool { fullRange.contains(f) }
    /// Two-plane Y + interleaved CbCr formats the Metal shaders read directly (any chroma subsampling).
    static func isBiPlanar(_ f: OSType) -> Bool { biPlanar8.contains(f) || biPlanar16.contains(f) }
    /// Samples stored in 16 bits (10-bit data in the MSBs).
    static func is16Bit(_ f: OSType) -> Bool { biPlanar16.contains(f) || f == fcc("v210") }
    /// 4:2:0 bi-planar (what ColorStage's tone-map kernel accepts).
    static func is420(_ f: OSType) -> Bool { [fcc("420v"), fcc("420f"), fcc("x420"), fcc("xf20")].contains(f) }

    struct Tags: Equatable {
        var transfer: HDRTransfer?      // nil = attachment missing / unknown value
        var matrix: ColorMatrix?
        var primaries2020: Bool?
        var transferName = "-", matrixName = "-", primariesName = "-"
    }

    static func tags(transfer t: String?, matrix m: String?, primaries p: String?) -> Tags {
        var r = Tags()
        if let t {
            r.transferName = t
            if t == (kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String) { r.transfer = .pq }
            else if t == (kCVImageBufferTransferFunction_ITU_R_2100_HLG as String) { r.transfer = .hlg }
            else { r.transfer = .sdr }              // 709 / sRGB / 2.2 / linear …: SDR as far as we are concerned
        }
        if let m {
            r.matrixName = m
            if m == (kCVImageBufferYCbCrMatrix_ITU_R_2020 as String) { r.matrix = .bt2020 }
            else if m == (kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String) || m == (kCVImageBufferYCbCrMatrix_SMPTE_240M_1995 as String) { r.matrix = .bt601 }
            else if m == (kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String) { r.matrix = .bt709 }
        }
        if let p {
            r.primariesName = p
            r.primaries2020 = p == (kCVImageBufferColorPrimaries_ITU_R_2020 as String)
        }
        return r
    }

    /// Colour attachments of a capture buffer. Read them before copyOut, which re-tags its copy as BT.709.
    static func tags(of pb: CVPixelBuffer) -> Tags {
        guard let cf = CVBufferCopyAttachments(pb, .shouldPropagate) else { return Tags() }
        let d = cf as NSDictionary
        return tags(transfer: d[kCVImageBufferTransferFunctionKey as String] as? String,
                    matrix: d[kCVImageBufferYCbCrMatrixKey as String] as? String,
                    primaries: d[kCVImageBufferColorPrimariesKey as String] as? String)
    }

    /// Same, from a device format / sample buffer format description (format extensions).
    static func tags(of fd: CMFormatDescription) -> Tags {
        func ext(_ k: CFString) -> String? { CMFormatDescriptionGetExtension(fd, extensionKey: k) as? String }
        return tags(transfer: ext(kCMFormatDescriptionExtension_TransferFunction),
                    matrix: ext(kCMFormatDescriptionExtension_YCbCrMatrix),
                    primaries: ext(kCMFormatDescriptionExtension_ColorPrimaries))
    }
}

/// Everything the renderers need to decode and show the signal. Produced by ColorPolicy on the pipeline queue.
struct ColorDecision: Equatable {
    var transfer: HDRTransfer = .sdr        // how the source data is encoded (after overrides / heuristic)
    var matrix: ColorMatrix = .bt709
    var output: HDROutput = .sdr
    var rangeOverride = 0                   // 0 auto (pixel format), 1 limited, 2 full
    var source = "tags"                     // tags | heuristic | forced | off
    var srcPeakNits: Float = 1000           // assumed mastering peak of HDR game output
    var refWhiteNits: Float = 203           // BT.2408 HDR reference white → SDR 100 %
    /// HDR processing is active (EDR tagging or tone mapping).
    var hdr: Bool { transfer != .sdr && output != .sdr }

    /// Range of the data in a buffer whose own pixel format is `f` (override wins for raw capture buffers).
    func dataIsFull(_ f: OSType) -> Bool { rangeOverride == 0 ? ColorDetect.isFullRange(f) : rangeOverride == 2 }

    /// Nominal black / white (luma, 0…1 of 8-bit codes) of capture data in pixel format `f`. Feeds the post pass's
    /// levels so Limited/Full overrides convert correctly in frame-gen modes (post maps black..white → lo..hi).
    func nominalLevels(_ f: OSType) -> (black: Float, white: Float) {
        dataIsFull(f) ? (0, 1) : (16.0 / 255.0, 235.0 / 255.0)
    }
    /// Clamp limits (8-bit codes) for auto levels. Full-range data may legitimately reach 0 / 255.
    func levelLimits(_ f: OSType) -> (blackMin: Double, blackMax: Double, whiteMin: Double, whiteMax: Double) {
        dataIsFull(f) ? (0, 48, 196, 255) : (16, 60, 205, 235)
    }
}

/// User settings → decision. Pure value type, owned by the pipeline queue.
struct ColorPolicy {
    var console = 0          // 0 auto, 1 Xbox, 2 PS5
    var hdrMode = 0          // 0 auto, 1 HDR on XDR (EDR), 2 tone-map to SDR, 3 off (treat as SDR)
    var colorRange = 0       // 0 auto, 1 limited, 2 full
    var srcPeakNits: Float = 1000

    /// `suspectHDR` is SignalMonitor's guess for PQ signals that arrive untagged or wrongly tagged.
    func resolve(tags: ColorDetect.Tags, suspectHDR: Bool, edrAvailable: Bool) -> ColorDecision {
        var d = ColorDecision()
        d.rangeOverride = colorRange
        d.srcPeakNits = srcPeakNits
        let tagged = tags.transfer
        if hdrMode == 3 {
            d.transfer = .sdr; d.source = "off"
        } else if let t = tagged, t != .sdr {
            d.transfer = t; d.source = "tags"
        } else if hdrMode == 1 || hdrMode == 2 {
            // An explicit HDR choice wins over the tags: macOS UVC can't carry a PQ tag (the UVC 1.5 colour descriptor has no
            // ST 2084 code), so capture cards like the Elgato 4K S report BT.709 even for HDR10.
            d.transfer = .pq; d.source = "forced"
        } else if suspectHDR && console == 2 {
            d.transfer = .pq; d.source = "heuristic"
        } else {
            d.transfer = .sdr; d.source = "tags"
        }
        if d.transfer != .sdr {
            d.matrix = (tagged != nil && tagged != .sdr) ? (tags.matrix ?? .bt2020) : .bt2020
            switch hdrMode {
            case 2: d.output = .toneMap
            default: d.output = edrAvailable ? .edr : .toneMap
            }
        } else {
            d.matrix = tags.matrix ?? .bt709
            d.output = .sdr
        }
        return d
    }
}

/// Uniform block shared by the colour shaders (all Float: Swift and MSL layouts match, 16 × 4 bytes).
struct ColorUniforms {
    var yOff: Float = 16.0 / 255.0, yScale: Float = 255.0 / 219.0
    var cOff: Float = 128.0 / 255.0, cScale: Float = 255.0 / 224.0
    var matrix: Float = 1            // 0 601, 1 709, 2 2020
    var transfer: Float = 0          // 0 SDR, 1 PQ, 2 HLG
    var mode: Float = 0              // 0 SDR, 1 HDR passthrough (EDR layer), 2 tone-map → SDR
    var srcPeak: Float = 1000        // nits
    var refWhite: Float = 203        // nits that become SDR 100 %
    var sat: Float = 1
    var outYOff: Float = 4096.0 / 65535.0, outYScale: Float = 56064.0 / 65535.0     // x420 video range out
    var outCOff: Float = 32768.0 / 65535.0, outCScale: Float = 57344.0 / 65535.0
    var pad0: Float = 0, pad1: Float = 0

    /// Input normalisation for a buffer: exact code values for 8-bit vs MSB-aligned 10-bit storage.
    mutating func setInput(full: Bool, sixteenBit: Bool) {
        if sixteenBit {
            if full { yOff = 0; yScale = 65535.0 / 65472.0; cOff = 32768.0 / 65535.0; cScale = 65535.0 / 65472.0 }
            else { yOff = 4096.0 / 65535.0; yScale = 65535.0 / 56064.0; cOff = 32768.0 / 65535.0; cScale = 65535.0 / 57344.0 }
        } else {
            if full { yOff = 0; yScale = 1; cOff = 128.0 / 255.0; cScale = 1 }
            else { yOff = 16.0 / 255.0; yScale = 255.0 / 219.0; cOff = 128.0 / 255.0; cScale = 255.0 / 224.0 }
        }
    }
    mutating func setDecision(_ d: ColorDecision) {
        matrix = Float(d.matrix.rawValue)
        transfer = Float(d.transfer.rawValue)
        mode = d.transfer == .sdr ? 0 : Float(d.output.rawValue)      // .sdr → 0, .edr → 1, .toneMap → 2
        srcPeak = d.srcPeakNits
        refWhite = d.refWhiteNits
    }
}

enum ColorMSL {
    /// Struct + functions. Prefixed ff_ so they can't clash with the host shader's names.
    static let common = """
    struct ColorUniforms { float yOff; float yScale; float cOff; float cScale;
                           float matrix; float transfer; float mode; float srcPeak;
                           float refWhite; float sat; float outYOff; float outYScale;
                           float outCOff; float outCScale; float pad0; float pad1; };

    // Normalised Y' (0..1) and Cb/Cr (-0.5..0.5) → R'G'B' for BT.601 / BT.709 / BT.2020 non-constant luminance.
    inline float3 ff_ycc2rgb(float y, float2 c, int m) {
        float3 k = m == 2 ? float3(1.4746, 0.164553, 0.571353)      // 2020: Kr .2627 Kb .0593
                 : m == 0 ? float3(1.402, 0.344136, 0.714136)        // 601
                 :          float3(1.5748, 0.187324, 0.468124);      // 709
        float kb = m == 2 ? 1.8814 : m == 0 ? 1.772 : 1.8556;
        return float3(y + k.x * c.y, y - k.y * c.x - k.z * c.y, y + kb * c.x);
    }
    inline float ff_pq_to_nits1(float e) {
        float p = pow(max(e, 0.0), 1.0 / 78.84375);
        return 10000.0 * pow(max(p - 0.8359375, 0.0) / max(18.8515625 - 18.6875 * p, 1e-6), 1.0 / 0.1593017578125);
    }
    inline float3 ff_pq_to_nits(float3 e) { return float3(ff_pq_to_nits1(e.r), ff_pq_to_nits1(e.g), ff_pq_to_nits1(e.b)); }
    inline float ff_nits_to_pq(float n) {
        float y = pow(clamp(n / 10000.0, 0.0, 1.0), 0.1593017578125);
        return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
    }
    // HLG: inverse OETF, then the BT.2100 OOTF for a 1000-nit display (system gamma 1.2).
    inline float3 ff_hlg_to_nits(float3 e, float peak) {
        e = clamp(e, 0.0, 1.0);
        float3 s = select((exp((e - 0.55991073) / 0.17883277) + 0.28466892) / 12.0, e * e / 3.0, e <= 0.5);
        float ys = dot(s, float3(0.2627, 0.6780, 0.0593));
        return peak * pow(max(ys, 1e-6), 0.2) * s;
    }
    // BT.2390 EETF (Hermite knee) in the PQ domain, source black = 0.
    inline float ff_bt2390(float e, float srcMax, float dstMax) {
        float maxL = dstMax / max(srcMax, 1e-4);
        if (maxL >= 1.0) return e;
        float e1 = clamp(e / srcMax, 0.0, 1.0);
        float ks = 1.5 * maxL - 0.5;
        float e2 = e1;
        if (e1 > ks) {
            float t = (e1 - ks) / max(1.0 - ks, 1e-4);
            float t2 = t * t, t3 = t2 * t;
            e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks + (t3 - 2.0 * t2 + t) * (1.0 - ks) + (-2.0 * t3 + 3.0 * t2) * maxL;
        }
        return min(e2, maxL) * srcMax;
    }
    // Linear BT.2020 light in nits → display-referred BT.709 R'G'B' (gamma 2.4, like an SDR game signal).
    // Tone map on maxRGB (hue-preserving), then a soft gamut map toward luminance instead of per-channel clipping.
    inline float3 ff_tonemap_sdr(float3 nits, float srcPeak, float refWhite) {
        float m = max(max(nits.r, nits.g), nits.b);
        if (m > 1e-3) {
            float e = ff_nits_to_pq(m);
            float t = ff_bt2390(e, ff_nits_to_pq(srcPeak), ff_nits_to_pq(refWhite));
            nits *= ff_pq_to_nits1(t) / m;
        }
        float3 l = max(nits, float3(0.0)) / refWhite;
        float3 r = float3(dot(l, float3( 1.6605, -0.5876, -0.0728)),
                          dot(l, float3(-0.1246,  1.1329, -0.0083)),
                          dot(l, float3(-0.0182, -0.1006,  1.1187)));
        float lum = dot(r, float3(0.2126, 0.7152, 0.0722));
        float mn = min(min(r.r, r.g), r.b);
        if (mn < 0.0) { r = lum + (r - lum) * (lum / max(lum - mn, 1e-5)); }
        float mx = max(max(r.r, r.g), r.b);
        if (mx > 1.0) { r = lum + (r - lum) * ((1.0 - min(lum, 1.0)) / max(mx - lum, 1e-5)); }   // desaturate, don't clip hue
        return pow(clamp(r, 0.0, 1.0), float3(1.0 / 2.4));
    }
    // Raw samples → R'G'B' ready for the chosen output (mode 0: SDR as decoded, 1: HDR passthrough, 2: tone-mapped).
    inline float3 ff_decode(float yRaw, float2 cRaw, constant ColorUniforms& U) {
        float y = (yRaw - U.yOff) * U.yScale;
        float2 c = (cRaw - U.cOff) * U.cScale;
        float3 rgb = ff_ycc2rgb(y, c, int(U.matrix));
        if (U.mode < 1.5) return clamp(rgb, 0.0, 1.0);            // SDR, or PQ/HLG code values for an EDR layer
        float3 nits = U.transfer > 1.5 ? ff_hlg_to_nits(rgb, 1000.0) : ff_pq_to_nits(clamp(rgb, 0.0, 1.0));
        return ff_tonemap_sdr(nits, U.srcPeak, U.refWhite);
    }
    """

    /// ColorStage kernel: one thread per chroma sample of 4:2:0 input → 10-bit 4:2:0 BT.709 SDR (x420).
    static let toneMapKernel = """
    #include <metal_stdlib>
    using namespace metal;
    \(ColorMSL.common)
    kernel void ffToneMap420(texture2d<float, access::read>  sy [[texture(0)]],
                             texture2d<float, access::read>  sc [[texture(1)]],
                             texture2d<float, access::write> dy [[texture(2)]],
                             texture2d<float, access::write> dc [[texture(3)]],
                             constant ColorUniforms& U [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dc.get_width() || gid.y >= dc.get_height()) return;
        const float2 cRaw = sc.read(gid).rg;
        const uint W = sy.get_width(), H = sy.get_height();
        float3 acc = float3(0.0);
        float n = 0.0;
        for (uint j = 0u; j < 2u; j++) {
            for (uint i = 0u; i < 2u; i++) {
                const uint2 p = gid * 2u + uint2(i, j);
                if (p.x >= W || p.y >= H) continue;
                const float3 rgb = ff_decode(sy.read(p).r, cRaw, U);
                const float yo = dot(rgb, float3(0.2126, 0.7152, 0.0722));
                dy.write(float4(U.outYOff + yo * U.outYScale, 0.0, 0.0, 1.0), p);
                acc += rgb; n += 1.0;
            }
        }
        const float3 a = acc / max(n, 1.0);
        const float ya = dot(a, float3(0.2126, 0.7152, 0.0722));
        const float2 co = float2((a.b - ya) / 1.8556, (a.r - ya) / 1.5748) * U.sat;
        dc.write(float4(U.outCOff + co.x * U.outCScale, U.outCOff + co.y * U.outCScale, 0.0, 1.0), gid);
    }
    """
}

/// Runs in front of the AVSampleBufferDisplayLayer. Call only from the pipeline queue.
///  • SDR signal, or HDR off: untouched.
///  • HDR + EDR: re-tags the buffer BT.2020 PQ/HLG, because copyOut and MetalInterpolator tag every buffer BT.709.
///  • HDR + tone-map: one extra GPU pass to a 10-bit BT.709 buffer.
final class ColorStage {
    private let lock = NSLock()
    private var decision = ColorDecision()
    private var captureFormat: OSType = 0
    private var saturation: Float = 1
    private(set) var failures = 0

    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private var pso: MTLComputePipelineState?
    private var cache: CVMetalTextureCache?
    private var pool: CVPixelBufferPool?
    private var poolKey = ""
    private var compileTried = false

    init() {
        device = MTLCreateSystemDefaultDevice()
        queue = device?.makeCommandQueue()
        if let device { CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache) }
    }

    /// - captureFormat: pixel format of raw capture buffers (the range override applies to those only; post-pass
    ///   outputs have already been converted by the levels stage).
    func configure(_ d: ColorDecision, captureFormat f: OSType, saturation s: Float = 1) {
        lock.lock(); decision = d; captureFormat = f; saturation = s; lock.unlock()
    }

    var current: ColorDecision { lock.lock(); defer { lock.unlock() }; return decision }

    func process(_ pb: CVPixelBuffer) -> CVPixelBuffer {
        lock.lock(); let d = decision, capFmt = captureFormat, sat = saturation; lock.unlock()
        guard d.hdr else { return pb }
        switch d.output {
        case .edr:
            Self.tagHDR(pb, d.transfer, d.matrix)
            return pb
        case .toneMap:
            if let out = toneMap(pb, d, capFmt, sat) { return out }
            failures += 1
            return pb
        case .sdr:
            return pb
        }
    }

    static func tagHDR(_ pb: CVPixelBuffer, _ t: HDRTransfer, _ m: ColorMatrix) {
        let matrix: CFString = m == .bt709 ? kCVImageBufferYCbCrMatrix_ITU_R_709_2 : m == .bt601 ? kCVImageBufferYCbCrMatrix_ITU_R_601_4 : kCVImageBufferYCbCrMatrix_ITU_R_2020
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, matrix, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                              t == .hlg ? kCVImageBufferTransferFunction_ITU_R_2100_HLG : kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
                              .shouldPropagate)
    }

    private func buildIfNeeded() -> Bool {
        if pso != nil { return true }
        guard !compileTried, let device else { return false }
        compileTried = true
        do {
            let lib = try device.makeLibrary(source: ColorMSL.toneMapKernel, options: nil)
            guard let f = lib.makeFunction(name: "ffToneMap420") else { vlog("ColorStage: ffToneMap420 missing"); return false }
            pso = try device.makeComputePipelineState(function: f)
            return true
        } catch {
            vlog("ColorStage: tone-map shader failed to compile:\n\(error)")
            return false
        }
    }

    private func toneMap(_ src: CVPixelBuffer, _ d: ColorDecision, _ capFmt: OSType, _ sat: Float) -> CVPixelBuffer? {
        let fmt = CVPixelBufferGetPixelFormatType(src)
        guard ColorDetect.is420(fmt), buildIfNeeded(), let pso, let queue, let cache else { return nil }
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        let outFmt = fcc("x420")
        let key = "\(w)x\(h)"
        if pool == nil || key != poolKey {
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: outFmt,
                kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            var p: CVPixelBufferPool?
            CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 12] as CFDictionary,
                                    attrs as CFDictionary, &p)
            pool = p; poolKey = key
            CVMetalTextureCacheFlush(cache, 0)
        }
        guard let pool else { return nil }
        var outOpt: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outOpt) == kCVReturnSuccess, let out = outOpt else { return nil }
        MetalInterpolator.tagColor(out)

        let sixteen = ColorDetect.is16Bit(fmt)
        func tex(_ pb: CVPixelBuffer, _ plane: Int, _ pf: MTLPixelFormat) -> (MTLTexture, CVMetalTexture)? {
            var t: CVMetalTexture?
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, pf,
                                                      CVPixelBufferGetWidthOfPlane(pb, plane), CVPixelBufferGetHeightOfPlane(pb, plane), plane, &t)
            guard let t, let m = CVMetalTextureGetTexture(t) else { return nil }
            return (m, t)
        }
        guard let sy = tex(src, 0, sixteen ? .r16Unorm : .r8Unorm), let sc = tex(src, 1, sixteen ? .rg16Unorm : .rg8Unorm),
              let dy = tex(out, 0, .r16Unorm), let dc = tex(out, 1, .rg16Unorm),
              let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return nil }
        var u = ColorUniforms()
        // Range override only applies to raw capture buffers; post-pass output (10-bit) already went through levels.
        let full = fmt == capFmt ? d.dataIsFull(fmt) : ColorDetect.isFullRange(fmt)
        u.setInput(full: full, sixteenBit: sixteen)
        u.setDecision(d)
        u.mode = 2
        u.sat = sat
        enc.setComputePipelineState(pso)
        enc.setTexture(sy.0, index: 0); enc.setTexture(sc.0, index: 1)
        enc.setTexture(dy.0, index: 2); enc.setTexture(dc.0, index: 3)
        enc.setBytes(&u, length: MemoryLayout<ColorUniforms>.stride, index: 0)
        let tw = pso.threadExecutionWidth, th = max(1, pso.maxTotalThreadsPerThreadgroup / tw)
        let grid = MTLSize(width: dc.0.width, height: dc.0.height, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        withExtendedLifetime([sy.1, sc.1, dy.1, dc.1]) {}
        if let e = cb.error {
            if failures < 5 { vlog("ColorStage: tone-map GPU error \(e.localizedDescription)") }
            return nil
        }
        // Don't propagate attachments: `src` may carry HDR mastering metadata that must not end up on an SDR buffer.
        // `out` keeps the BT.709 tags set above.
        return out
    }
}
