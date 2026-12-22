import Foundation
import Metal
import CoreGraphics

/// HUD protection mask for frame generation.
///
/// HUD elements (text, icons, minimap frame, compass, health bars) sit at exactly the same screen position frame
/// after frame, while the 3D world behind them moves. Per pixel we keep a persistent EMA of
/// "unchanged between frames AND has edge detail AND the surroundings are moving". That rises fast (~0.2–0.3 s)
/// for new HUD, holds while the camera is still (so static world edges never get *added* then), and decays within
/// ~1–2 s once a pixel starts changing (HUD fades out / world moves through it). The result is thresholded,
/// dilated (whole widgets get covered) and feathered, then user/preset zones are OR-ed in.
///
/// Output `mask`: half-res r16Float, 1.0 = protect (renderer should show the real frame there, no warping).
/// Cost: roughly 30 texture taps/pixel for evidence + 26 for dilation + 25 for feathering ≈ <1 ms at 960×540.
final class HUDMask {
    // MARK: Public

    /// User / preset protect zones, normalized 0..1, origin top-left. Max 16 are used.
    var zones: [CGRect] = []
    /// Automatic temporal detection on/off (zones still apply when off).
    var autoDetect = true
    /// Dilation radius in mask pixels (half-res). 6 ≈ 12 px at 1080p.
    var dilateRadius: Int32 = 6
    /// The current mask (nil until the first encode). Use `currentMask` for binding — never nil.
    private(set) var mask: MTLTexture?
    var currentMask: MTLTexture { mask ?? zeroTexture }

    /// GTA 6 HUD at 1920×1080 (normalized, origin top-left): minimap bottom-left, compass/waypoint strip top centre,
    /// health/armour bars top-left. Slightly generous so feathering stays outside the widgets.
    static let gta6Zones: [CGRect] = [
        CGRect(x: 0.008, y: 0.745, width: 0.182, height: 0.230),   // minimap (+ its icons)
        CGRect(x: 0.330, y: 0.000, width: 0.340, height: 0.115),   // compass strip + waypoint distance
        CGRect(x: 0.000, y: 0.000, width: 0.125, height: 0.070),   // health / armour bars
    ]
    static let maxZones = 16

    init?(device: MTLDevice) {
        self.device = device
        do {
            let lib = try device.makeLibrary(source: Self.shaderSource, options: nil)
            func ps(_ n: String) throws -> MTLComputePipelineState {
                guard let f = lib.makeFunction(name: n) else { throw NSError(domain: "HUDMask", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing \(n)"]) }
                return try device.makeComputePipelineState(function: f)
            }
            psClear = try ps("hudClear")
            psEvidence = try ps("hudEvidence")
            psMaxH = try ps("hudMaxH")
            psMaxV = try ps("hudMaxV")
            psCompose = try ps("hudCompose")
        } catch {
            NSLog("HUDMask shader compile failed: \(error)")
            return nil
        }
        // 1×1 zero texture so callers can always bind something.
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let z = device.makeTexture(descriptor: d) else { return nil }
        var zero: UInt8 = 0
        z.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 1)
        zeroTexture = z
    }

    /// Forget everything learned (call on source/format change).
    func reset() { needsClear = true }

    /// Encode one update. Call ONCE per new input frame (the EMA assumes one step per real frame).
    /// - prevLumaHalf/curLumaHalf: half-res luma (r16Float, 0..1). flowHalf: half-res flow (rg16Float, half-res px).
    func encode(_ cb: MTLCommandBuffer, prevLumaHalf: MTLTexture, curLumaHalf: MTLTexture, flowHalf: MTLTexture) {
        let w = curLumaHalf.width, h = curLumaHalf.height
        if w != width || h != height { allocate(w, h) }
        guard let emaA, let emaB, let tmp, let dil, let mask, let enc = cb.makeComputeCommandEncoder() else { return }

        if needsClear {
            enc.setComputePipelineState(psClear)
            for t in [emaA, emaB, tmp, dil, mask] { enc.setTexture(t, index: 0); dispatch(enc, psClear, t) }
            needsClear = false
            useA = true
        }

        if autoDetect {
            let src = useA ? emaA : emaB
            let dst = useA ? emaB : emaA
            useA.toggle()

            var ev = EvParams(upRate: 0.30, downRate: 0.13, holdDecay: 0.0015, flatDecay: 0.02,
                              staticThresh: 0.012, changeThresh: 0.05, edgeLo: 0.035, edgeHi: 0.11,
                              surroundMin: 0.8, ringRadius: 24, ownMax: 0.75, pad: 0)
            enc.setComputePipelineState(psEvidence)
            enc.setTexture(prevLumaHalf, index: 0)
            enc.setTexture(curLumaHalf, index: 1)
            enc.setTexture(flowHalf, index: 2)
            enc.setTexture(src, index: 3)
            enc.setTexture(dst, index: 4)
            enc.setBytes(&ev, length: MemoryLayout<EvParams>.stride, index: 0)
            dispatch(enc, psEvidence, dst)

            var dp = DilParams(radius: dilateRadius, lo: 0.35, hi: 0.6, pad: 0)
            enc.setComputePipelineState(psMaxH)
            enc.setTexture(dst, index: 0); enc.setTexture(tmp, index: 1)
            enc.setBytes(&dp, length: MemoryLayout<DilParams>.stride, index: 0)
            dispatch(enc, psMaxH, tmp)
            enc.setComputePipelineState(psMaxV)
            enc.setTexture(tmp, index: 0); enc.setTexture(dil, index: 1)
            enc.setBytes(&dp, length: MemoryLayout<DilParams>.stride, index: 0)
            dispatch(enc, psMaxV, dil)
        }

        var zs: [SIMD4<Float>] = zones.prefix(Self.maxZones).map {
            SIMD4<Float>(Float(max(0, $0.minX)), Float(max(0, $0.minY)), Float(min(1, $0.maxX)), Float(min(1, $0.maxY)))
        }
        let count = Int32(zs.count)
        if zs.isEmpty { zs = [SIMD4<Float>(0, 0, 0, 0)] }
        var cp = ComposeParams(zoneCount: count, useAuto: autoDetect ? 1 : 0, feather: 0.012, aspect: Float(h) / Float(max(w, 1)))
        enc.setComputePipelineState(psCompose)
        enc.setTexture(dil, index: 0)
        enc.setTexture(mask, index: 1)
        enc.setBytes(&cp, length: MemoryLayout<ComposeParams>.stride, index: 0)
        enc.setBytes(zs, length: MemoryLayout<SIMD4<Float>>.stride * zs.count, index: 1)
        dispatch(enc, psCompose, mask)
        enc.endEncoding()
    }

    // MARK: Private

    private let device: MTLDevice
    private let psClear, psEvidence, psMaxH, psMaxV, psCompose: MTLComputePipelineState
    private let zeroTexture: MTLTexture
    private var emaA: MTLTexture?
    private var emaB: MTLTexture?
    private var tmp: MTLTexture?
    private var dil: MTLTexture?
    private var width = 0, height = 0
    private var useA = true
    private var needsClear = true

    // Layouts mirror the MSL structs exactly (all 4-byte scalars, no padding surprises).
    private struct EvParams {
        var upRate: Float; var downRate: Float; var holdDecay: Float; var flatDecay: Float
        var staticThresh: Float; var changeThresh: Float; var edgeLo: Float; var edgeHi: Float
        var surroundMin: Float; var ringRadius: Float; var ownMax: Float; var pad: Float
    }
    private struct DilParams { var radius: Int32; var lo: Float; var hi: Float; var pad: Float }
    private struct ComposeParams { var zoneCount: Int32; var useAuto: Int32; var feather: Float; var aspect: Float }

    private func allocate(_ w: Int, _ h: Int) {
        func make() -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
        }
        emaA = make(); emaB = make(); tmp = make(); dil = make(); mask = make()
        width = w; height = h
        needsClear = true
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ ps: MTLComputePipelineState, _ target: MTLTexture) {
        let tw = ps.threadExecutionWidth
        let th = max(1, min(16, ps.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: target.width, height: target.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    constexpr sampler lin(coord::pixel, address::clamp_to_edge, filter::linear);

    struct EvParams {
        float upRate; float downRate; float holdDecay; float flatDecay;
        float staticThresh; float changeThresh; float edgeLo; float edgeHi;
        float surroundMin; float ringRadius; float ownMax; float pad;
    };
    struct DilParams { int radius; float lo; float hi; float pad; };
    struct ComposeParams { int zoneCount; int useAuto; float feather; float aspect; };

    kernel void hudClear(texture2d<float, access::write> dst [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        dst.write(float4(0.0), gid);
    }

    // One EMA step of "static detail while the surroundings move".
    kernel void hudEvidence(texture2d<float, access::sample> prevL [[texture(0)]],
                            texture2d<float, access::sample> curL  [[texture(1)]],
                            texture2d<float, access::sample> flow  [[texture(2)]],
                            texture2d<float, access::read>   emaIn [[texture(3)]],
                            texture2d<float, access::write>  emaOut [[texture(4)]],
                            constant EvParams& P [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
        uint w = emaOut.get_width(), h = emaOut.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 x = float2(gid) + 0.5;
        float2 ls = float2(curL.get_width(), curL.get_height()) / float2(w, h);
        float2 fs = float2(flow.get_width(), flow.get_height()) / float2(w, h);
        float2 lx = x * ls;

        // Largest frame-to-frame change in a 3x3 neighbourhood.
        float diff = 0.0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                float2 o = float2(dx, dy);
                diff = max(diff, fabs(curL.sample(lin, lx + o).r - prevL.sample(lin, lx + o).r));
            }
        }

        // Edge detail present in BOTH frames (HUD glyphs/borders), not flat sky.
        float cgx = curL.sample(lin, lx + float2(1, 0)).r - curL.sample(lin, lx - float2(1, 0)).r;
        float cgy = curL.sample(lin, lx + float2(0, 1)).r - curL.sample(lin, lx - float2(0, 1)).r;
        float pgx = prevL.sample(lin, lx + float2(1, 0)).r - prevL.sample(lin, lx - float2(1, 0)).r;
        float pgy = prevL.sample(lin, lx + float2(0, 1)).r - prevL.sample(lin, lx - float2(0, 1)).r;
        float detail = min(fabs(cgx) + fabs(cgy), fabs(pgx) + fabs(pgy));
        float edge = smoothstep(P.edgeLo, P.edgeHi, detail);

        // Own motion vs. motion in a ring around the pixel.
        float own = length(flow.sample(lin, x * fs).xy);
        float surround = 0.0;
        for (int i = 0; i < 8; i++) {
            float a = float(i) * 0.7853982;
            float2 o = float2(cos(a), sin(a)) * P.ringRadius;
            surround += length(flow.sample(lin, (x + o) * fs).xy);
        }
        surround *= 0.125;

        float e = emaIn.read(gid).r;
        bool isStatic = (diff < P.staticThresh) && (own < P.ownMax);
        bool changed = diff > P.changeThresh;
        if (changed) {
            e *= (1.0 - P.downRate);                              // HUD faded out / world moved through
        } else if (isStatic && surround > P.surroundMin) {
            e += (1.0 - e) * P.upRate * edge;                     // static detail while the world moves = HUD
        } else if (isStatic) {
            e *= (1.0 - mix(P.flatDecay, P.holdDecay, edge));     // camera still: hold edges, let flat areas fade
        } else {
            e *= (1.0 - P.flatDecay);                             // small changes: slow fade
        }
        emaOut.write(float4(clamp(e, 0.0, 1.0), 0.0, 0.0, 1.0), gid);
    }

    // Threshold + horizontal max (first half of a separable dilation).
    kernel void hudMaxH(texture2d<float, access::read>  src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant DilParams& P [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
        int w = int(src.get_width()), h = int(src.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        float m = 0.0;
        for (int i = -P.radius; i <= P.radius; i++) {
            int xx = clamp(int(gid.x) + i, 0, w - 1);
            m = max(m, smoothstep(P.lo, P.hi, src.read(uint2(uint(xx), gid.y)).r));
        }
        dst.write(float4(m, 0.0, 0.0, 1.0), gid);
    }

    // Vertical max (second half of the dilation).
    kernel void hudMaxV(texture2d<float, access::read>  src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant DilParams& P [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
        int w = int(src.get_width()), h = int(src.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        float m = 0.0;
        for (int i = -P.radius; i <= P.radius; i++) {
            int yy = clamp(int(gid.y) + i, 0, h - 1);
            m = max(m, src.read(uint2(gid.x, uint(yy))).r);
        }
        dst.write(float4(m, 0.0, 0.0, 1.0), gid);
    }

    // Feather the auto mask and OR in the zones (feathered rectangles).
    kernel void hudCompose(texture2d<float, access::sample> dil  [[texture(0)]],
                           texture2d<float, access::write>  outM [[texture(1)]],
                           constant ComposeParams& P [[buffer(0)]],
                           constant float4* zones [[buffer(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outM.get_width() || gid.y >= outM.get_height()) return;
        float2 x = float2(gid) + 0.5;
        float2 sz = float2(outM.get_width(), outM.get_height());
        float a = 0.0;
        if (P.useAuto != 0) {
            float2 ds = float2(dil.get_width(), dil.get_height()) / sz;
            float sum = 0.0;
            for (int dy = -2; dy <= 2; dy++) {
                for (int dx = -2; dx <= 2; dx++) {
                    sum += dil.sample(lin, (x + float2(dx, dy) * 2.0) * ds).r;
                }
            }
            a = smoothstep(0.1, 0.55, sum * 0.04);
        }
        float2 uv = x / sz;
        float fy = max(P.feather, 1e-4);
        float fx = fy * P.aspect;
        for (int i = 0; i < P.zoneCount; i++) {
            float4 z = zones[i];
            float dxm = min(uv.x - z.x, z.z - uv.x) / fx;
            float dym = min(uv.y - z.y, z.w - uv.y) / fy;
            a = max(a, smoothstep(-1.0, 1.0, min(dxm, dym)));
        }
        outM.write(float4(a, 0.0, 0.0, 1.0), gid);
    }
    """
}
