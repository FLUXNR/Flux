import SwiftUI
import AppKit

/// All mutable state for the zone editor lives here (no @State: the SwiftUI macro plugin isn't available).
final class ZoneEditorModel: ObservableObject {
    /// Normalized 0..1 rects, origin top-left of the video.
    @Published var zones: [CGRect]
    @Published var editing = false
    @Published var draft: CGRect?

    /// Called after every finished edit with the new zone list (persisted already).
    var onCommit: (([CGRect]) -> Void)?

    fileprivate var activeIndex: Int?
    fileprivate var startRect: CGRect = .zero

    static let defaultsKey = "hudZones"

    init() { zones = Self.load() }

    static func load() -> [CGRect] {
        guard let arr = UserDefaults.standard.array(forKey: defaultsKey) as? [[Double]] else { return [] }
        return arr.compactMap { $0.count == 4 ? CGRect(x: $0[0], y: $0[1], width: $0[2], height: $0[3]) : nil }
    }

    func save() {
        UserDefaults.standard.set(zones.map { [Double($0.minX), Double($0.minY), Double($0.width), Double($0.height)] },
                                  forKey: Self.defaultsKey)
    }

    func commit() { save(); onCommit?(zones) }

    func addPreset() {
        for z in HUDMask.gta6Zones where !zones.contains(where: { abs($0.minX - z.minX) < 0.01 && abs($0.minY - z.minY) < 0.01 }) {
            zones.append(z)
        }
        commit()
    }

    func clear() { zones = []; commit() }

    func remove(at i: Int) {
        guard zones.indices.contains(i) else { return }
        zones.remove(at: i)
        commit()
    }
}

/// Edit protected zones on top of the video. Put it in the same ZStack/coordinate space as the video view
/// (with .ignoresSafeArea() like the display) and pass the video's rect in that space.
struct ZonesOverlay: View {
    @ObservedObject var model: ZoneEditorModel
    /// Where the video is drawn, in this view's coordinates (top-left origin). May extend past the view when cropped.
    let videoRect: CGRect

    private let tint = Color(red: 0.36, green: 0.62, blue: 1.0)

    var body: some View {
        ZStack(alignment: .topLeading) {
            if model.editing {
                // Dim + catch drags on empty space to draw new zones.
                Color.black.opacity(0.25)
                    .contentShape(Rectangle())
                    .gesture(drawGesture)

                Rectangle()
                    .stroke(Color.white.opacity(0.35), style: StrokeStyle(lineWidth: 1, dash: [6, 4]))
                    .frame(width: max(videoRect.width, 1), height: max(videoRect.height, 1))
                    .position(x: videoRect.midX, y: videoRect.midY)
                    .allowsHitTesting(false)

                ForEach(Array(model.zones.enumerated()), id: \.offset) { item in
                    zoneView(item.offset, item.element)
                }

                if let d = model.draft {
                    let r = toView(d)
                    Rectangle()
                        .fill(Color.yellow.opacity(0.2))
                        .overlay(Rectangle().stroke(Color.yellow, lineWidth: 1.5))
                        .frame(width: max(r.width, 1), height: max(r.height, 1))
                        .position(x: r.midX, y: r.midY)
                        .allowsHitTesting(false)
                }

                toolbar
            }
        }
        .coordinateSpace(name: "zones")
    }

    // MARK: Pieces

    private func zoneView(_ i: Int, _ z: CGRect) -> some View {
        let r = toView(z)
        return ZStack(alignment: .topTrailing) {
            Rectangle()
                .fill(tint.opacity(0.22))
                .overlay(Rectangle().stroke(tint, lineWidth: 1.5))
                .contentShape(Rectangle())
                .gesture(moveGesture(i))

            Circle()
                .fill(Color.white)
                .frame(width: 12, height: 12)
                .overlay(Circle().stroke(Color.black.opacity(0.4), lineWidth: 1))
                .contentShape(Circle())
                .gesture(resizeGesture(i))
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
                .offset(x: 6, y: 6)
                .help("Drag to resize")

            Button { model.remove(at: i) } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(.system(size: 16))
                    .foregroundStyle(Color.white, Color.red)
            }
            .buttonStyle(.plain)
            .offset(x: 8, y: -8)
            .help("Remove zone")
        }
        .frame(width: max(r.width, 10), height: max(r.height, 10))
        .position(x: r.midX, y: r.midY)
    }

    private var toolbar: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: "shield.lefthalf.filled").foregroundStyle(tint)
                Text("Protected zones").font(.system(size: 12, weight: .semibold))
                Divider().frame(height: 16)
                Button("Add GTA 6 preset") { model.addPreset() }
                Button("Clear") { model.clear() }
                Button("Done") { model.editing = false; model.draft = nil }
                    .keyboardShortcut(.defaultAction)
            }
            .controlSize(.small)
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .background(.ultraThinMaterial, in: Capsule())

            Text("Drag on the picture to draw a zone. Frame generation is off inside zones, so the HUD stays sharp.")
                .font(.system(size: 11))
                .foregroundStyle(Color.white.opacity(0.85))
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(Color.black.opacity(0.45), in: Capsule())
        }
        .environment(\.colorScheme, .dark)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .padding(.top, 40)
    }

    // MARK: Gestures

    private var drawGesture: some Gesture {
        DragGesture(minimumDistance: 3, coordinateSpace: .named("zones"))
            .onChanged { v in
                let a = toNorm(v.startLocation), b = toNorm(v.location)
                model.draft = CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y))
            }
            .onEnded { _ in
                if let d = model.draft, d.width > 0.01, d.height > 0.01 {
                    model.zones.append(d)
                    model.commit()
                }
                model.draft = nil
            }
    }

    private func moveGesture(_ i: Int) -> some Gesture {
        DragGesture(minimumDistance: 2, coordinateSpace: .named("zones"))
            .onChanged { v in
                guard model.zones.indices.contains(i) else { return }
                if model.activeIndex != i { model.activeIndex = i; model.startRect = model.zones[i] }
                let dx = v.translation.width / max(videoRect.width, 1)
                let dy = v.translation.height / max(videoRect.height, 1)
                var r = model.startRect.offsetBy(dx: dx, dy: dy)
                r.origin.x = min(max(r.origin.x, 0), 1 - r.width)
                r.origin.y = min(max(r.origin.y, 0), 1 - r.height)
                model.zones[i] = r
            }
            .onEnded { _ in
                model.activeIndex = nil
                model.commit()
            }
    }

    private func resizeGesture(_ i: Int) -> some Gesture {
        DragGesture(minimumDistance: 1, coordinateSpace: .named("zones"))
            .onChanged { v in
                guard model.zones.indices.contains(i) else { return }
                if model.activeIndex != i { model.activeIndex = i; model.startRect = model.zones[i] }
                let dx = v.translation.width / max(videoRect.width, 1)
                let dy = v.translation.height / max(videoRect.height, 1)
                var r = model.startRect
                r.size.width = min(max(r.width + dx, 0.01), 1 - r.minX)
                r.size.height = min(max(r.height + dy, 0.01), 1 - r.minY)
                model.zones[i] = r
            }
            .onEnded { _ in
                model.activeIndex = nil
                model.commit()
            }
    }

    // MARK: Coordinates

    private func toView(_ z: CGRect) -> CGRect {
        CGRect(x: videoRect.minX + z.minX * videoRect.width,
               y: videoRect.minY + z.minY * videoRect.height,
               width: z.width * videoRect.width,
               height: z.height * videoRect.height)
    }

    private func toNorm(_ p: CGPoint) -> CGPoint {
        CGPoint(x: min(max((p.x - videoRect.minX) / max(videoRect.width, 1), 0), 1),
                y: min(max((p.y - videoRect.minY) / max(videoRect.height, 1), 0), 1))
    }
}
