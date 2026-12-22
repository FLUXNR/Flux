import SwiftUI
import AppKit
import Combine

// UI v5 — Liquid Glass (macOS 26 Tahoe). Glass panels with a navy tint (readable over bright footage),
// GlassEffectContainer groups, glassEffectID morphing selections (DIRECT/FRAME GEN, PillPicker, settings tabs,
// presets), .glass/.glassProminent buttons. Palette accents kept. Live stats sparklines, hover states,
// 8-pt spacing, 2-column settings rows. No macro-backed APIs (@State/@Observable/#Preview): mutable UI state
// lives in ObservableObjects (@ObservedObject/@Published only); @Namespace is a plain property wrapper.

struct DisplayRepresentable: NSViewRepresentable {
    let view: DisplayView
    func makeNSView(context: Context) -> DisplayView { view }
    func updateNSView(_ nsView: DisplayView, context: Context) {}
}

// MARK: - Liquid Glass helpers

enum LiquidGlass {
    /// Flip to false to fall back to the old dark-material panels (no glass APIs used then).
    static let enabled = true
    /// Navy tint strength on panels: enough to keep white text readable over bright game footage.
    static let panelTint = 0.38
    static let selectTint = Theme.tealP.opacity(0.55)
}

struct GlassPanel<S: Shape>: ViewModifier {
    let shape: S
    var tint: Double
    @ViewBuilder func body(content: Content) -> some View {
        if LiquidGlass.enabled {
            content
                .glassEffect(Glass.regular.tint(Theme.navy.opacity(tint)), in: shape)
        } else {
            content
                .background(shape.fill(Theme.panel.opacity(0.78)))
                .background(.ultraThinMaterial, in: shape)
                .overlay(shape.stroke(Theme.tealP.opacity(0.18), lineWidth: 1))
                .shadow(color: .black.opacity(0.45), radius: 16, y: 6)
        }
    }
}

/// Selected-state glass (palette-tinted, interactive) that morphs between positions via glassEffectID.
struct GlassSelection<S: Shape>: View {
    let shape: S
    let id: String
    let ns: Namespace.ID
    var color: Color = LiquidGlass.selectTint
    var body: some View {
        if LiquidGlass.enabled {
            Color.clear   // glass is applied to the label itself via .selectGlass so content stays above it
        } else {
            shape.fill(Theme.sunset).matchedGeometryEffect(id: id, in: ns)
        }
    }
}

/// Puts the selection glass directly behind the label it's applied to. Liquid Glass always renders a view's own
/// content above its glass; a glass in a .background inside a GlassEffectContainer gets merged *over* siblings.
struct SelectGlass<S: Shape>: ViewModifier {
    let on: Bool
    let shape: S
    let id: String
    let ns: Namespace.ID?
    var color: Color = LiquidGlass.selectTint
    func body(content: Content) -> some View {
        if on, LiquidGlass.enabled, let ns {
            content
                .shadow(color: Theme.navy.opacity(0.75), radius: 1.5, y: 0.5)
                .glassEffect(Glass.regular.tint(color).interactive(), in: shape)
                .glassEffectID(id, in: ns)
        } else {
            content
        }
    }
}

extension View {
    func selectGlass<S: Shape>(_ on: Bool, _ shape: S, id: String, ns: Namespace.ID?, color: Color = LiquidGlass.selectTint) -> some View {
        modifier(SelectGlass(on: on, shape: shape, id: id, ns: ns, color: color))
    }
    func glassPanel<S: Shape>(_ shape: S, tint: Double = LiquidGlass.panelTint) -> some View {
        modifier(GlassPanel(shape: shape, tint: tint))
    }
}

// MARK: - Shared UI models

/// Which control the pointer is over (one at a time). Lets plain structs show hover highlights without @State.
final class HoverState: ObservableObject {
    static let shared = HoverState()
    @Published var id: String?
    func set(_ key: String, _ inside: Bool) {
        if inside { if id != key { id = key } } else if id == key { id = nil }
    }
}

/// Rolling history for the stats sparklines (~24 s at 2 samples/s).
final class StatsHistory: ObservableObject {
    static let shared = StatsHistory()
    struct Series: Equatable { var fps: [Double] = []; var delay: [Double] = [] }
    @Published private(set) var series = Series()      // one publish per sample (was up to four)
    var fps: [Double] { series.fps }
    var delay: [Double] { series.delay }
    let capacity = 48
    private var lastPush: TimeInterval = 0
    /// At most 4 samples per second, so the sparklines redraw at ≤ 4 Hz.
    func push(_ s: StatsSnapshot) {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastPush >= 0.25 else { return }
        lastPush = now
        var n = series
        n.fps.append(s.outFps); n.delay.append(s.delayMs)
        if n.fps.count > capacity { n.fps.removeFirst(n.fps.count - capacity) }
        if n.delay.count > capacity { n.delay.removeFirst(n.delay.count - capacity) }
        series = n
    }
}

enum UIColor8 {
    /// Delay colour code: mint great · teal good · lavender meh · coral high.
    static func delay(_ ms: Double) -> Color {
        if ms <= 0 { return Color.white.opacity(0.5) }
        if ms < 20 { return Theme.mint }
        if ms < 40 { return Theme.tealP }
        if ms < 70 { return Theme.lavender }
        return coral
    }
    static let coral = Color(red: 0.95, green: 0.55, blue: 0.58)
}

// MARK: - Palette controls

/// Segmented control: the selected option is a teal-tinted glass pill that morphs between options.
struct PillPicker<T: Hashable>: View {
    let options: [(T, String)]
    let selection: T
    var height: CGFloat = 24
    let onSelect: (T) -> Void
    @Namespace private var ns
    @ObservedObject var hover = HoverState.shared
    private let key = UUID().uuidString

    init(options: [(T, String)], selection: T, height: CGFloat = 24, onSelect: @escaping (T) -> Void) {
        self.options = options; self.selection = selection; self.height = height; self.onSelect = onSelect
    }

    var body: some View {
        GlassEffectContainer(spacing: 2) {
            HStack(spacing: 2) {
                ForEach(options.indices, id: \.self) { i in
                    let value = options[i].0
                    let on = value == selection
                    let hk = key + "\(i)"
                    Button { onSelect(value) } label: {
                        Text(options[i].1)
                            .font(Theme.ui(11, .semibold))
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                            .foregroundStyle(on ? Color.white : Color.white.opacity(hover.id == hk ? 0.85 : 0.6))
                            .frame(maxWidth: .infinity)
                            .frame(height: height)
                            .padding(.horizontal, 4)
                            .background {
                                if on {
                                    GlassSelection(shape: Capsule(), id: "pill", ns: ns)
                                } else if hover.id == hk {
                                    Capsule().fill(Color.white.opacity(0.08))
                                }
                            }
                            .selectGlass(on, Capsule(), id: "pill", ns: ns)
                            .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .onHover { hover.set(hk, $0) }
                }
            }
            .padding(2)
            .background(Capsule().fill(Color.black.opacity(0.18)))
        }
        .animation(.spring(response: 0.32, dampingFraction: 0.8), value: selection)
    }
}

/// Switch in the palette (sunset track when on, glassy knob), label on the left.
struct PaletteSwitchStyle: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 8) {
            configuration.label
                .font(Theme.ui(12, .regular))
                .foregroundStyle(Color.white.opacity(0.85))
                .lineLimit(1)
                .minimumScaleFactor(0.85)
            Spacer(minLength: 8)
            ZStack(alignment: configuration.isOn ? .trailing : .leading) {
                Capsule()
                    .fill(configuration.isOn ? AnyShapeStyle(Theme.sunset) : AnyShapeStyle(Color.black.opacity(0.25)))
                    .overlay(Capsule().strokeBorder(Color.white.opacity(configuration.isOn ? 0.2 : 0.12), lineWidth: 0.5))
                    .frame(width: 36, height: 20)
                Circle()
                    .fill(Color.white)
                    .frame(width: 16, height: 16)
                    .padding(2)
                    .shadow(color: .black.opacity(0.3), radius: 1.5, y: 1)
            }
            .animation(.spring(response: 0.25, dampingFraction: 0.8), value: configuration.isOn)
        }
        .contentShape(Rectangle())
        .onTapGesture { configuration.$isOn.wrappedValue.toggle() }
    }
}

/// Slider + right-aligned value readout, tinted teal.
struct ValueSlider: View {
    let value: Double
    let range: ClosedRange<Double>
    var step: Double? = nil
    let text: String
    let onChange: (Double) -> Void
    var body: some View {
        HStack(spacing: 8) {
            Group {
                if let step {
                    Slider(value: Binding(get: { value }, set: { onChange($0) }), in: range, step: step)
                } else {
                    Slider(value: Binding(get: { value }, set: { onChange($0) }), in: range)
                }
            }
            .tint(Theme.tealP)
            Text(text)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(Color.white.opacity(0.85))
                .frame(width: 40, alignment: .trailing)
        }
    }
}

/// Small glass capsule button (App row, Reset colour, Edit zones…).
struct SoftButton: View {
    let title: String
    var symbol: String? = nil
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                if let symbol { Image(systemName: symbol).font(.system(size: 10.5, weight: .semibold)) }
                Text(title).font(Theme.ui(11.5, .semibold))
            }
            .foregroundStyle(Color.white.opacity(0.92))
        }
        .buttonStyle(.glass)
        .controlSize(.small)
    }
}

// MARK: - Root

struct ContentView: View {
    @ObservedObject var state: AppState
    let pipeline: Pipeline
    let displayView: DisplayView

    var body: some View {
        ZStack {
            DisplayRepresentable(view: displayView)
                .ignoresSafeArea()

            ZonesOverlay(model: state.zoneEditor, videoRect: state.videoRect)
                .ignoresSafeArea()

            if state.stats.inFps < 1 && state.statusMessage.isEmpty {
                NoSignalView(deviceName: state.videoDevices.first { $0.id == state.selectedVideoID }?.name)
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }

            if state.recording {
                VStack {
                    HStack {
                        RecBadge(start: state.recordStart)
                        Spacer()
                    }
                    Spacer()
                }
                .padding(.top, 40).padding(.leading, 16)
                .allowsHitTesting(false)
                .transition(.opacity)
            }

            VStack(spacing: 8) {
                if state.showControls || state.showSettings {
                    TopBar(state: state, pipeline: pipeline)
                        .padding(.top, 36)
                        .transition(.move(edge: .top).combined(with: .opacity))
                }
                if !state.statusMessage.isEmpty {
                    Toast(text: state.statusMessage) { state.statusMessage = "" }
                        .padding(.top, (state.showControls || state.showSettings) ? 0 : 36)
                        .transition(.move(edge: .top).combined(with: .opacity))
                }
                Spacer()
                HStack(alignment: .bottom) {
                    if state.showStats {
                        DraggableStats(state: state)
                            .transition(.opacity)
                    }
                    Spacer()
                }
                .padding(16)
            }
        }
        .overlay(alignment: .topTrailing) {
            if state.showSettings {
                SettingsPanel(state: state, pipeline: pipeline)
                    .padding(.top, 88)
                    .padding(.trailing, 16)
                    .padding(.bottom, 16)
                    .transition(.move(edge: .trailing).combined(with: .opacity))
            }
        }
        .overlay {
            if state.showWelcome {
                WelcomeOverlay(state: state, pipeline: pipeline).transition(.opacity)
            }
        }
        .overlay {
            if state.showHelp {
                HelpOverlay { state.showHelp = false }
                    .transition(.opacity)
            }
        }
        .onReceive(state.$stats) { StatsHistory.shared.push($0) }
        .background(Color.black)
        .environment(\.colorScheme, .dark)
        .animation(.easeInOut(duration: 0.18), value: state.showHelp)
        .animation(.easeInOut(duration: 0.2), value: state.showWelcome)
        .animation(.spring(response: 0.32, dampingFraction: 0.86), value: state.showControls)
        .animation(.spring(response: 0.32, dampingFraction: 0.86), value: state.showSettings)
        .animation(.easeInOut(duration: 0.2), value: state.statusMessage)
        .animation(.easeInOut(duration: 0.2), value: state.showStats)
        .animation(.easeInOut(duration: 0.2), value: state.recording)
    }
}

// MARK: - Top bar

struct TopBar: View {
    @ObservedObject var state: AppState
    let pipeline: Pipeline
    @Namespace private var modeNS

    var body: some View {
        GlassEffectContainer(spacing: 8) {
            HStack(spacing: 8) {
                // Brand + source
                HStack(spacing: 8) {
                    HStack(spacing: 6) {
                        FluxOrb(size: 18)
                        Text("FLUX")
                            .font(Theme.display(15)).tracking(1.2).sunsetFill()
                    }
                    HStack(spacing: 6) {
                        Circle()
                            .fill(state.stats.inFps > 1 ? Theme.teal : Theme.orange)
                            .frame(width: 7, height: 7)
                            .shadow(color: state.stats.inFps > 1 ? Theme.teal : Theme.orange, radius: 3)
                        Text(state.videoDevices.first { $0.id == state.selectedVideoID }?.name ?? "No source")
                            .font(Theme.ui(11.5, .semibold)).lineLimit(1)
                        if state.maxActive && !state.cleanView {
                            Image(systemName: "bolt.fill").font(.system(size: 9.5, weight: .bold)).foregroundStyle(Theme.mint).help("Max performance")
                        }
                    }
                    .foregroundStyle(Color.white.opacity(0.8))
                }
                .padding(.horizontal, 16)
                .frame(height: 36)
                .glassPanel(Capsule())

                // The one big choice: straight from the card, or frame generation.
                HStack(spacing: 8) {
                    GlassEffectContainer(spacing: 2) {
                        HStack(spacing: 2) {
                            ModeTab(title: "DIRECT", symbol: "bolt.horizontal.fill", on: state.cleanView, ns: modeNS) { pipeline.setCleanView(true) }
                                .help("Direct: straight from the card, lowest delay (C)")
                            ModeTab(title: "FRAME GEN", symbol: "sparkles", on: !state.cleanView, ns: modeNS) {
                                pipeline.setCleanView(false)
                                if state.frameGen == .off { pipeline.setFrameGen(.auto) }
                            }
                            .help("Frame generation: 30 fps games up to 120 fps (C)")
                        }
                    }
                    .animation(.spring(response: 0.34, dampingFraction: 0.8), value: state.cleanView)

                    Group {
                        if state.cleanView {
                            Button { pipeline.setCleanRes((state.cleanRes + 1) % 3) } label: {
                                HStack(spacing: 6) {
                                    Text(["1080p", "1440p", "4K"][max(0, min(2, state.cleanRes))])
                                        .font(Theme.ui(11.5, .semibold)).foregroundStyle(Color.white.opacity(0.92))
                                    Circle().fill(Color.white.opacity(0.3)).frame(width: 3, height: 3)
                                    Text("\(Int(state.stats.delayMs.rounded())) ms")
                                        .font(Theme.ui(11.5, .semibold)).monospacedDigit()
                                        .foregroundStyle(UIColor8.delay(state.stats.delayMs))
                                }
                                .padding(.horizontal, 8).frame(height: 26)
                                .background(Capsule().fill(Color.black.opacity(0.18)))
                                .contentShape(Capsule())
                            }
                            .buttonStyle(.plain)
                            .help("Click to change resolution: 1080p fastest, 1440p sharper, 4K max detail")
                        } else {
                            ModeSelector(selection: Binding(get: { state.frameGen }, set: { pipeline.setFrameGen($0) }),
                                         options: FrameGenMode.uiOrder.filter { $0 != .off && ($0 == .fps40 || $0.rawValue <= state.maxFrameGen.rawValue) })
                        }
                    }
                    .transition(.opacity)
                }
                .padding(4)
                .glassPanel(Capsule())

                // Actions
                HStack(spacing: 2) {
                    IconToggle(symbol: state.recording ? "stop.fill" : "record.circle", label: state.recording ? "Stop recording (R)" : "Record clip (R)",
                               isOn: state.recording, dot: state.recording) { pipeline.toggleRecording() }
                    IconToggle(symbol: "camera", label: "Screenshot (P)", isOn: false) { pipeline.takeScreenshot() }
                    if state.replayEnabled {
                        IconToggle(symbol: "gobackward.30", label: "Save instant replay (B)", isOn: false) { pipeline.saveReplay() }
                    }
                    IconToggle(symbol: "slider.horizontal.3", label: "Settings (,)", isOn: state.showSettings) { state.showSettings.toggle() }
                    IconToggle(symbol: "arrow.up.left.and.arrow.down.right", label: "Full screen (F)", isOn: false) { NSApp.keyWindow?.toggleFullScreen(nil) }
                    IconToggle(symbol: "questionmark", label: "Shortcuts & tips (?)", isOn: state.showHelp) { state.showHelp.toggle() }
                }
                .padding(4)
                .glassPanel(Capsule())
            }
        }
    }
}

struct ModeTab: View {
    let title: String, symbol: String, on: Bool
    var ns: Namespace.ID? = nil
    let action: () -> Void
    @ObservedObject var hover = HoverState.shared

    init(title: String, symbol: String, on: Bool, ns: Namespace.ID? = nil, action: @escaping () -> Void) {
        self.title = title; self.symbol = symbol; self.on = on; self.ns = ns; self.action = action
    }

    var body: some View {
        let key = "mode-" + title
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: symbol).font(.system(size: 10.5, weight: .bold))
                Text(title).font(Theme.ui(11, .bold)).tracking(0.4)
            }
            .foregroundStyle(on ? Color.white : Color.white.opacity(hover.id == key ? 0.88 : 0.55))
            .padding(.horizontal, 12).frame(height: 26)
            .background {
                if on {
                    if let ns { GlassSelection(shape: Capsule(), id: "modeSel", ns: ns) }
                    else { Capsule().fill(Theme.sunset) }
                } else if hover.id == key {
                    Capsule().fill(Color.white.opacity(0.08))
                }
            }
            .selectGlass(on, Capsule(), id: "modeSel", ns: ns)
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .onHover { hover.set(key, $0) }
    }
}

struct ModeSelector: View {
    @Binding var selection: FrameGenMode
    let options: [FrameGenMode]

    var body: some View {
        PillPicker(options: options.map { ($0, $0.label) }, selection: selection, height: 26) { selection = $0 }
            .frame(width: CGFloat(options.count) * 40)
    }
}

struct IconToggle: View {
    let symbol: String
    let label: String
    let isOn: Bool
    var enabled: Bool = true
    var dot: Bool = false
    let action: () -> Void
    @ObservedObject var hover = HoverState.shared

    init(symbol: String, label: String, isOn: Bool, enabled: Bool = true, dot: Bool = false, action: @escaping () -> Void) {
        self.symbol = symbol; self.label = label; self.isOn = isOn; self.enabled = enabled; self.dot = dot; self.action = action
    }

    var body: some View {
        let key = "icon-" + label
        let hovered = hover.id == key && enabled
        Button(action: action) {
            ZStack {
                Circle().fill(isOn ? Theme.tealP.opacity(0.24) : Color.white.opacity(hovered ? 0.1 : 0.001))
                Image(systemName: symbol)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(isOn ? AnyShapeStyle(Theme.mint)
                                         : AnyShapeStyle(enabled ? Color.white.opacity(hovered ? 0.96 : 0.75) : Color.secondary.opacity(0.4)))
                if dot {
                    TimelineView(.periodic(from: .now, by: 0.5)) { ctx in
                        let blink = Int(ctx.date.timeIntervalSince1970 * 2) % 2 == 0
                        Circle().fill(Color.red).frame(width: 7, height: 7)
                            .overlay(Circle().strokeBorder(Color.white.opacity(0.7), lineWidth: 1))
                            .opacity(blink ? 1 : 0.4)
                    }
                    .frame(width: 7, height: 7)
                    .offset(x: 9, y: -9)
                }
            }
            .frame(width: 28, height: 28)
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .help(label)
        .onHover { hover.set(key, $0) }
        .animation(.easeOut(duration: 0.12), value: hovered)
    }
}

// MARK: - Settings panel

struct SettingsPanel: View {
    @ObservedObject var state: AppState
    let pipeline: Pipeline
    @Namespace private var tabNS

    private let tabs = [("PLAY", "gamecontroller.fill"), ("PICTURE", "paintpalette.fill"), ("SOURCE", "cable.connector.horizontal"), ("ADVANCED", "gearshape.fill")]

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .center) {
                Text("Settings")
                    .font(Theme.ui(18, .bold))
                    .foregroundStyle(Color.white)
                Spacer()
                IconToggle(symbol: "questionmark.circle", label: "Shortcuts & tips (?) ", isOn: false) { state.showHelp = true }
            }
            // Tabs — selected tab is a glass pill that morphs between positions.
            GlassEffectContainer(spacing: 4) {
                HStack(spacing: 4) {
                    ForEach(0..<tabs.count, id: \.self) { i in
                        Button { state.settingsTab = i } label: {
                            VStack(spacing: 4) {
                                Image(systemName: tabs[i].1).font(.system(size: 12, weight: .semibold))
                                Text(tabs[i].0.capitalized).font(Theme.ui(10.5, .semibold))
                            }
                            .frame(maxWidth: .infinity).padding(.vertical, 8)
                            .foregroundStyle(state.settingsTab == i ? Color.white : Color.white.opacity(0.55))
                            .background {
                                if state.settingsTab == i {
                                    GlassSelection(shape: RoundedRectangle(cornerRadius: 10, style: .continuous), id: "tab", ns: tabNS)
                                }
                            }
                            .selectGlass(state.settingsTab == i, RoundedRectangle(cornerRadius: 10, style: .continuous), id: "tab", ns: tabNS)
                            .contentShape(Rectangle())
                        }.buttonStyle(.plain)
                    }
                }
                .padding(4)
                .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color.black.opacity(0.18)))
            }
            .animation(.spring(response: 0.34, dampingFraction: 0.82), value: state.settingsTab)

            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    switch state.settingsTab {
                    case 0: playTab
                    case 1: pictureTab
                    case 2: sourceTab
                    default: advancedTab
                    }
                }
                .id(state.settingsTab)
                .transition(.opacity)
                .padding(.bottom, 8)
            }
            .scrollIndicators(.never)
            .animation(.easeInOut(duration: 0.15), value: state.settingsTab)
        }
        .padding(16)
        .frame(width: 344)
        .frame(maxHeight: 680)
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .glassPanel(RoundedRectangle(cornerRadius: 24, style: .continuous), tint: 0.5)
        .tint(Theme.tealP)
    }

    // MARK: Play
    @ViewBuilder private var playTab: some View {
        Section(title: "Quick presets", symbol: "bolt.fill") {
            GlassEffectContainer(spacing: 8) {
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                    PresetCard(title: "SMOOTH", sub: "120 fps · ~25 ms", symbol: "wind", id: 1, state: state, pipeline: pipeline, ns: tabNS)
                    PresetCard(title: "COMPETITIVE", sub: "Direct · ~12 ms", symbol: "scope", id: 0, state: state, pipeline: pipeline, ns: tabNS)
                    PresetCard(title: "CINEMATIC", sub: "Cleanest motion", symbol: "film", id: 2, state: state, pipeline: pipeline, ns: tabNS)
                    PresetCard(title: "MAX DETAIL", sub: "Direct · 4K", symbol: "sparkle.magnifyingglass", id: 3, state: state, pipeline: pipeline, ns: tabNS)
                }
            }
            .animation(.spring(response: 0.36, dampingFraction: 0.82), value: state.activePreset)
            Hint("One tap sets everything below. Smooth is the best all-rounder.")
        }

        if state.cleanView {
            Section(title: "Direct mode", symbol: "bolt.horizontal.fill") {
                Row("Resolution") {
                    PillPicker(options: [(0, "1080p"), (1, "1440p"), (2, "4K")], selection: state.cleanRes) { pipeline.setCleanRes($0) }
                }
                Hint(["Fastest: ~12 ms from the card.", "Sharper: ~15 ms.", "Max detail: 4K60, ~25 ms. Set the Xbox to 4K output for real 4K."][max(0, min(2, state.cleanRes))])
                Row("Sharpen") {
                    PillPicker(options: [(0, "Off"), (1, "Light"), (2, "Strong")], selection: state.cleanSharpen) { pipeline.setCleanSharpen($0) }
                }
                Row("Picture") {
                    Toggle("Picture settings", isOn: Binding(get: { state.cleanColor }, set: { pipeline.setCleanColor($0) }))
                        .toggleStyle(PaletteSwitchStyle())
                }
                Hint("Uses the card's high-speed mode, auto-tunes the capture rate and draws each frame the instant it arrives. Turn Sharpen and Picture off for the untouched raw feed.")
            }
        } else {
            Section(title: "Frame generation", symbol: "sparkles") {
                Row("Latency") {
                    PillPicker(options: [(2, "Ultra"), (0, "Low lag"), (1, "Smooth")], selection: state.latencyMode) { pipeline.setLatencyMode($0) }
                }
                Hint(["Low lag: predicts frames instead of waiting for them.", "Smooth: blends between real frames. Cleanest motion, ~17 ms more delay.",
                      "Ultra: the lowest delay. Predicts frames and trims every spare ms."][max(0, min(2, state.latencyMode))])
                Row("Artifacts") {
                    PillPicker(options: [(0, "Relaxed"), (1, "Balanced"), (2, "Strict")], selection: state.artifactGuard) { pipeline.setArtifactGuard($0) }
                }
                Hint("Stricter shows the real frame instead of a generated one when motion is too fast to predict cleanly.")
                Row("Power") {
                    PillPicker(options: [(0, "Auto"), (1, "Max"), (2, "Efficient")], selection: state.perfMode) { pipeline.setPerfMode($0) }
                }
                Hint(state.perfMode == 0 ? "Max quality while plugged in (now: \(state.onAC ? "plugged in → Max" : "battery → normal"))." :
                     state.perfMode == 1 ? "Heaviest, best-looking frame generation all the time." : "Lighter frame generation to save battery.")
            }
        }

        Section(title: "Capture", symbol: "record.circle") {
            HStack(spacing: 8) {
                BigButton(title: state.recording ? "STOP" : "RECORD", symbol: state.recording ? "stop.fill" : "record.circle.fill", hot: state.recording) { pipeline.toggleRecording() }
                BigButton(title: "SCREENSHOT", symbol: "camera.fill", hot: false) { pipeline.takeScreenshot() }
            }
            Hint("Records exactly what you see — generated frames included — to Movies › Flux. Shortcuts: R and P.")
            Row("Instant replay") {
                Toggle("Keep the last moments", isOn: Binding(get: { state.replayEnabled }, set: { pipeline.setReplayEnabled($0) }))
                    .toggleStyle(PaletteSwitchStyle())
            }
            if state.replayEnabled {
                Row("Length") {
                    PillPicker(options: [(15, "15 s"), (30, "30 s"), (60, "1 min"), (120, "2 min")], selection: state.replaySeconds) { pipeline.setReplaySeconds($0) }
                }
                HStack(spacing: 8) {
                    BigButton(title: "SAVE REPLAY", symbol: "gobackward.30", hot: false) { pipeline.saveReplay() }
                }
            }
            Hint("Always keeps the last few seconds of the card's feed in memory. Hit B (or Save replay) after a great moment and it saves to Movies › Flux.")
        }
    }

    // MARK: Picture
    @ViewBuilder private var pictureTab: some View {
        Section(title: "Colour", symbol: "circle.lefthalf.filled") {
            Row("Levels") {
                Toggle("Auto black & white", isOn: Binding(get: { state.autoLevels }, set: { pipeline.setAutoLevels($0) }))
                    .toggleStyle(PaletteSwitchStyle())
            }
            Hint("Fixes the washed-out grey look of the capture feed.")
            Row("Contrast") {
                ValueSlider(value: state.contrast, range: 0.8...1.4, text: String(format: "%.2f", state.contrast)) { pipeline.setContrast($0) }
            }
            Row("Colour") {
                ValueSlider(value: state.saturation, range: 0.6...1.6, text: String(format: "%.2f", state.saturation)) { pipeline.setSaturation($0) }
            }
            HStack {
                Spacer()
                SoftButton(title: "Reset colour", symbol: "arrow.counterclockwise") {
                    pipeline.setContrast(1.0); pipeline.setSaturation(1.1); pipeline.setAutoLevels(true)
                }
            }
        }
        Section(title: "Screen", symbol: "display") {
            Row("Stats") {
                Toggle("Stats box", isOn: $state.showStats).toggleStyle(PaletteSwitchStyle())
            }
            Row("Scaling") {
                PillPicker(options: [(0, "Fit"), (1, "Fill"), (2, "Stretch")], selection: state.scaling) { pipeline.setScaling($0) }
            }
            if state.scaling == 1 {
                Row("Crop") {
                    ValueSlider(value: state.fillAmount, range: 0...1, text: "\(Int(state.fillAmount * 100))%") { pipeline.setFillAmount($0) }
                }
            }
            Hint(state.scaling == 2 ? "Stretch fills the screen with nothing cut off, slightly wider picture."
                 : "Fill trades black bars for cropped edges. Lower Crop until the HUD fits.")
        }
    }

    // MARK: Source
    @ViewBuilder private var sourceTab: some View {
        Section(title: "Video", symbol: "cable.connector.horizontal") {
            Row("Device") {
                Picker("", selection: Binding(get: { state.selectedVideoID ?? "" }, set: { pipeline.selectVideoDevice($0) })) {
                    if state.videoDevices.isEmpty { Text("None found").tag("") }
                    ForEach(state.videoDevices) { Text($0.name).tag($0.id) }
                }.labelsHidden()
            }
            Row("Format") {
                Picker("", selection: Binding(get: { state.selectedFormat ?? -1 }, set: { pipeline.selectFormat($0) })) {
                    if state.formats.isEmpty { Text("—").tag(-1) }
                    ForEach(state.formats) { Text($0.label).tag($0.id) }
                }.labelsHidden()
            }
            Hint("Frame generation works best at 1920×1080 @ 240 (the card's high-speed 1080p mode). Direct mode picks its own format.")
            Row("Capture") {
                PillPicker(options: [(60, "60 fps"), (30, "30 fps")], selection: state.captureFPS) { pipeline.setCaptureFPS($0) }
            }
            Row("Repeats") {
                Toggle("Skip repeated", isOn: Binding(get: { state.skipRepeats }, set: { pipeline.setSkipRepeats($0) }))
                    .toggleStyle(PaletteSwitchStyle())
            }
        }
        Section(title: "Audio", symbol: "speaker.wave.2.fill") {
            Row("Input") {
                Picker("", selection: Binding(get: { state.selectedAudioID ?? "" }, set: { pipeline.selectAudioDevice($0.isEmpty ? nil : $0) })) {
                    Text("None").tag("")
                    ForEach(state.audioDevices) { Text($0.name).tag($0.id) }
                }.labelsHidden()
            }
            Row("Volume") {
                ValueSlider(value: Double(state.volume), range: 0...1, text: "\(Int(state.volume * 100))%") { pipeline.setVolume(Float($0)) }
            }
        }
        Section(title: "Xbox tips", symbol: "lightbulb.fill") {
            Hint("Output 1080p or 1440p at 60 Hz, HDR off, VRR off. For Direct mode at 4K, set the Xbox to 4K output.")
        }
    }

    // MARK: Advanced
    @ViewBuilder private var advancedTab: some View {
        Section(title: "Engine", symbol: "cpu") {
            Row("Engine") {
                Picker("", selection: Binding(get: { state.engine }, set: { pipeline.setEngine($0) })) {
                    Text("GPU (recommended)").tag(0)
                    Text("MetalFX (Smooth 2× only)").tag(2)
                    Text("Apple optical flow (slow on M1)").tag(3)
                    Text("Apple ML (slow)").tag(1)
                    Text("Apple ML HQ (very slow)").tag(4)
                }.labelsHidden()
            }
            Hint("Flux's own GPU engine is the fastest on your Mac and works with every mode.")
            Row("Buffer") {
                ValueSlider(value: state.bufferMs, range: 0...50, step: 1, text: "\(Int(state.bufferMs)) ms") { pipeline.setBuffer($0) }
            }
            Hint("Delay tunes itself. Only add a few ms if you see stutters.")
        }
        Section(title: "HUD protection", symbol: "shield.lefthalf.filled") {
            Row("Auto") {
                Toggle("Detect HUD", isOn: Binding(get: { state.hudAuto }, set: { pipeline.setHUDAuto($0) })).toggleStyle(PaletteSwitchStyle())
            }
            Row("GTA 6") {
                Toggle("Map & compass", isOn: Binding(get: { state.hudPreset }, set: { pipeline.setHUDPreset($0) })).toggleStyle(PaletteSwitchStyle())
            }
            Row("Zones") {
                SoftButton(title: "Edit zones…", symbol: "square.dashed") { state.showSettings = false; state.zoneEditor.editing = true }
            }
            Hint("Protected areas always show the real frame, so the map and HUD never wobble.")
        }
        Section(title: "App", symbol: "app.badge") {
            HStack(spacing: 8) {
                SoftButton(title: "Recordings", symbol: "film") { NSWorkspace.shared.open(Recorder.moviesFolder) }
                SoftButton(title: "Screenshots", symbol: "photo") { NSWorkspace.shared.open(Recorder.picturesFolder) }
                Spacer(minLength: 0)
                SoftButton(title: "Reset all", symbol: "arrow.counterclockwise") {
                    pipeline.applyPreset(1); pipeline.setContrast(1.0); pipeline.setSaturation(1.1); pipeline.setScaling(0)
                }
            }
        }
    }
}

struct PresetCard: View {
    let title: String, sub: String, symbol: String, id: Int
    @ObservedObject var state: AppState
    let pipeline: Pipeline
    var ns: Namespace.ID? = nil
    @ObservedObject var hover = HoverState.shared

    init(title: String, sub: String, symbol: String, id: Int, state: AppState, pipeline: Pipeline, ns: Namespace.ID? = nil) {
        self.title = title; self.sub = sub; self.symbol = symbol; self.id = id; self.state = state; self.pipeline = pipeline; self.ns = ns
    }

    var body: some View {
        let active = state.activePreset == id
        let key = "preset-\(id)"
        let hovered = hover.id == key
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        Button { pipeline.applyPreset(id) } label: {
            VStack(alignment: .leading, spacing: 4) {
                Image(systemName: symbol).font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(active ? AnyShapeStyle(Theme.logo) : AnyShapeStyle(Color.white.opacity(hovered ? 0.9 : 0.72)))
                Text(title.capitalized).font(Theme.ui(13, .semibold)).foregroundStyle(Color.white)
                Text(sub).font(Theme.ui(10, .regular)).foregroundStyle(Color.white.opacity(0.6))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .background {
                if active, let ns {
                    GlassSelection(shape: shape, id: "preset", ns: ns, color: Theme.periwinkle.opacity(0.5))
                } else {
                    shape.fill(active ? Theme.periwinkle.opacity(0.32) : Color.white.opacity(hovered ? 0.09 : 0.05))
                }
            }
            .selectGlass(active, shape, id: "preset", ns: ns, color: Theme.periwinkle.opacity(0.5))
            .overlay(shape.strokeBorder(active ? Theme.tealP.opacity(0.7) : Color.white.opacity(hovered ? 0.16 : 0.07), lineWidth: 1))
            .scaleEffect(hovered && !active ? 1.015 : 1)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hover.set(key, $0) }
        .animation(.easeOut(duration: 0.14), value: hovered)
    }
}

struct BigButton: View {
    let title: String, symbol: String, hot: Bool
    let action: () -> Void

    init(title: String, symbol: String, hot: Bool, action: @escaping () -> Void) {
        self.title = title; self.symbol = symbol; self.hot = hot; self.action = action
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: symbol).font(.system(size: 12, weight: .semibold))
                Text(title.capitalized).font(Theme.ui(12.5, .semibold))
            }
            .frame(maxWidth: .infinity)
            .frame(height: 24)
            .foregroundStyle(Color.white)
        }
        .buttonStyle(.glassProminent)
        .tint(hot ? UIColor8.coral : Theme.periwinkle)
        .controlSize(.large)
        .animation(.easeOut(duration: 0.15), value: hot)
    }
}

extension SettingsPanel {
    struct Section<Content: View>: View {
        let title: String
        let symbol: String
        @ViewBuilder let content: Content
        var body: some View {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: symbol).font(.system(size: 10, weight: .bold)).foregroundStyle(Theme.pink)
                    Text(title.uppercased()).font(Theme.ui(10.5, .bold)).tracking(0.9).foregroundStyle(Color.white.opacity(0.6))
                    Rectangle().fill(Color.white.opacity(0.08)).frame(height: 1)
                }
                .padding(.bottom, 2)
                content
            }
        }
    }

    /// Two-column row: label on the left, control right-aligned in a fixed column.
    struct Row<Content: View>: View {
        let title: String
        let content: Content
        init(_ title: String, @ViewBuilder content: () -> Content) { self.title = title; self.content = content() }
        var body: some View {
            HStack(alignment: .center, spacing: 8) {
                Text(title)
                    .font(Theme.ui(12, .regular))
                    .foregroundStyle(Color.white.opacity(0.82))
                    .frame(width: 80, alignment: .leading)
                Spacer(minLength: 0)
                content
                    .controlSize(.small)
                    .frame(width: 208, alignment: .trailing)
            }
            .frame(minHeight: 28)
        }
    }

    struct Hint: View {
        let text: String
        init(_ text: String) { self.text = text }
        var body: some View {
            Text(text)
                .font(.system(size: 10.5))
                .foregroundStyle(Color.white.opacity(0.5))
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, -2)
        }
    }
}

// MARK: - Stats HUD

/// The stats box, draggable anywhere in the window (position is remembered). Double-click puts it back.
struct DraggableStats: View {
    @ObservedObject var state: AppState
    var body: some View {
        GeometryReader { geo in
            let maxUp = -(geo.frame(in: .global).minY)      // how far it can travel up before leaving the window
            StatsHUD(stats: state.stats, genScale: state.genScale)
                .fixedSize()
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
                .offset(state.statsOffset)
                .gesture(
                    DragGesture(minimumDistance: 2, coordinateSpace: .global)
                        .onChanged { v in
                            if !state.statsDragging { state.statsDragging = true; state.statsDragStart = state.statsOffset }
                            var w = state.statsDragStart.width + v.translation.width
                            var h = state.statsDragStart.height + v.translation.height
                            w = min(max(w, 0), max(0, geo.size.width - 160))
                            h = max(min(h, 0), maxUp + 30)
                            state.statsOffset = CGSize(width: w, height: h)
                        }
                        .onEnded { _ in
                            state.statsDragging = false
                            state.saveStatsOffset()
                        }
                )
                .onTapGesture(count: 2) {
                    withAnimation(.spring(response: 0.35, dampingFraction: 0.8)) { state.statsOffset = .zero }
                    state.saveStatsOffset()
                }
                .onHover { inside in
                    if inside { NSCursor.openHand.push() } else { NSCursor.pop() }
                }
                .help("Drag to move · double-click to reset")
        }
    }
}

/// Tiny area/line chart of a rolling series.
struct Sparkline: View, Equatable {
    let values: [Double]
    let color: Color
    var minRange: Double = 10

    private func points(_ size: CGSize) -> [CGPoint] {
        let n = values.count
        guard n > 1 else { return [] }
        let hi = max(values.max() ?? 1, (values.min() ?? 0) + minRange)
        let lo = min(values.min() ?? 0, hi - minRange)
        let span = max(hi - lo, 0.001)
        return values.enumerated().map { i, v in
            CGPoint(x: size.width * CGFloat(i) / CGFloat(n - 1), y: size.height * (1 - CGFloat((v - lo) / span)))
        }
    }

    var body: some View {
        GeometryReader { g in
            let pts = points(g.size)
            ZStack {
                Path { p in
                    guard let first = pts.first else { return }
                    p.move(to: first); pts.dropFirst().forEach { p.addLine(to: $0) }
                    p.addLine(to: CGPoint(x: g.size.width, y: g.size.height))
                    p.addLine(to: CGPoint(x: 0, y: g.size.height))
                    p.closeSubpath()
                }
                .fill(LinearGradient(colors: [color.opacity(0.3), color.opacity(0)], startPoint: .top, endPoint: .bottom))
                Path { p in
                    guard let first = pts.first else { return }
                    p.move(to: first); pts.dropFirst().forEach { p.addLine(to: $0) }
                }
                .stroke(color, style: StrokeStyle(lineWidth: 1.4, lineCap: .round, lineJoin: .round))
                if let last = pts.last {
                    Circle().fill(color).frame(width: 4, height: 4).position(last)
                }
            }
        }
    }
}

struct StatsHUD: View {
    let stats: StatsSnapshot
    let genScale: Double
    @ObservedObject var history = StatsHistory.shared

    init(stats: StatsSnapshot, genScale: Double) {
        self.stats = stats; self.genScale = genScale
    }

    private var budgetMs: Double { stats.inFps > 1 ? 1000 / stats.inFps : 33 }
    private var genColor: Color {
        if stats.genMs <= 0 { return Color.white.opacity(0.5) }
        if stats.genMs < budgetMs * 0.8 { return Theme.mint }
        if stats.genMs < budgetMs { return Theme.lavender }
        return UIColor8.coral
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text("\(Int(stats.outFps.rounded()))")
                    .font(Theme.ui(28, .bold))
                    .monospacedDigit()
                    .foregroundStyle(Theme.logo)
                Text("fps").font(Theme.ui(12, .semibold)).foregroundStyle(Color.white.opacity(0.65))
                Text("from \(Int(stats.inFps.rounded()))")
                    .font(.system(size: 11.5, weight: .medium)).foregroundStyle(Color.white.opacity(0.5))
                if stats.signalFps > stats.inFps + 2 {
                    Text("(\(Int(stats.signalFps.rounded())) Hz)")
                        .font(.system(size: 10.5, weight: .medium)).foregroundStyle(Color.white.opacity(0.35))
                }
            }

            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("FPS").font(Theme.ui(9, .bold)).tracking(0.6).foregroundStyle(Color.white.opacity(0.45))
                    Sparkline(values: history.fps, color: Theme.tealP, minRange: 10).equatable().frame(width: 88, height: 24)
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text("DELAY").font(Theme.ui(9, .bold)).tracking(0.6).foregroundStyle(Color.white.opacity(0.45))
                    Sparkline(values: history.delay, color: UIColor8.delay(stats.delayMs), minRange: 10).equatable().frame(width: 88, height: 24)
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                StatLine(label: "Delay", value: String(format: "%.0f ms", stats.delayMs), color: UIColor8.delay(stats.delayMs))
                StatLine(label: "Gen", value: stats.genMs > 0 ? String(format: "%.1f ms", stats.genMs) : "—", color: genColor)
                StatLine(label: "Mode", value: stats.mode, color: Color.white.opacity(0.92))
                StatLine(label: "Drops", value: "\(stats.late + stats.skipped)", color: (stats.late + stats.skipped) > 0 ? Theme.lavender : Color.white.opacity(0.92))
                StatLine(label: "Res", value: stats.outSize.isEmpty ? "—" : stats.outSize, color: Color.white.opacity(0.92))
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .glassPanel(RoundedRectangle(cornerRadius: 18, style: .continuous), tint: 0.45)
    }

    struct StatLine: View {
        let label: String
        let value: String
        let color: Color
        var body: some View {
            HStack(spacing: 8) {
                Text(label).font(Theme.ui(10.5, .medium)).foregroundStyle(Color.white.opacity(0.55)).frame(width: 44, alignment: .leading)
                Text(value).font(.system(size: 11, weight: .medium, design: .monospaced)).foregroundStyle(color)
            }
        }
    }
}

// MARK: - Misc

struct Toast: View {
    let text: String
    let dismiss: () -> Void
    var body: some View {
        Button(action: dismiss) {
            HStack(spacing: 8) {
                Image(systemName: "info.circle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.pink)
                Text(text.replacingOccurrences(of: "\n", with: " "))
                    .font(Theme.ui(11.5, .medium))
                    .foregroundStyle(Color.white.opacity(0.94))
                    .lineLimit(2)
                    .multilineTextAlignment(.leading)
                Image(systemName: "xmark")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(Color.white.opacity(0.5))
            }
            .padding(.horizontal, 16).padding(.vertical, 8)
            .frame(maxWidth: 460)
            .glassPanel(Capsule(), tint: 0.45)
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help("Dismiss")
    }
}

struct NoSignalView: View {
    let deviceName: String?
    var body: some View {
        VStack(spacing: 16) {
            ZStack {
                Circle().fill(Theme.sunsetDiag).frame(width: 104, height: 104)
                    .shadow(color: Theme.pink.opacity(0.35), radius: 20)
                // retro sun stripes
                VStack(spacing: 7) {
                    ForEach(0..<5) { i in
                        Rectangle().fill(Theme.navy).frame(height: CGFloat(2 + i))
                    }
                }
                .frame(width: 120)
                .offset(y: 28)
                .mask(Circle().frame(width: 104, height: 104))
                Image(systemName: "gamecontroller.fill")
                    .font(.system(size: 28, weight: .bold))
                    .foregroundStyle(Color.white.opacity(0.92))
                    .offset(y: -12)
            }
            Text("Waiting for signal")
                .font(Theme.ui(22, .bold))
                .foregroundStyle(Color.white)
            Text(deviceName.map { "Nothing coming in from \($0) yet. Check the HDMI cable and that your console is on." }
                 ?? "Plug in your capture card.")
                .font(Theme.ui(12.5, .medium))
                .foregroundStyle(Color.white.opacity(0.65))
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)
        }
    }
}

// MARK: - Recording badge & help

struct RecBadge: View {
    let start: Date?
    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { ctx in
            let secs = Int(ctx.date.timeIntervalSince(start ?? ctx.date))
            let on = Int(ctx.date.timeIntervalSince1970 * 2) % 2 == 0
            HStack(spacing: 8) {
                Circle().fill(Color.red).frame(width: 8, height: 8).opacity(on ? 1 : 0.35)
                Text(String(format: "REC  %d:%02d", secs / 60, secs % 60)).font(Theme.ui(12, .semibold)).monospacedDigit().foregroundStyle(Color.white)
            }
            .padding(.horizontal, 12).padding(.vertical, 8)
            .glassPanel(Capsule(), tint: 0.45)
        }
    }
}

struct HelpOverlay: View {
    let close: () -> Void
    private let keys: [(String, String)] = [
        ("C", "Direct ↔ Frame gen"), ("G", "Cycle frame generation"), ("F", "Full screen"), ("A", "Fit / Fill / Stretch"),
        ("R", "Record clip"), ("P", "Screenshot"), ("B", "Save instant replay"), ("S", "Stats"), ("H", "Hide controls"), (",", "Settings"), ("?", "This help"),
        ("Esc", "Close / leave full screen"),
    ]
    var body: some View {
        ZStack {
            Color.black.opacity(0.45).ignoresSafeArea().onTapGesture { close() }
            VStack(alignment: .leading, spacing: 16) {
                Text("Shortcuts & tips").font(Theme.ui(20, .bold)).foregroundStyle(Color.white)
                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], alignment: .leading, spacing: 8) {
                    ForEach(keys, id: \.0) { k in
                        HStack(spacing: 8) {
                            Text(k.0).font(Theme.ui(11.5, .semibold)).frame(minWidth: 32).padding(.vertical, 4)
                                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Theme.periwinkle.opacity(0.4)))
                                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Theme.tealP.opacity(0.35), lineWidth: 1))
                            Text(k.1).font(Theme.ui(12, .medium)).foregroundStyle(Color.white.opacity(0.92))
                        }
                    }
                }
                VStack(alignment: .leading, spacing: 8) {
                    Text("TIPS").font(Theme.ui(10.5, .bold)).tracking(0.9).foregroundStyle(Color.white.opacity(0.6))
                    Text("• Smooth preset = best all-rounder: 30 fps games come out at 120 on your ProMotion screen.")
                    Text("• Direct = straight from the card at ~12 ms. Best when every millisecond counts.")
                    Text("• Xbox: 60 Hz, HDR off, VRR off. Frame generation works from 1080p.")
                    Text("• Double-click the picture for full screen. Drag the stats box anywhere.")
                }
                .font(Theme.ui(12, .medium)).foregroundStyle(Color.white.opacity(0.88))
                Text("Click anywhere to close").font(.system(size: 11)).foregroundStyle(Color.white.opacity(0.5))
            }
            .padding(24)
            .frame(width: 520)
            .glassPanel(RoundedRectangle(cornerRadius: 28, style: .continuous), tint: 0.5)
            .onTapGesture { close() }
        }
    }
}

struct WelcomeOverlay: View {
    @ObservedObject var state: AppState
    let pipeline: Pipeline
    @ObservedObject var hover = HoverState.shared

    init(state: AppState, pipeline: Pipeline) { self.state = state; self.pipeline = pipeline }

    private func done() { state.showWelcome = false; UserDefaults.standard.set(true, forKey: "seenWelcome") }
    var body: some View {
        ZStack {
            Color.black.opacity(0.5).ignoresSafeArea()
            VStack(spacing: 24) {
                VStack(spacing: 4) {
                    Text("Welcome to").font(Theme.ui(14, .medium)).foregroundStyle(Color.white.opacity(0.65))
                    FluxOrb(size: 84).padding(.bottom, 6)
                    Text("FLUX").font(Theme.display(44)).tracking(3).sunsetFill()
                    Text("Pick how you want to play. You can switch any time with C.")
                        .font(Theme.ui(13, .medium)).foregroundStyle(Color.white.opacity(0.8))
                }
                GlassEffectContainer(spacing: 16) {
                    HStack(spacing: 16) {
                        choice("DIRECT", "bolt.horizontal.fill", "Straight from the capture card.\n~12 ms · no processing.\nBest for competitive play.") {
                            pipeline.applyPreset(0); done()
                        }
                        choice("FRAME GEN", "sparkles", "30 fps games up to 120 fps.\n~25 ms · smooth motion.\nBest for everything else.") {
                            pipeline.applyPreset(1); done()
                        }
                    }
                }
                Text("Move the mouse to the top for controls · ? for shortcuts · R records · P screenshots")
                    .font(Theme.ui(11.5, .medium)).foregroundStyle(Color.white.opacity(0.6))
            }
            .padding(32)
            .glassPanel(RoundedRectangle(cornerRadius: 32, style: .continuous), tint: 0.5)
        }
    }

    private func choice(_ title: String, _ symbol: String, _ text: String, _ action: @escaping () -> Void) -> some View {
        let key = "welcome-" + title
        let hovered = hover.id == key
        let shape = RoundedRectangle(cornerRadius: 20, style: .continuous)
        return Button(action: action) {
            VStack(alignment: .leading, spacing: 8) {
                Image(systemName: symbol).font(.system(size: 22, weight: .semibold)).foregroundStyle(Theme.logo)
                Text(title.capitalized).font(Theme.ui(20, .bold)).foregroundStyle(Color.white)
                Text(text).font(Theme.ui(12.5, .medium)).foregroundStyle(Color.white.opacity(0.85)).multilineTextAlignment(.leading)
            }
            .frame(width: 224, alignment: .leading)
            .padding(16)
            .glassEffect(Glass.regular.tint(hovered ? Theme.periwinkle.opacity(0.45) : Theme.navy.opacity(0.3)).interactive(), in: shape)
            .scaleEffect(hovered ? 1.02 : 1)
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { hover.set(key, $0) }
        .animation(.easeOut(duration: 0.15), value: hovered)
    }
}
