import SwiftUI
import AppKit
import Combine
import UniformTypeIdentifiers

// No @State, @Observable or #Preview: the SwiftUI macro plugin isn't available in command-line builds, so mutable
// UI state lives in ObservableObjects.

struct DisplayRepresentable: NSViewRepresentable {
    let view: DisplayView
    func makeNSView(context: Context) -> DisplayView { view }
    func updateNSView(_ nsView: DisplayView, context: Context) {}
}

// MARK: - Liquid Glass helpers

enum LiquidGlass {
    /// Set to false for plain dark panels without the glass APIs.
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
    @Published private(set) var series = Series()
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
                NoSignalView(deviceName: state.videoDevices.first { $0.id == state.selectedVideoID }?.name,
                             source: SourceDisplay.waitingText(state))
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
            SourcePickerHost(state: state, pipeline: pipeline)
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
        .onAppear {
            // People who have seen the welcome screen but not the source sheet get it once.
            if !state.showWelcome && !UserDefaults.standard.bool(forKey: "seenSourcePicker") {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) {
                    SourcePickerModel.shared.open(SourceDisplay.activeCard(state))
                }
            }
        }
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
                HStack(spacing: 8) {
                    HStack(spacing: 6) {
                        FluxOrb(size: 18)
                        Text("FLUX")
                            .font(Theme.display(15)).tracking(1.2).sunsetFill()
                    }
                    SourceChip(state: state)
                }
                .padding(.leading, 16)
                .padding(.trailing, 8)
                .frame(height: 36)
                .glassPanel(Capsule())

                // Direct or frame generation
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
                            .help("Change resolution. 1080p is fastest, 4K has the most detail.")
                        } else {
                            ModeSelector(selection: Binding(get: { state.frameGen }, set: { pipeline.setFrameGen($0) }),
                                         options: FrameGenMode.uiOrder.filter { $0 != .off && ($0 == .fps40 || $0.rawValue <= state.maxFrameGen.rawValue) })
                        }
                    }
                    .transition(.opacity)
                }
                .padding(4)
                .glassPanel(Capsule())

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
            // The selected tab is a glass pill that morphs between positions.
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
                    PresetCard(title: "SMOOTH", sub: "Up to 120 fps", symbol: "wind", id: 1, state: state, pipeline: pipeline, ns: tabNS)
                    PresetCard(title: "COMPETITIVE", sub: "Lowest delay", symbol: "scope", id: 0, state: state, pipeline: pipeline, ns: tabNS)
                    PresetCard(title: "CINEMATIC", sub: "Cleanest motion", symbol: "film", id: 2, state: state, pipeline: pipeline, ns: tabNS)
                    PresetCard(title: "MAX DETAIL", sub: "Direct · 4K", symbol: "sparkle.magnifyingglass", id: 3, state: state, pipeline: pipeline, ns: tabNS)
                }
            }
            .animation(.spring(response: 0.36, dampingFraction: 0.82), value: state.activePreset)
            Hint("Each preset sets the options below. Smooth suits most games.")
        }

        if state.cleanView {
            Section(title: "Direct mode", symbol: "bolt.horizontal.fill") {
                Row("Resolution") {
                    PillPicker(options: [(0, "1080p"), (1, "1440p"), (2, "4K")], selection: state.cleanRes) { pipeline.setCleanRes($0) }
                }
                Hint(["Lowest delay.", "Sharper, with a little more delay.", "Most detail, and the most delay. Set your console to 4K output too."][max(0, min(2, state.cleanRes))])
                Row("Sharpen") {
                    PillPicker(options: [(0, "Off"), (1, "Light"), (2, "Strong")], selection: state.cleanSharpen) { pipeline.setCleanSharpen($0) }
                }
                Row("Picture") {
                    Toggle("Picture settings", isOn: Binding(get: { state.cleanColor }, set: { pipeline.setCleanColor($0) }))
                        .toggleStyle(PaletteSwitchStyle())
                }
                Hint("Shows each frame as soon as it arrives. No generated frames. Turn Sharpen and Picture off for an unprocessed picture.")
            }
        } else {
            Section(title: "Frame generation", symbol: "sparkles") {
                Row("Latency") {
                    PillPicker(options: [(2, "Ultra"), (0, "Low lag"), (1, "Smooth")], selection: state.latencyMode) { pipeline.setLatencyMode($0) }
                }
                Hint(["Low lag: predicts the next frames instead of waiting for them.", "Smooth: waits for the next real frame. Cleanest motion, more delay.",
                      "Ultra: predicts frames like Low lag, with the lowest delay."][max(0, min(2, state.latencyMode))])
                Row("Artefacts") {
                    PillPicker(options: [(0, "Relaxed"), (1, "Balanced"), (2, "Strict")], selection: state.artifactGuard) { pipeline.setArtifactGuard($0) }
                }
                Hint("Stricter settings show the real frame when motion is too fast to generate cleanly.")
                Row("Power") {
                    PillPicker(options: [(0, "Auto"), (1, "Max"), (2, "Efficient")], selection: state.perfMode) { pipeline.setPerfMode($0) }
                }
                Hint(state.perfMode == 0 ? "Best quality while plugged in. Now: \(state.onAC ? "plugged in" : "on battery")." :
                     state.perfMode == 1 ? "Always uses the best quality. Takes more power." : "Lighter frame generation to save battery.")
            }
        }

        Section(title: "Capture", symbol: "record.circle") {
            HStack(spacing: 8) {
                BigButton(title: state.recording ? "STOP" : "RECORD", symbol: state.recording ? "stop.fill" : "record.circle.fill", hot: state.recording) { pipeline.toggleRecording() }
                BigButton(title: "SCREENSHOT", symbol: "camera.fill", hot: false) { pipeline.takeScreenshot() }
            }
            Hint("Clips go to Movies › Flux, screenshots to Pictures › Flux. Clips include the generated frames when frame generation is on. Shortcuts: R and P.")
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
            Hint("Keeps the last moments in memory. Press B to save them to Movies › Flux. Replays don't include generated frames.")
        }
    }

    // MARK: Picture
    @ViewBuilder private var pictureTab: some View {
        Section(title: "Colour", symbol: "circle.lefthalf.filled") {
            Row("Levels") {
                Toggle("Auto black & white", isOn: Binding(get: { state.autoLevels }, set: { pipeline.setAutoLevels($0) }))
                    .toggleStyle(PaletteSwitchStyle())
            }
            Hint("Fixes the washed-out look many capture feeds have.")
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
            Hint(state.scaling == 2 ? "Stretch fills the screen without cutting anything off, but can distort the picture."
                 : "Fill crops the edges instead of showing black bars. Lower Crop until the whole HUD fits.")
        }
    }

    // MARK: Source
    @ViewBuilder private var sourceTab: some View {
        Section(title: "Playing from", symbol: "dot.radiowaves.left.and.right") {
            HStack(spacing: 12) {
                Image(systemName: SourceDisplay.chip(state).symbol)
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(Theme.logo)
                    .frame(width: 34, height: 34)
                    .background(Circle().fill(Color.white.opacity(0.06)))
                VStack(alignment: .leading, spacing: 2) {
                    Text(SourceDisplay.chip(state).name)
                        .font(Theme.ui(13, .semibold)).foregroundStyle(Color.white).lineLimit(1)
                    Text(SourceDisplay.detailLine(state))
                        .font(Theme.ui(10.5, .medium)).foregroundStyle(Color.white.opacity(0.55)).lineLimit(1)
                }
                Spacer(minLength: 8)
            }
            BigButton(title: "Change source…", symbol: "rectangle.2.swap", hot: false) {
                state.showSettings = false
                SourcePickerModel.shared.open(SourceDisplay.activeCard(state))
            }
            if (state.sourceKind == .window || state.sourceKind == .display) && !state.screenPermission {
                Row("Permission") {
                    SoftButton(title: "Allow screen recording", symbol: "lock.open") { pipeline.requestScreenPermission() }
                }
                Hint("Flux needs screen recording permission to capture other apps' windows.")
            }
        }
        Section(title: "Video", symbol: "cable.connector.horizontal") {
            if state.sourceKind == .captureCard {
                Row("Device") {
                    Picker("", selection: Binding(get: { state.selectedVideoID ?? "" }, set: { pipeline.selectVideoDevice($0) })) {
                        if state.videoDevices.isEmpty { Text("None found").tag("") }
                        ForEach(state.videoDevices) { Text($0.name).tag($0.id) }
                    }.labelsHidden()
                }
                Row("Format") {
                    Picker("", selection: Binding(get: { state.selectedFormat ?? -1 }, set: { pipeline.selectFormat($0) })) {
                        if state.formats.isEmpty { Text("None").tag(-1) }
                        ForEach(state.formats) { Text($0.label).tag($0.id) }
                    }.labelsHidden()
                }
                Hint("Frame generation works best at 1920×1080. If it's listed more than once, pick the highest frame rate. Direct mode picks its own format.")
            }
            if state.sourceKind == .window {
                Row("Overlay") {
                    Toggle("Draw over the app", isOn: Binding(get: { state.overlayMode }, set: { pipeline.setOverlayMode($0) }))
                        .toggleStyle(PaletteSwitchStyle())
                }
                Hint(state.overlayMode ? "Flux draws on top of the app's window, so your controller keeps working in that app."
                                       : "The picture plays in Flux's own window. Turn Overlay on to keep your controller working in the app.")
            }
            Row("Capture") {
                PillPicker(options: [(60, "60 fps"), (30, "30 fps")], selection: state.captureFPS) { pipeline.setCaptureFPS($0) }
            }
            Row("Repeats") {
                Toggle("Skip repeated", isOn: Binding(get: { state.skipRepeats }, set: { pipeline.setSkipRepeats($0) }))
                    .toggleStyle(PaletteSwitchStyle())
            }
        }
        Section(title: "Console & HDR", symbol: "tv") {
            Row("Console") {
                PillPicker(options: [(0, "Auto"), (1, "Xbox"), (2, "PS5")], selection: state.consoleProfile) { pipeline.setConsoleProfile($0) }
            }
            Hint(state.signalInfo.isEmpty ? "Auto picks colour and HDR settings from the signal."
                                          : "Detected: \(state.signalInfo)")
            Row("HDR") {
                PillPicker(options: [(0, "Auto"), (1, "HDR"), (2, "Convert"), (3, "Off")], selection: state.hdrMode) { pipeline.setHDRMode($0) }
            }
            Hint(["Auto: shows HDR when your card and screen support it. SDR stays SDR.",
                  "Shows the picture in HDR. Needs an HDR screen and HDR turned on in the console.",
                  "Converts HDR to SDR. Use this if the picture looks dim or washed out.",
                  "Treats the picture as SDR. Turn HDR off on the console too."][max(0, min(3, state.hdrMode))])
            Hint("PS5: set HDR to On When Supported in Settings › Screen and Video › Video Output. If the picture looks grey, pick Convert.")
            Row("Range") {
                PillPicker(options: [(0, "Auto"), (1, "Limited"), (2, "Full")], selection: state.colorRange) { pipeline.setColorRange($0) }
            }
            Hint("If blacks look grey or lose detail, try another range. On PS5 the setting is Video Output › RGB Range.")
        }
        Section(title: "Stream", symbol: "wand.and.stars") {
            Row("Cleanup") {
                PillPicker(options: [(0, "Off"), (1, "Light"), (2, "Strong"), (3, "Auto")], selection: state.cleanup) { pipeline.setCleanup($0) }
            }
            Hint("Removes blocky patches and noise from streamed video.")
            Row("Anti-flicker") {
                Toggle("Steady picture", isOn: Binding(get: { state.antiFlicker }, set: { pipeline.setAntiFlicker($0) }))
                    .toggleStyle(PaletteSwitchStyle())
            }
            Hint("Reduces flicker in streams and capture feeds.")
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
        Section(title: "Console tips", symbol: "lightbulb.fill") {
            Hint("Xbox: use 1080p or 1440p at 60 Hz, with HDR and VRR off. For Direct mode at 4K, use 4K output.")
            Hint("PS5: turn off HDCP in Settings › System › HDMI to use a capture card. For Remote Play, 1080p at 60 fps looks best.")
        }
    }

    // MARK: Advanced
    @ViewBuilder private var advancedTab: some View {
        Section(title: "Engine", symbol: "cpu") {
            Row("Engine") {
                Picker("", selection: Binding(get: { state.engine }, set: { pipeline.setEngine($0) })) {
                    Text("GPU (recommended)").tag(0)
                    Text("MetalFX (Smooth 2× only)").tag(2)
                    Text("Apple optical flow (slower)").tag(3)
                    Text("Apple ML (slow)").tag(1)
                    Text("Apple ML HQ (slowest)").tag(4)
                }.labelsHidden()
            }
            Hint("Flux's own GPU engine is the fastest and works with every mode.")
            Row("Buffer") {
                ValueSlider(value: state.bufferMs, range: 0...50, step: 1, text: "\(Int(state.bufferMs)) ms") { pipeline.setBuffer($0) }
            }
            Hint("The delay adjusts itself. Add a few ms only if you see stutter. Ultra ignores this.")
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
            Hint("Protected areas always show the real frame, so the map and HUD stay steady.")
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
                .help("Drag to move, double-click to reset")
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
                StatLine(label: "Gen", value: stats.genMs > 0 ? String(format: "%.1f ms", stats.genMs) : "-", color: genColor)
                StatLine(label: "Mode", value: stats.mode, color: Color.white.opacity(0.92))
                StatLine(label: "Drops", value: "\(stats.late + stats.skipped)", color: (stats.late + stats.skipped) > 0 ? Theme.lavender : Color.white.opacity(0.92))
                StatLine(label: "Res", value: stats.outSize.isEmpty ? "-" : stats.outSize, color: Color.white.opacity(0.92))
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
    /// Waiting text for window / file sources (nil = capture-card wording).
    var source: String? = nil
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
            Text(source ?? deviceName.map { "No picture from \($0) yet. Check the HDMI cable and that your console is on." }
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
        ("C", "Direct or frame gen"), ("G", "Change frame gen mode"), ("F", "Full screen"), ("A", "Fit, fill or stretch"),
        ("R", "Record clip"), ("P", "Screenshot"), ("B", "Save instant replay"), ("S", "Stats"), ("H", "Hide controls"), (",", "Settings"), ("?", "This help"),
        ("Esc", "Close or leave full screen"),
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
                    Text("• The Smooth preset suits most games. It turns 30 fps into up to 120 fps, depending on your Mac and screen.")
                    Text("• Direct has the lowest delay and no generated frames. Best for competitive games.")
                    Text("• Xbox: use 60 Hz, with HDR and VRR off. Start at 1080p.")
                    Text("• Double-click the picture for full screen. Drag the stats box anywhere.")
                    Text("• Click the source name in the top bar to switch between capture card, remote play, windows and video files.")
                }
                .font(Theme.ui(12, .medium)).foregroundStyle(Color.white.opacity(0.88))
                VStack(alignment: .leading, spacing: 8) {
                    Text("PS5 TIPS").font(Theme.ui(10.5, .bold)).tracking(0.9).foregroundStyle(Color.white.opacity(0.6))
                    Text("• Capture card: turn off HDCP in Settings › System › HDMI, or the picture stays black.")
                    Text("• PS Remote Play or chiaki-ng: 1080p at 60 fps (frame rate High) looks best.")
                    Text("• Remote play: choose Play in overlay so your controller keeps working in the remote play app. You can change this in Settings › Source.")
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
    @ObservedObject var picker = SourcePickerModel.shared

    init(state: AppState, pipeline: Pipeline) { self.state = state; self.pipeline = pipeline }

    private func done() {
        state.showWelcome = false
        UserDefaults.standard.set(true, forKey: "seenWelcome")
        UserDefaults.standard.set(true, forKey: "seenSourcePicker")
        picker.welcomeStep = 0
    }

    var body: some View {
        ZStack {
            Color.black.opacity(0.5).ignoresSafeArea()
            Group {
                if picker.welcomeStep == 0 {
                    sourceStep.transition(.opacity)
                } else {
                    modeStep.transition(.opacity)
                }
            }
            .padding(32)
            .glassPanel(RoundedRectangle(cornerRadius: 32, style: .continuous), tint: 0.5)
        }
        .animation(.spring(response: 0.36, dampingFraction: 0.86), value: picker.welcomeStep)
    }

    /// Step 1: what are you playing?
    private var sourceStep: some View {
        VStack(spacing: 16) {
            VStack(spacing: 6) {
                HStack(spacing: 12) {
                    FluxOrb(size: 40)
                    Text("FLUX").font(Theme.display(38)).tracking(3).sunsetFill()
                }
                Text("What do you want to play?")
                    .font(Theme.ui(20, .bold)).foregroundStyle(Color.white)
                Text("Pick a source. Switch any time by clicking its name in the top bar.")
                    .font(Theme.ui(12.5, .medium)).foregroundStyle(Color.white.opacity(0.7))
            }
            SourcePickerContent(state: state, pipeline: pipeline) { picked in
                if picked == .captureCard {
                    picker.welcomeStep = 1
                } else {
                    pipeline.applyPreset(1)      // streams and files: Smooth frame generation
                    done()
                }
            }
            .frame(width: 672)
            Button { picker.welcomeStep = 1 } label: {
                Text("Skip for now")
                    .font(Theme.ui(11.5, .medium))
                    .foregroundStyle(Color.white.opacity(hover.id == "welcome-skip" ? 0.85 : 0.55))
            }
            .buttonStyle(.plain)
            .onHover { hover.set("welcome-skip", $0) }
        }
    }

    /// Step 2 (capture card): Direct or Frame gen.
    private var modeStep: some View {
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
                    choice("DIRECT", "bolt.horizontal.fill", "Straight from the capture card.\nLowest delay, no generated frames.\nBest for competitive play.") {
                        pipeline.applyPreset(0); done()
                    }
                    choice("FRAME GEN", "sparkles", "Turns 30 fps into up to 120 fps.\nSmoothest, with more delay.\nBest for everything else.") {
                        pipeline.applyPreset(1); done()
                    }
                }
            }
            Text("Move the mouse to the top for controls. Press ? for shortcuts, R to record or P for a screenshot.")
                .font(Theme.ui(11.5, .medium)).foregroundStyle(Color.white.opacity(0.6))
        }
        .overlay(alignment: .topLeading) {
            SoftButton(title: "Back", symbol: "chevron.left") { picker.welcomeStep = 0 }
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

// MARK: - Source picker

/// The cards on the source sheet.
enum SourceCard: Int, CaseIterable, Identifiable {
    case captureCard, playstation, xbox, pc, anyWindow, file
    var id: Int { rawValue }
    var title: String {
        switch self {
        case .captureCard: return "Capture card"
        case .playstation: return "PlayStation Remote Play"
        case .xbox: return "Xbox Remote Play / Cloud"
        case .pc: return "PC streaming"
        case .anyWindow: return "Any window or screen"
        case .file: return "Video file"
        }
    }
    var symbol: String {
        switch self {
        case .captureCard: return "gamecontroller.fill"
        case .playstation: return "logo.playstation"
        case .xbox: return "logo.xbox"
        case .pc: return "desktopcomputer"
        case .anyWindow: return "macwindow.on.rectangle"
        case .file: return "film"
        }
    }
    /// Cards whose content is a list of other apps' windows (needs screen-recording permission).
    var usesWindows: Bool { self != .captureCard && self != .file }
    var isRemotePlay: Bool { self == .playstation || self == .xbox || self == .pc }
}

/// Sheet state (no @State available): open card, search text, and the window waiting for a play-mode choice.
final class SourcePickerModel: ObservableObject {
    static let shared = SourcePickerModel()
    @Published var shown = false
    @Published var card: SourceCard?
    @Published var query = ""
    @Published var pendingWindow: UInt32?
    /// First-launch flow: 0 = pick a source, 1 = Direct / Frame gen.
    @Published var welcomeStep = 0
    /// Refreshes the window list while a window card is open. One shared timer, so view re-renders don't reset it.
    let ticker = Timer.publish(every: 3, on: .main, in: .common).autoconnect()

    func open(_ card: SourceCard? = nil) {
        self.card = card
        query = ""
        pendingWindow = nil
        shown = true
        UserDefaults.standard.set(true, forKey: "seenSourcePicker")
    }
    func close() {
        shown = false
        pendingWindow = nil
        query = ""
    }
    func pick(_ c: SourceCard) {
        if card != c { query = "" }
        card = c
        pendingWindow = nil
    }
}

/// Sorts detected windows into the remote-play cards. Only windows recognised as remote play are matched.
enum SourceMatch {
    static func card(for w: WindowSourceInfo) -> SourceCard? {
        guard let rp = w.remotePlay else { return nil }
        let hay = (rp + " " + w.appName + " " + w.bundleID + " " + w.title).lowercased()
        func has(_ words: [String]) -> Bool { words.contains { hay.contains($0) } }
        if has(["xbox", "greenlight", "xcloud", "xhome", "geforce"]) { return .xbox }
        if has(["moonlight", "steam", "parsec", "sunshine"]) { return .pc }
        if has(["playstation", "chiaki", "ps remote", "remoteplay", "remote play", "ps5", "ps4"]) { return .playstation }
        return nil
    }

    static func windows(_ all: [WindowSourceInfo], for c: SourceCard) -> [WindowSourceInfo] {
        all.filter { card(for: $0) == c }
    }

    /// Displays first, then remote-play windows, then everything else by app name. Filtered by the search text.
    static func sorted(_ all: [WindowSourceInfo], query: String) -> [WindowSourceInfo] {
        let q = query.trimmingCharacters(in: .whitespaces)
        let found = q.isEmpty ? all : all.filter {
            $0.appName.localizedCaseInsensitiveContains(q) || $0.title.localizedCaseInsensitiveContains(q)
                || ($0.remotePlay ?? "").localizedCaseInsensitiveContains(q)
        }
        func rank(_ w: WindowSourceInfo) -> Int { w.kind == .display ? 0 : (w.remotePlay != nil ? 1 : 2) }
        return found.sorted { a, b in
            rank(a) != rank(b) ? rank(a) < rank(b) : a.appName.localizedCaseInsensitiveCompare(b.appName) == .orderedAscending
        }
    }
}

/// How the current source is named and drawn in the top bar, settings and the no-signal screen.
enum SourceDisplay {
    static func selectedWindow(_ s: AppState) -> WindowSourceInfo? {
        guard let id = s.selectedWindowID else { return nil }
        return s.windowSources.first { $0.id == id }
    }

    static func symbol(for w: WindowSourceInfo) -> String {
        if w.kind == .display { return "display" }
        if w.remotePlay != nil { return "play.tv" }
        return "macwindow"
    }

    static func sizeText(_ size: CGSize) -> String {
        size.width > 0 && size.height > 0 ? "\(Int(size.width))×\(Int(size.height))" : ""
    }

    static func fileName(_ s: AppState) -> String? {
        s.filePath.map { URL(fileURLWithPath: $0).lastPathComponent }
    }

    /// Icon + short name for the top-bar chip.
    static func chip(_ s: AppState) -> (symbol: String, name: String) {
        switch s.sourceKind {
        case .captureCard:
            return ("gamecontroller.fill", s.videoDevices.first { $0.id == s.selectedVideoID }?.name ?? "No source")
        case .window, .display:
            if let w = selectedWindow(s) {
                return (symbol(for: w), w.remotePlay ?? (w.appName.isEmpty ? w.title : w.appName))
            }
            if s.sourceKind == .display { return ("display", "Display") }
            return ("macwindow", "Window")
        case .file:
            return ("film", fileName(s) ?? "Video file")
        }
    }

    /// Second line in Settings › Source.
    static func detailLine(_ s: AppState) -> String {
        switch s.sourceKind {
        case .captureCard:
            return s.signalInfo.isEmpty ? "Capture card over HDMI" : s.signalInfo
        case .window:
            var parts: [String] = []
            if let w = selectedWindow(s) {
                parts.append(w.remotePlay == nil ? "Window" : "Remote play")
                let size = sizeText(w.size)
                if !size.isEmpty { parts.append(size) }
            } else {
                parts.append("Window")
            }
            parts.append(s.overlayMode ? "Overlay" : "In Flux window")
            return parts.joined(separator: " · ")
        case .display:
            let size = selectedWindow(s).map { sizeText($0.size) } ?? ""
            return size.isEmpty ? "Whole display" : "Whole display · \(size)"
        case .file:
            return "Video file"
        }
    }

    /// The card that matches what's playing now (pre-selected when the sheet opens).
    static func activeCard(_ s: AppState) -> SourceCard {
        switch s.sourceKind {
        case .captureCard: return .captureCard
        case .file: return .file
        case .window, .display:
            if let w = selectedWindow(s), let c = SourceMatch.card(for: w) { return c }
            return .anyWindow
        }
    }

    /// No-signal wording for non-HDMI sources (nil = keep the capture-card wording).
    static func waitingText(_ s: AppState) -> String? {
        switch s.sourceKind {
        case .captureCard: return nil
        case .window: return "Waiting for \(chip(s).name). Keep its window open and not minimised."
        case .display: return "Waiting for the display picture."
        case .file: return "Opening the video…"
        }
    }
}

/// Download / web pages opened in the default browser.
enum SourceLinks {
    static let psRemotePlay = "https://remoteplay.dl.playstation.net/remoteplay/lang/en/index.html"
    static let chiakiNG = "https://github.com/streetpea/chiaki-ng/releases"
    static let xboxPlay = "https://www.xbox.com/play"
    static let greenlight = "https://github.com/unknownskl/greenlight/releases"
    static let moonlight = "https://moonlight-stream.org"
    static let steamLink = "https://store.steampowered.com/remoteplay"
    static func open(_ s: String) {
        if let url = URL(string: s) { NSWorkspace.shared.open(url) }
    }
}

/// Top-bar source chip: status dot, source icon and name. Click to open the source sheet.
struct SourceChip: View {
    @ObservedObject var state: AppState
    @ObservedObject var hover = HoverState.shared

    init(state: AppState) { self.state = state }

    var body: some View {
        let key = "source-chip"
        let hovered = hover.id == key
        let chip = SourceDisplay.chip(state)
        let live = state.stats.inFps > 1
        Button {
            state.showSettings = false
            SourcePickerModel.shared.open(SourceDisplay.activeCard(state))
        } label: {
            HStack(spacing: 6) {
                Circle()
                    .fill(live ? Theme.teal : Theme.orange)
                    .frame(width: 7, height: 7)
                    .shadow(color: live ? Theme.teal : Theme.orange, radius: 3)
                Image(systemName: chip.symbol)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(hovered ? Theme.mint : Color.white.opacity(0.75))
                Text(chip.name)
                    .font(Theme.ui(11.5, .semibold)).lineLimit(1)
                if state.maxActive && !state.cleanView {
                    Image(systemName: "bolt.fill").font(.system(size: 9.5, weight: .bold)).foregroundStyle(Theme.mint).help("Best quality is on")
                }
                Image(systemName: "chevron.down")
                    .font(.system(size: 8, weight: .bold))
                    .opacity(hovered ? 0.9 : 0.45)
            }
            .foregroundStyle(Color.white.opacity(hovered ? 0.95 : 0.8))
            .padding(.horizontal, 8)
            .frame(height: 26)
            .background(Capsule().fill(Color.white.opacity(hovered ? 0.1 : 0.001)))
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help(state.signalInfo.isEmpty ? "Change source" : "\(state.signalInfo). Click to change source.")
        .onHover { hover.set(key, $0) }
        .animation(.easeOut(duration: 0.12), value: hovered)
    }
}

/// The source sheet as an overlay (opened from the top-bar chip and Settings › Source).
struct SourcePickerHost: View {
    @ObservedObject var state: AppState
    let pipeline: Pipeline
    @ObservedObject var model = SourcePickerModel.shared

    init(state: AppState, pipeline: Pipeline) { self.state = state; self.pipeline = pipeline }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 32, style: .continuous)
        ZStack {
            if model.shown && !state.showWelcome {
                Color.black.opacity(0.5)
                    .ignoresSafeArea()
                    .onTapGesture { model.close() }
                    .transition(.opacity)
                VStack(alignment: .leading, spacing: 16) {
                    HStack(alignment: .center, spacing: 12) {
                        FluxOrb(size: 30)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("What do you want to play?")
                                .font(Theme.ui(20, .bold)).foregroundStyle(Color.white)
                            Text("Now playing from \(SourceDisplay.chip(state).name)")
                                .font(Theme.ui(12, .medium)).foregroundStyle(Color.white.opacity(0.6)).lineLimit(1)
                        }
                        Spacer(minLength: 8)
                        Button { model.close() } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(Color.white.opacity(0.9))
                        }
                        .buttonStyle(.glass)
                        .controlSize(.small)
                        .keyboardShortcut(.cancelAction)
                        .help("Close (Esc)")
                    }
                    SourcePickerContent(state: state, pipeline: pipeline) { _ in model.close() }
                }
                .padding(24)
                .frame(width: 720)
                .contentShape(shape)
                .onTapGesture { }          // taps on the sheet itself must not reach the dimmer behind it
                .glassPanel(shape, tint: 0.5)
                .transition(.scale(scale: 0.97).combined(with: .opacity))
            }
        }
        .animation(.spring(response: 0.34, dampingFraction: 0.86), value: model.shown)
    }
}

/// Card grid + detail area. Shared by the source sheet and the first-launch welcome.
struct SourcePickerContent: View {
    @ObservedObject var state: AppState
    let pipeline: Pipeline
    let onPicked: (SourceCard) -> Void
    @ObservedObject var model = SourcePickerModel.shared
    @ObservedObject var hover = HoverState.shared

    init(state: AppState, pipeline: Pipeline, onPicked: @escaping (SourceCard) -> Void) {
        self.state = state; self.pipeline = pipeline; self.onPicked = onPicked
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            GlassEffectContainer(spacing: 12) {
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)],
                          spacing: 12) {
                    ForEach(SourceCard.allCases) { c in card(c) }
                }
            }
            if let c = model.card {
                detail(c)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
            }
        }
        .animation(.spring(response: 0.34, dampingFraction: 0.84), value: model.card)
        .animation(.spring(response: 0.3, dampingFraction: 0.86), value: model.pendingWindow)
        .onAppear {
            if model.card?.usesWindows == true { pipeline.refreshWindowSources() }
        }
        .onReceive(model.ticker) { _ in
            if let c = model.card, c.usesWindows, model.pendingWindow == nil, state.screenPermission {
                pipeline.refreshWindowSources()
            }
        }
    }

    // MARK: Cards

    private func subtitle(_ c: SourceCard) -> String {
        switch c {
        case .captureCard:
            let name = state.videoDevices.first { $0.id == state.selectedVideoID }?.name ?? state.videoDevices.first?.name
            guard let name else { return "Xbox, PS5 or any console over HDMI" }
            return state.signalInfo.isEmpty ? name : name + "\n" + state.signalInfo
        case .playstation: return "PS Remote Play or chiaki-ng"
        case .xbox: return "Greenlight or xbox.com/play"
        case .pc: return "Moonlight (Sunshine) or Steam Link"
        case .anyWindow: return "Any app window or a whole display"
        case .file: return SourceDisplay.fileName(state) ?? "Play a clip or recording"
        }
    }

    private func badge(_ text: String, _ color: Color) -> some View {
        Text(text)
            .font(Theme.ui(8.5, .bold)).tracking(0.6)
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .frame(height: 16)
            .background(Capsule().fill(color.opacity(0.16)))
    }

    private func card(_ c: SourceCard) -> some View {
        let key = "src-card-\(c.rawValue)"
        let hovered = hover.id == key
        let selected = model.card == c
        let active = SourceDisplay.activeCard(state) == c
        let open = c.isRemotePlay ? SourceMatch.windows(state.windowSources, for: c).count : 0
        let shape = RoundedRectangle(cornerRadius: 18, style: .continuous)
        let tint = selected ? Theme.periwinkle.opacity(0.5) : (hovered ? Theme.periwinkle.opacity(0.32) : Theme.navy.opacity(0.3))
        return Button {
            model.pick(c)
            if c.usesWindows { pipeline.refreshWindowSources() }
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .top, spacing: 4) {
                    Image(systemName: c.symbol)
                        .font(.system(size: 19, weight: .semibold))
                        .foregroundStyle(selected || hovered ? AnyShapeStyle(Theme.logo) : AnyShapeStyle(Color.white.opacity(0.85)))
                        .frame(height: 24)
                    Spacer(minLength: 4)
                    if active {
                        badge("IN USE", Theme.mint)
                    } else if open > 0 {
                        badge("\(open) OPEN", Theme.tealP)
                    }
                }
                Text(c.title)
                    .font(Theme.ui(14, .bold)).foregroundStyle(Color.white)
                    .lineLimit(1).minimumScaleFactor(0.8)
                Text(subtitle(c))
                    .font(Theme.ui(11, .medium)).foregroundStyle(Color.white.opacity(0.65))
                    .lineLimit(2).multilineTextAlignment(.leading)
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .frame(height: 84, alignment: .topLeading)
            .padding(14)
            .glassEffect(Glass.regular.tint(tint).interactive(), in: shape)
            .overlay(shape.strokeBorder(selected ? Theme.tealP.opacity(0.7) : Color.white.opacity(hovered ? 0.16 : 0.06), lineWidth: 1))
            .scaleEffect(hovered && !selected ? 1.015 : 1)
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .help(c.title)
        .onHover { hover.set(key, $0) }
        .animation(.easeOut(duration: 0.14), value: hovered)
    }

    // MARK: Detail area

    private func detail(_ c: SourceCard) -> some View {
        let shape = RoundedRectangle(cornerRadius: 20, style: .continuous)
        return VStack(alignment: .leading, spacing: 12) {
            if let id = model.pendingWindow, let w = state.windowSources.first(where: { $0.id == id }) {
                playModeChooser(w)
            } else {
                switch c {
                case .captureCard: captureDetail
                case .playstation, .xbox, .pc: remoteDetail(c)
                case .anyWindow: anyWindowDetail
                case .file: fileDetail
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(shape.fill(Color.black.opacity(0.2)))      // plain fill, not glass: glass behind text would cover it
        .overlay(shape.strokeBorder(Color.white.opacity(0.06), lineWidth: 1))
    }

    private func detailTitle(_ title: String, _ symbol: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: symbol).font(.system(size: 13, weight: .semibold)).foregroundStyle(Theme.logo)
            Text(title).font(Theme.ui(14, .bold)).foregroundStyle(Color.white)
        }
    }

    private func infoLine(_ label: String, _ value: String, color: Color = Color.white.opacity(0.92)) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .font(Theme.ui(11, .medium)).foregroundStyle(Color.white.opacity(0.55))
                .frame(width: 52, alignment: .leading)
            Text(value)
                .font(Theme.ui(12, .semibold)).foregroundStyle(color).lineLimit(1)
        }
    }

    private var permissionPill: some View {
        let ok = state.screenPermission
        let color = ok ? Theme.mint : Theme.lavender
        return HStack(spacing: 4) {
            Image(systemName: ok ? "checkmark.shield.fill" : "exclamationmark.shield.fill").font(.system(size: 10, weight: .semibold))
            Text(ok ? "Screen access on" : "No screen access").font(Theme.ui(10.5, .semibold))
        }
        .foregroundStyle(color)
        .padding(.horizontal, 8)
        .frame(height: 22)
        .background(Capsule().fill(color.opacity(0.14)))
        .help(ok ? "Screen recording is allowed" : "Flux needs screen recording permission to see other apps' windows")
    }

    private var permissionBanner: some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        return HStack(spacing: 12) {
            Image(systemName: "lock.shield").font(.system(size: 18, weight: .semibold)).foregroundStyle(Theme.lavender)
            VStack(alignment: .leading, spacing: 2) {
                Text("Screen recording permission needed")
                    .font(Theme.ui(12.5, .semibold)).foregroundStyle(Color.white)
                Text("Flux needs it to see other apps' windows. macOS may ask you to reopen Flux after you allow it.")
                    .font(Theme.ui(11, .regular)).foregroundStyle(Color.white.opacity(0.65))
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            BigButton(title: "Allow", symbol: "lock.open.fill", hot: false) { pipeline.requestScreenPermission() }
                .frame(width: 120)
        }
        .padding(12)
        .background(shape.fill(Theme.lavender.opacity(0.14)))
        .overlay(shape.strokeBorder(Theme.lavender.opacity(0.35), lineWidth: 1))
    }

    private func windowHeader(_ title: String, _ symbol: String) -> some View {
        HStack(spacing: 8) {
            detailTitle(title, symbol)
            Spacer(minLength: 8)
            permissionPill
            SoftButton(title: "Refresh", symbol: "arrow.clockwise") { pipeline.refreshWindowSources() }
        }
    }

    private func isCurrent(_ w: WindowSourceInfo) -> Bool {
        (state.sourceKind == .window || state.sourceKind == .display) && state.selectedWindowID == w.id
    }

    private func windowList(_ list: [WindowSourceInfo]) -> some View {
        ScrollView {
            VStack(spacing: 4) {
                ForEach(list) { w in
                    WindowSourceRow(info: w, current: isCurrent(w)) { choose(w) }
                }
            }
        }
        .scrollIndicators(.never)
        .frame(height: min(CGFloat(list.count) * 48, 200))
    }

    /// Displays play straight away; windows ask overlay vs Flux window first.
    private func choose(_ w: WindowSourceInfo) {
        if w.kind == .display {
            confirm(w, overlay: false)
        } else {
            model.pendingWindow = w.id
        }
    }

    private func confirm(_ w: WindowSourceInfo, overlay: Bool) {
        let picked = model.card ?? .anyWindow
        pipeline.selectWindowSource(w.id)
        pipeline.setOverlayMode(overlay)
        model.pendingWindow = nil
        onPicked(picked)
    }

    // Capture card
    @ViewBuilder private var captureDetail: some View {
        let device = state.videoDevices.first { $0.id == state.selectedVideoID }?.name ?? state.videoDevices.first?.name
        let live = state.sourceKind == .captureCard && state.stats.inFps > 1
        let signal = !state.signalInfo.isEmpty ? state.signalInfo : (live ? "Receiving \(Int(state.stats.inFps.rounded())) fps" : "No signal yet")
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                detailTitle("Capture card", "gamecontroller.fill")
                infoLine("Device", device ?? "No capture card found", color: device == nil ? Theme.lavender : Color.white.opacity(0.92))
                infoLine("Signal", signal, color: live || !state.signalInfo.isEmpty ? Theme.mint : Theme.lavender)
                if state.videoDevices.count > 1 {
                    Picker("", selection: Binding(get: { state.selectedVideoID ?? "" }, set: { pipeline.selectVideoDevice($0) })) {
                        ForEach(state.videoDevices) { Text($0.name).tag($0.id) }
                    }
                    .labelsHidden()
                    .controlSize(.small)
                    .frame(width: 220)
                }
            }
            Spacer(minLength: 8)
            VStack(alignment: .leading, spacing: 8) {
                Text("CONSOLE").font(Theme.ui(9.5, .bold)).tracking(0.8).foregroundStyle(Color.white.opacity(0.5))
                PillPicker(options: [(0, "Auto"), (1, "Xbox"), (2, "PS5")], selection: state.consoleProfile) { pipeline.setConsoleProfile($0) }
                BigButton(title: "Use capture card", symbol: "checkmark", hot: false) {
                    pipeline.selectCaptureCard()
                    onPicked(.captureCard)
                }
            }
            .frame(width: 228)
        }
        SettingsPanel.Hint("PS5: turn off HDCP in Settings › System › HDMI, or the picture stays black. Xbox: use 60 Hz, with HDR and VRR off.")
    }

    // Remote play cards
    private func remoteHint(_ c: SourceCard) -> String {
        switch c {
        case .playstation:
            return "For the best picture, set Remote Play to 1080p and frame rate High (60 fps), and use a wired network if you can. Play in overlay keeps your controller working in Remote Play."
        case .xbox:
            return "Set the stream to 1080p. You can also use xbox.com/play in Safari or Chrome. If the browser isn't listed here, pick its window under Any window or screen."
        default:
            return "Stream at 60 fps from your PC and Flux can show up to 120 fps. Play in overlay keeps your controller working in Moonlight or Steam Link."
        }
    }

    private func emptyRemote(_ c: SourceCard) -> some View {
        let text: String
        switch c {
        case .playstation: text = "Open PS Remote Play or chiaki-ng, start streaming, then pick its window."
        case .xbox: text = "Start a game in Greenlight or at xbox.com/play, then pick its window."
        default: text = "Start streaming in Moonlight or Steam Link, then pick its window."
        }
        return HStack(spacing: 12) {
            Image(systemName: "play.tv").font(.system(size: 20, weight: .semibold)).foregroundStyle(Theme.tealP.opacity(0.85))
            VStack(alignment: .leading, spacing: 2) {
                Text("No stream window found yet")
                    .font(Theme.ui(12.5, .semibold)).foregroundStyle(Color.white)
                Text(text)
                    .font(Theme.ui(11.5, .regular)).foregroundStyle(Color.white.opacity(0.65))
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color.white.opacity(0.04)))
    }

    private func linksRow(_ c: SourceCard) -> some View {
        HStack(spacing: 8) {
            switch c {
            case .playstation:
                SoftButton(title: "Get PS Remote Play", symbol: "arrow.down.circle") { SourceLinks.open(SourceLinks.psRemotePlay) }
                SoftButton(title: "Get chiaki-ng", symbol: "arrow.down.circle") { SourceLinks.open(SourceLinks.chiakiNG) }
            case .xbox:
                SoftButton(title: "Open xbox.com/play", symbol: "safari") { SourceLinks.open(SourceLinks.xboxPlay) }
                SoftButton(title: "Get Greenlight", symbol: "arrow.down.circle") { SourceLinks.open(SourceLinks.greenlight) }
            case .pc:
                SoftButton(title: "Get Moonlight", symbol: "arrow.down.circle") { SourceLinks.open(SourceLinks.moonlight) }
                SoftButton(title: "Get Steam Link", symbol: "arrow.down.circle") { SourceLinks.open(SourceLinks.steamLink) }
            default:
                EmptyView()
            }
            Spacer(minLength: 0)
        }
    }

    @ViewBuilder private func remoteDetail(_ c: SourceCard) -> some View {
        let list = SourceMatch.windows(state.windowSources, for: c)
        windowHeader(c.title, c.symbol)
        if !state.screenPermission {
            permissionBanner
        } else if list.isEmpty {
            emptyRemote(c)
        } else {
            windowList(list)
        }
        linksRow(c)
        SettingsPanel.Hint(remoteHint(c))
    }

    // Any window or screen
    private var searchField: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(Color.white.opacity(0.55))
            TextField("Search apps and windows", text: $model.query)
                .textFieldStyle(.plain)
                .font(Theme.ui(12, .medium))
                .foregroundStyle(Color.white)
            if !model.query.isEmpty {
                Button { model.query = "" } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.white.opacity(0.5))
                }
                .buttonStyle(.plain)
                .help("Clear search")
            }
        }
        .padding(.horizontal, 12)
        .frame(height: 30)
        .background(Capsule().fill(Color.black.opacity(0.22)))
        .overlay(Capsule().strokeBorder(Color.white.opacity(0.08), lineWidth: 1))
    }

    @ViewBuilder private var anyWindowDetail: some View {
        let list = SourceMatch.sorted(state.windowSources, query: model.query)
        windowHeader("Any window or screen", "macwindow.on.rectangle")
        if !state.screenPermission {
            permissionBanner
        } else {
            searchField
            if list.isEmpty {
                Text(model.query.isEmpty ? "No windows found. Open the app you want to play, then press Refresh."
                                         : "Nothing matches “\(model.query)”.")
                    .font(Theme.ui(11.5, .medium))
                    .foregroundStyle(Color.white.opacity(0.6))
                    .padding(.vertical, 8)
            } else {
                windowList(list)
            }
        }
        SettingsPanel.Hint("Pick a display to capture the whole screen. Remote play apps also have their own cards above.")
    }

    // Video file
    private func chooseFile() {
        let panel = NSOpenPanel()
        panel.title = "Choose a video"
        panel.prompt = "Play"
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie]
        if panel.runModal() == .OK, let url = panel.url {
            pipeline.openVideoFile(url)
            onPicked(.file)
        }
    }

    @ViewBuilder private var fileDetail: some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                detailTitle("Video file", "film")
                infoLine("Playing", SourceDisplay.fileName(state) ?? "Nothing open")
            }
            Spacer(minLength: 8)
            VStack(alignment: .trailing, spacing: 8) {
                BigButton(title: "Choose file…", symbol: "folder", hot: false) { chooseFile() }
                if state.filePath != nil {
                    SoftButton(title: "Close file", symbol: "xmark") { pipeline.closeVideoFile() }
                }
            }
            .frame(width: 200)
        }
        SettingsPanel.Hint("Plays MP4, MOV and M4V. Useful for trying frame generation on a recorded clip.")
    }

    // Overlay vs Flux window
    private func playModeChooser(_ w: WindowSourceInfo) -> some View {
        let app = w.remotePlay ?? (w.appName.isEmpty ? "the app" : w.appName)
        let remote = w.remotePlay != nil
        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Button { model.pendingWindow = nil } label: {
                    Image(systemName: "chevron.left").font(.system(size: 11, weight: .bold)).foregroundStyle(Color.white.opacity(0.9))
                }
                .buttonStyle(.glass)
                .controlSize(.small)
                .help("Back to the list")
                VStack(alignment: .leading, spacing: 2) {
                    Text("How do you want to play it?")
                        .font(Theme.ui(14, .bold)).foregroundStyle(Color.white)
                    Text([w.appName, w.title, SourceDisplay.sizeText(w.size)].filter { !$0.isEmpty }.joined(separator: " · "))
                        .font(Theme.ui(11, .medium)).foregroundStyle(Color.white.opacity(0.6))
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 8)
                permissionPill
            }
            GlassEffectContainer(spacing: 12) {
                HStack(spacing: 12) {
                    modeCard("Play in overlay", "rectangle.on.rectangle",
                             "Flux draws on top of \(app). Your controller keeps working in that app.",
                             recommended: remote) { confirm(w, overlay: true) }
                    modeCard("Play in Flux window", "macwindow",
                             "The picture plays in Flux's own window. Your controller may only work while \(app) is in front.",
                             recommended: !remote) { confirm(w, overlay: false) }
                }
            }
        }
    }

    private func modeCard(_ title: String, _ symbol: String, _ text: String, recommended: Bool,
                          _ action: @escaping () -> Void) -> some View {
        let key = "src-mode-" + title
        let hovered = hover.id == key
        let shape = RoundedRectangle(cornerRadius: 18, style: .continuous)
        let tint = hovered ? Theme.periwinkle.opacity(0.45) : (recommended ? Theme.periwinkle.opacity(0.3) : Theme.navy.opacity(0.3))
        return Button(action: action) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Image(systemName: symbol).font(.system(size: 18, weight: .semibold)).foregroundStyle(Theme.logo)
                    Spacer(minLength: 4)
                    if recommended { badge("RECOMMENDED", Theme.mint) }
                }
                Text(title).font(Theme.ui(15, .bold)).foregroundStyle(Color.white)
                Text(text)
                    .font(Theme.ui(11.5, .medium)).foregroundStyle(Color.white.opacity(0.75))
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(14)
            .glassEffect(Glass.regular.tint(tint).interactive(), in: shape)
            .overlay(shape.strokeBorder(recommended ? Theme.tealP.opacity(0.55) : Color.white.opacity(hovered ? 0.16 : 0.06), lineWidth: 1))
            .scaleEffect(hovered ? 1.015 : 1)
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { hover.set(key, $0) }
        .animation(.easeOut(duration: 0.14), value: hovered)
    }
}

/// One row in a window list: icon, app name (+ remote-play tag), title, size.
struct WindowSourceRow: View {
    let info: WindowSourceInfo
    let current: Bool
    let action: () -> Void
    @ObservedObject var hover = HoverState.shared

    init(info: WindowSourceInfo, current: Bool, action: @escaping () -> Void) {
        self.info = info; self.current = current; self.action = action
    }

    var body: some View {
        let key = "winrow-\(info.id)"
        let hovered = hover.id == key
        let shape = RoundedRectangle(cornerRadius: 12, style: .continuous)
        let name = info.appName.isEmpty ? (info.kind == .display ? "Display" : "Window") : info.appName
        Button(action: action) {
            HStack(spacing: 12) {
                Image(systemName: SourceDisplay.symbol(for: info))
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(current ? Theme.mint : Theme.tealP)
                    .frame(width: 22)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(name).font(Theme.ui(12.5, .semibold)).foregroundStyle(Color.white).lineLimit(1)
                        if let rp = info.remotePlay {
                            Text(rp.uppercased())
                                .font(Theme.ui(8.5, .bold)).tracking(0.5)
                                .foregroundStyle(Theme.mint)
                                .padding(.horizontal, 6).frame(height: 15)
                                .background(Capsule().fill(Theme.mint.opacity(0.14)))
                                .lineLimit(1)
                        }
                    }
                    Text(info.title.isEmpty ? (info.kind == .display ? "Whole screen" : "Untitled") : info.title)
                        .font(Theme.ui(11, .regular)).foregroundStyle(Color.white.opacity(0.6))
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 8)
                Text(SourceDisplay.sizeText(info.size))
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(Color.white.opacity(0.55))
                if current {
                    Image(systemName: "checkmark.circle.fill").font(.system(size: 13)).foregroundStyle(Theme.mint)
                } else {
                    Image(systemName: "chevron.right").font(.system(size: 10, weight: .bold)).foregroundStyle(Color.white.opacity(hovered ? 0.7 : 0.3))
                }
            }
            .padding(.horizontal, 12)
            .frame(height: 44)
            .background(shape.fill(current ? Theme.tealP.opacity(0.18) : Color.white.opacity(hovered ? 0.09 : 0.04)))
            .overlay(shape.strokeBorder(current ? Theme.tealP.opacity(0.5) : Color.white.opacity(hovered ? 0.14 : 0.05), lineWidth: 1))
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { hover.set(key, $0) }
        .animation(.easeOut(duration: 0.12), value: hovered)
    }
}
