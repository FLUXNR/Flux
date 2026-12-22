import Foundation
import CoreGraphics
import Combine

enum FrameGenMode: Int, CaseIterable, Identifiable {
    static var uiOrder: [FrameGenMode] { [.off, .auto, .fps40, .x2, .x3, .x4] }
    case auto = 0, off = 1, x2 = 2, x3 = 3, x4 = 4, fps40 = 40
    var id: Int { rawValue }
    var label: String { self == .auto ? "Auto" : self == .off ? "Off" : self == .fps40 ? "40" : "\(rawValue)×" }
    /// Number of generated frames between two real frames.
    var generatedCount: Int { rawValue - 1 }
}

struct DeviceOption: Identifiable, Hashable {
    let id: String      // AVCaptureDevice.uniqueID
    let name: String
}

struct FormatOption: Identifiable, Hashable {
    let id: Int         // index into device.formats
    let label: String
}

struct StatsSnapshot {
    var signalFps: Double = 0, inFps: Double = 0, outFps: Double = 0, genMs: Double = 0, genMaxMs: Double = 0, delayMs: Double = 0
    var late = 0, skipped = 0
    var inSize = "", outSize = "", mode = "", error: String? = nil
}

/// UI-facing state. Only mutated on the main thread.
final class AppState: ObservableObject {
    @Published var videoDevices: [DeviceOption] = []
    @Published var audioDevices: [DeviceOption] = []
    @Published var formats: [FormatOption] = []
    @Published var selectedVideoID: String?
    @Published var selectedAudioID: String?      // nil = no audio
    @Published var selectedFormat: Int?
    @Published var frameGen: FrameGenMode = .auto
    @Published var maxFrameGen: FrameGenMode = .x4
    @Published var upscale = false
    @Published var upscaleAvailable = true
    @Published var bufferMs: Double = 1
    @Published var captureFPS: Int = 60          // capture the full signal; repeats are skipped
    @Published var skipRepeats = true
    @Published var engine: Int = 0               // 0 = GPU (fast), 1 = Apple ML
    @Published var genScale: Double = 0.5        // resolution frame generation runs at
    @Published var deband = false                 // smooth out colour banding (10-bit output)
    @Published var autoLevels: Bool = UserDefaults.standard.object(forKey: "autoLevels") as? Bool ?? true
    @Published var contrast: Double = UserDefaults.standard.object(forKey: "contrast") as? Double ?? 1.0
    @Published var saturation: Double = UserDefaults.standard.object(forKey: "saturation") as? Double ?? 1.1
    @Published var perfMode: Int = UserDefaults.standard.integer(forKey: "perfMode")   // 0 auto, 1 max, 2 efficient
    @Published var onAC = true
    @Published var maxActive = false
    @Published var hudAuto: Bool = UserDefaults.standard.object(forKey: "hudAuto") as? Bool ?? true
    @Published var hudPreset: Bool = UserDefaults.standard.object(forKey: "hudPreset") as? Bool ?? true
    @Published var videoRect: CGRect = .zero
    let zoneEditor = ZoneEditorModel()
    @Published var artifactGuard: Int = UserDefaults.standard.object(forKey: "artifactGuard") as? Int ?? 1   // 0 low, 1 medium, 2 high
    @Published var cleanView = false
    @Published var cleanRes: Int = max(0, min(2, UserDefaults.standard.object(forKey: "cleanRes") as? Int ?? 2))   // 0 1080p, 1 1440p, 2 4K (clamped: indexes Pipeline.cleanSizes)
    @Published var recording = false
    @Published var recordStart: Date?
    @Published var showHelp = false
    @Published var replayEnabled: Bool = UserDefaults.standard.object(forKey: "replayEnabled") as? Bool ?? true
    @Published var replaySeconds: Int = UserDefaults.standard.object(forKey: "replaySeconds") as? Int ?? 30
    @Published var showWelcome: Bool = !UserDefaults.standard.bool(forKey: "seenWelcome")
    @Published var settingsTab: Int = 0
    @Published var activePreset: Int = UserDefaults.standard.object(forKey: "activePreset") as? Int ?? -1
    @Published var cleanColor: Bool = UserDefaults.standard.object(forKey: "cleanColor") as? Bool ?? true
    @Published var cleanSharpen: Int = UserDefaults.standard.object(forKey: "cleanSharpen") as? Int ?? 1   // 0 off, 1 light, 2 strong            // direct capture-card view: no processing, lowest latency
    @Published var latencyMode: Int = UserDefaults.standard.integer(forKey: "latencyMode")   // 0 low lag, 1 smooth
    @Published var scaling: Int = UserDefaults.standard.integer(forKey: "scaling")   // 0 fit, 1 fill, 2 stretch
    @Published var fillAmount: Double = UserDefaults.standard.object(forKey: "fillAmount") as? Double ?? 0.6
    var fill: Bool { scaling != 0 }         // extra latency buffer on top of the frame-gen delay
    @Published var volume: Float = 1.0
    @Published var showStats = true
    @Published var showControls = true
    @Published var showSettings = false
    /// Where the stats box sits (offset from its bottom-left home). Remembered between launches.
    @Published var statsOffset: CGSize = {
        let d = UserDefaults.standard
        return CGSize(width: d.double(forKey: "statsX"), height: d.double(forKey: "statsY"))
    }()
    var statsDragStart: CGSize = .zero
    var statsDragging = false
    func saveStatsOffset() {
        UserDefaults.standard.set(statsOffset.width, forKey: "statsX")
        UserDefaults.standard.set(statsOffset.height, forKey: "statsY")
    }
    @Published var statsText = ""
    @Published var stats = StatsSnapshot()
    /// Short notice shown as a small pill at the top. Clears itself after a few seconds.
    @Published var statusMessage = "" {
        didSet {
            guard !statusMessage.isEmpty else { return }
            toastToken += 1
            let token = toastToken
            DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
                if let self, self.toastToken == token { self.statusMessage = "" }
            }
        }
    }
    private var toastToken = 0
}
