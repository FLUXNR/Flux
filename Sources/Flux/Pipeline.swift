import AVFoundation
import AppKit
import CoreMedia
import CoreVideo
import QuartzCore
import VideoToolbox

/// capture device → (frame generation / upscaling) → paced display.
final class Pipeline: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate {
    private let state: AppState
    let syncedAudio = SyncedAudio()
    private let display: FrameDisplay
    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let audioPreview = AVCaptureAudioPreviewOutput()
    private let queue = DispatchQueue(label: "flux.pipeline", qos: .userInteractive)
    private let sessionQueue = DispatchQueue(label: "flux.session")
    private let generator = FrameGenerator()

    private var videoDevice: AVCaptureDevice?
    private var formatIndex: Int?            // session-queue confined
    private var videoInput: AVCaptureDeviceInput?
    private var audioInput: AVCaptureDeviceInput?

    // Confined to `queue`
    private var mode: FrameGenMode = .auto
    private var displayHz: Double = 60
    /// Output multiplier. Auto matches the display, e.g. 30 fps → 120 on a 120 Hz screen. Smooth mode caps at 2×, since
    /// every interpolated phase needs its own motion search.
    private var mult: Int {
        let cap = thermalCritical ? 2 : 4            // thermal .critical: lightest frame gen
        guard mode == .auto else { return mode == .fps40 ? mode.rawValue : min(mode.rawValue, cap) }
        let m: Int
        if autoMult > 0 { m = min(autoMult, cap) } else {
            let inFps = 1.0 / max(frameInterval, 0.004)
            let ratio = displayHz / inFps
            m = ratio.isFinite ? max(2, min(cap, Int(ratio.rounded()))) : 2     // Int(.nan/.infinity) traps
        }
        return lowLagActive ? m : 2
    }
    // Auto multiplier with hysteresis (queue-confined). A 30 fps game with repeats skipped has frame gaps that alternate
    // between 33 and 50 ms, so deciding on every frame would flip the multiplier every few seconds.
    private var autoMult = 0                     // 0 = not chosen yet (`mult` estimates it from frameInterval)
    private var autoMultCandidate = 0
    private var autoMultSince: Double = 0
    private var uniqueTimes: [Double] = []       // PTS (s) of the unique frames of the last second

    /// Largest multiplier whose output fits the display. Steps up only when the bigger one fits with 2 % slack for
    /// 1.5 s; steps down when the current one overshoots the display by > 10 % for 0.4 s. Input rate = unique frames
    /// counted over a 1 s window (robust to the alternating gaps of a 30 fps game in a 60 Hz signal).
    private func updateAutoMult(_ pts: CMTime) {
        let t = pts.seconds
        guard t.isFinite else { return }
        if let last = uniqueTimes.last, t <= last || t - last > 1.0 { uniqueTimes.removeAll(keepingCapacity: true) }
        uniqueTimes.append(t)
        var drop = 0
        while drop < uniqueTimes.count - 2 && t - uniqueTimes[drop] > 1.0 { drop += 1 }
        if drop > 0 { uniqueTimes.removeFirst(drop) }
        let span = t - uniqueTimes[0]
        let inFps = (uniqueTimes.count >= 8 && span >= 0.25) ? Double(uniqueTimes.count - 1) / span
                                                              : 1.0 / max(frameInterval, 0.004)
        let hz = displayHz
        var target = 2
        if inFps * 4 <= hz * 1.02 { target = 4 } else if inFps * 3 <= hz * 1.02 { target = 3 }
        let cur = autoMult > 0 ? autoMult : target
        var want = cur
        if target > cur || inFps * Double(cur) > hz * 1.10 { want = target }
        if autoMult == 0 { autoMult = want; autoMultCandidate = 0; return }
        if want == cur { autoMultCandidate = 0; return }
        if want != autoMultCandidate { autoMultCandidate = want; autoMultSince = t; return }
        if t - autoMultSince >= (want < cur ? 0.4 : 1.5) {
            autoMult = want; autoMultCandidate = 0
            vlog("auto multiplier \(cur)× → \(want)× (\(Int(inFps.rounded())) fps on \(Int(hz)) Hz)")
        }
    }
    private var upscale = false
    private var bufferMs: Double = 1
    private var lastShown: (pb: CVPixelBuffer, pts: CMTime)?
    private var pending: (pb: CVPixelBuffer, pts: CMTime)?
    private var busy = false
    private var frameInterval: Double = 1.0 / 30.0
    private var lastInputPTS = CMTime.invalid
    private var appliedDelay: Double = -1
    private var generatorError: String?
    private var lagPeakMs: Double = 45      // capture → frame-gen-done latency, peak-held; starts safe and settles over a few seconds
    private var statArrival: Double = 0
    private var statArrivalN = 0
    private var copySession: VTPixelTransferSession?
    private var copyPool: CVPixelBufferPool?
    private var copyKey = ""
    // Repeated-frame detection (30 fps games inside a 60 Hz signal)
    var skipRepeats = true
    private var lastSignature: [UInt8] = []
    private var lastUniquePTS = CMTime.invalid
    private var statRepeats = 0
    private var diffLogCount = 0
    private var levelCounter = 0
    private var levelCounter2 = 0
    // Picture + latency settings (queue-confined)
    private var post = PostSettings()
    private var autoLevels = true
    private var levelBlack: Double = -1
    private var levelWhite: Double = -1
    private var lowLag = true
    private var ultra = false
    private var lagRecent: [Double] = []
    private var genLagRecent: [Double] = []   // capture → predicted-frames-ready latencies
    // stats
    private var statInput = 0
    private var statSkipped = 0
    private var statLateSkipped = 0
    private var statProcTotal: Double = 0
    private var statProcCount = 0
    private var statProcMax: Double = 0
    private var statQueueTotal: Double = 0      // submit→callback time not spent executing (work-queue wait, hops)
    private var gpuModeEMA: [Double] = [0, 0]   // generation GPU span, smoothed, per quality mode: [normal, max]
    private var statSize = ""
    private var statOutSize = ""
    /// "W×H" labels, rebuilt only when the size changes.
    private struct SizeLabel {
        var w = 0, h = 0, text = ""
        mutating func update(_ pb: CVPixelBuffer) {
            let nw = CVPixelBufferGetWidth(pb), nh = CVPixelBufferGetHeight(pb)
            if nw != w || nh != h { w = nw; h = nh; text = "\(nw)×\(nh)" }
        }
    }
    private var inLabel = SizeLabel()
    private var outLabel = SizeLabel()
    private var statsTimer: DispatchSourceTimer?
    private var lastStatsTime = CACurrentMediaTime()
    // Stability (confined to `queue` unless noted)
    private var genToken = 0                      // bumped by resetStream(); stale generator callbacks are ignored
    private var busySince: Double = 0
    private var lastResetAt: Double = 0           // watchdog grace: engines/VT sessions can take seconds to start
    private var lastInputAt: Double = 0           // last stats tick that saw video from the card (repeats included)
    private var lastEnqueueAt = CACurrentMediaTime()
    private var watchdogRecoveries = 0
    private var watchdogLastAt: Double = 0
    private var recentRecoveries: [Double] = []
    private var generatorErrorAt: Double = 0      // when the current generatorError was first seen (0 = none)
    private var generatorRetries = 0
    private var lastRetryAt: Double = 0
    private var genFailStreak = 0                 // consecutive low-lag / 40 fps generation failures
    private var genFailTotal = 0
    private var thermalCritical = false
    private var lastCleanDrawn = 0
    private var cleanStallSince: Double = 0
    private var thermalLevel = 0                  // main: 0 ok, 1 serious, 2 critical
    private var sessionRestarts = 0               // session queue
    private var consecutiveRestarts = 0           // session queue
    private var sessionRestartPending = false     // session queue
    private let mainBeat = Heartbeat()
    private let queueBeat = Heartbeat()
    private var hangTimer: DispatchSourceTimer?
    private var mainBeatTimer: Timer?
    private let hangQueue = DispatchQueue(label: "flux.hangcheck", qos: .utility)

    private let displayView: DisplayView
    private var captureFPS = 30
    // Console, HDR and colour range. Queue-confined.
    private let colorStage = ColorStage()
    private let signal = SignalMonitor()
    private var colorPolicy = ColorPolicy()
    private var colorDecision = ColorDecision()
    private var edrAvailable = false
    private var userContrast: Float = 1
    private var lastSignalInfo = ""
    private var hdrHintShown = false

    init(state: AppState, displayView: DisplayView) {
        self.state = state
        self.displayView = displayView
        self.display = FrameDisplay(layer: displayView.displayLayer, sync: syncedAudio)
        super.init()
        generator.scale = state.genScale
        captureFPS = state.captureFPS
        displayView.scaling = DisplayView.Scaling(rawValue: state.scaling) ?? .fit
        syncedAudio.volume = state.volume
        // The capture card delivers sound ~80–100 ms after its picture, later than frame gen shows the picture, so the best
        // sync is to play audio the moment it arrives. The preview output does that in every mode; the synced player stays off.
        syncedAudio.setEnabled(false)
        post.deband = state.deband
        streamCleanup.level = max(0, min(3, state.cleanup))
        streamCleanup.antiFlicker = state.antiFlicker
        cleanupAutoBinding = CleanupAuto.bind(state) { [weak self] kind in self?.sourceKindChanged(kind) }
        post.contrast = Float(state.contrast)
        post.saturation = Float(state.saturation)
        autoLevels = state.autoLevels
        lowLag = state.latencyMode != 1
        cleanColor = state.cleanColor
        cleanSharpen = state.cleanSharpen
        ultra = state.latencyMode == 2
        displayView.fillAmount = CGFloat(state.fillAmount)
        replay.seconds = state.replaySeconds
        replay.enabled = state.replayEnabled
        vlog("replay: enabled=\(state.replayEnabled) seconds=\(state.replaySeconds)")
        display.onShown = { [weak self] pb, pts, isReal in
            guard let self else { return }
            if self.recorder.isRecording { self.recorder.appendVideo(pb, pts: pts) }   // clips: exactly what is shown
            if isReal { self.replay.appendVideo(pb, pts: pts) }                       // replays: the real game frames
        }
        recorder.onFailure = { [weak self] msg in      // main queue: recorder stopped itself (writer failed / disk full)
            guard let self else { return }
            self.state.recording = false; self.state.recordStart = nil
            self.state.statusMessage = msg
        }
        displayView.onVideoRect = { [weak state] r in
            DispatchQueue.main.async { if let state, state.videoRect != r { state.videoRect = r } }
        }
        state.zoneEditor.onCommit = { [weak self] _ in self?.updateHUD() }
        generator.strictness = Self.strictness(state.artifactGuard)
        updateHUD()
        colorPolicy = ColorPolicy(console: state.consoleProfile, hdrMode: state.hdrMode, colorRange: state.colorRange)
        signal.consoleProfile = state.consoleProfile
        userContrast = Float(state.contrast)
        display.colorStage = colorStage
    }

    // MARK: Lifecycle

    func start() {
        let caps = FrameGenerator.capabilities()
        vlog("caps fi=\(caps.interpolation) sr=\(caps.upscale)")
        state.maxFrameGen = FrameGenMode(rawValue: min(4, caps.maxGeneratedFrames + 1)) ?? .off
        if state.frameGen.rawValue > state.maxFrameGen.rawValue { state.frameGen = state.maxFrameGen }
        state.upscaleAvailable = caps.upscale
        mode = state.frameGen
        generator.engine = FrameGenerator.Engine(rawValue: state.engine) ?? .metal

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: configureSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in
                DispatchQueue.main.async {
                    if ok { self.configureSession() } else { self.state.statusMessage = "Camera access was denied.\nAllow it in System Settings › Privacy & Security › Camera." }
                }
            }
        default:
            state.statusMessage = "Camera access is off for Flux.\nAllow it in System Settings › Privacy & Security › Camera."
        }
        startStatsTimer()
        startPerformanceServices()
        attachSources()
        updateDisplayHz()
        NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main) { [weak self] _ in self?.updateDisplayHz() }
        NotificationCenter.default.addObserver(forName: NSWindow.didChangeScreenNotification, object: nil, queue: .main) { [weak self] _ in self?.updateDisplayHz() }

        NotificationCenter.default.addObserver(forName: AVCaptureDevice.wasConnectedNotification, object: nil, queue: .main) { [weak self] _ in self?.refreshDeviceLists() }
        NotificationCenter.default.addObserver(forName: AVCaptureDevice.wasDisconnectedNotification, object: nil, queue: .main) { [weak self] _ in self?.refreshDeviceLists() }
        startRecoveryObservers()
    }

    // MARK: Error recovery (runtime errors, interruptions, sleep/wake, thermal, hangs)

    private func startRecoveryObservers() {
        let nc = NotificationCenter.default
        nc.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] n in
            let err = n.userInfo?.values.compactMap({ $0 as? NSError }).first     // AVCaptureSessionErrorKey
            Log.event("capture session runtime error: \(err?.domain ?? "?") \(err?.code ?? 0) \(err?.localizedDescription ?? "")")
            self?.restartSessionIfNeeded(reason: "runtime error")
        }
        // Names spelled out: these constants are iOS-first and their Swift spelling differs between SDKs.
        nc.addObserver(forName: Notification.Name("AVCaptureSessionWasInterruptedNotification"), object: session, queue: nil) { _ in
            Log.event("capture session interrupted")
        }
        nc.addObserver(forName: Notification.Name("AVCaptureSessionInterruptionEndedNotification"), object: session, queue: nil) { [weak self] _ in
            Log.event("capture session interruption ended")
            self?.restartSessionIfNeeded(reason: "interruption ended", resetBackoff: true)
        }
        let ws = NSWorkspace.shared.notificationCenter
        ws.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { _ in Log.event("system going to sleep") }
        ws.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in self?.handleWake() }
        ws.addObserver(forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main) { [weak self] _ in self?.updateDisplayHz() }
        nc.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main) { [weak self] _ in self?.applyThermal() }
        applyThermal()
        startHangDetector()
    }

    /// After sleep the card, the clocks and the display layer all come back in odd states: give USB a moment,
    /// make sure the session runs, then rebuild the stream and re-anchor the display clock.
    private func handleWake() {
        Log.event("system woke")
        updateDisplayHz()
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { [weak self] in
            guard let self else { return }
            self.refreshDeviceLists()
            self.restartSessionIfNeeded(reason: "wake", resetBackoff: true)
            self.queue.async {
                self.resetStream()
                self.display.hardReset(delaySeconds: self.targetDelay())
                self.appliedDelay = self.display.delaySeconds
            }
        }
    }

    /// Restart a stopped capture session on the session queue. One attempt at a time, backoff 0.5 → 15 s,
    /// gives up after 8 failed attempts in a row (the device reconnect path takes over when it comes back).
    private func restartSessionIfNeeded(reason: String, resetBackoff: Bool = false) {
        sessionQueue.async {
            if resetBackoff { self.consecutiveRestarts = 0 }
            guard !self.sessionRestartPending else { return }
            guard self.consecutiveRestarts < 8 else { return }
            self.sessionRestartPending = true
            let backoff = min(15.0, 0.5 * pow(2.0, Double(self.consecutiveRestarts)))
            self.sessionQueue.asyncAfter(deadline: .now() + backoff) {
                self.sessionRestartPending = false
                guard self.videoInput != nil, !self.sources.isScreenActive else { return }   // unplugged / window source: not now
                if self.session.isRunning { self.consecutiveRestarts = 0; return }
                self.session.startRunning()
                self.sessionRestarts += 1
                if let d = self.videoDevice { try? self.applyFormat(index: self.formatIndex, on: d) }
                Log.event("capture session restart #\(self.sessionRestarts) (\(reason)): running=\(self.session.isRunning)")
                if self.session.isRunning {
                    self.consecutiveRestarts = 0
                    self.queue.async { self.resetStream() }
                } else {
                    self.consecutiveRestarts += 1
                    self.restartSessionIfNeeded(reason: reason)
                }
            }
        }
    }

    /// Thermal .serious → drop max-quality frame gen; .critical → also cap the multiplier at 2×. Restores itself.
    private func applyThermal() {
        let t = ProcessInfo.processInfo.thermalState
        let level = t == .critical ? 2 : (t == .serious ? 1 : 0)
        guard level != thermalLevel else { return }
        thermalLevel = level
        Log.event("thermal \(level == 2 ? "critical" : level == 1 ? "serious" : "ok") → \(level == 0 ? "normal frame gen" : level == 1 ? "max quality off" : "max quality off, 2× cap")")
        applyPerf()
        queue.async { self.thermalCritical = (level == 2); self.resetStream() }
        if level > 0 {
            state.statusMessage = level == 2 ? "Your Mac is very hot. Frame gen is limited to 2× until it cools down."
                                             : "Your Mac is hot. Using lighter frame gen until it cools down."
        }
    }

    /// Logs (once per stall) when the main thread or the pipeline queue stops turning for > 2.5 s — the usual
    /// signature of a deadlock or a blocking call, which otherwise leaves nothing in the log.
    private func startHangDetector() {
        let mt = Timer(timeInterval: 0.25, repeats: true) { [weak self] _ in self?.mainBeat.tick() }
        RunLoop.main.add(mt, forMode: .common)          // .common: keeps ticking during live resize / menu tracking
        mainBeatTimer = mt
        let t = DispatchSource.makeTimerSource(queue: hangQueue)
        t.schedule(deadline: .now() + 2, repeating: 1.0)
        var mainStalled = false, queueStalled = false
        t.setEventHandler { [weak self] in
            guard let self else { return }
            let m = self.mainBeat.age, q = self.queueBeat.age
            if m > 2.5 && !mainStalled { mainStalled = true; Log.event(String(format: "STALL: main thread blocked for %.1f s", m)) }
            else if m < 1 && mainStalled { mainStalled = false; vlog("main thread responsive again") }
            if q > 2.5 && !queueStalled { queueStalled = true; Log.event(String(format: "STALL: pipeline queue blocked for %.1f s", q)) }
            else if q < 1.5 && queueStalled { queueStalled = false; vlog("pipeline queue responsive again") }
        }
        t.resume()
        hangTimer = t
    }

    func stop() {
        // Bounded: a session queue stuck in startRunning() on a wedged device must not hang quitting.
        let done = DispatchSemaphore(value: 0)
        sessionQueue.async { if self.session.isRunning { self.session.stopRunning() }; done.signal() }
        if done.wait(timeout: .now() + 2) == .timedOut { vlog("stop: capture session didn't stop within 2 s") }
    }

    private func configureSession() {
        vlog("configureSession")
        AVCaptureDevice.requestAccess(for: .audio) { _ in }   // audio is optional
        refreshDeviceLists()

        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: FrameGenerator.preferredPixelFormat,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        videoOutput.setSampleBufferDelegate(self, queue: queue)
        audioPreview.volume = state.volume

        sessionQueue.async {
            self.session.beginConfiguration()
            if self.session.canAddOutput(self.videoOutput) { self.session.addOutput(self.videoOutput) }
            if self.session.canAddOutput(self.audioPreview) { self.session.addOutput(self.audioPreview) }
            self.audioData.setSampleBufferDelegate(self, queue: self.audioQueue)
            if self.session.canAddOutput(self.audioData) { self.session.addOutput(self.audioData) }
            self.session.commitConfiguration()
            DispatchQueue.main.async {
                // Pick a capture card if one is connected, otherwise the first camera.
                let preferred = self.state.videoDevices.first(where: { Self.looksLikeCaptureCard($0.name) }) ?? self.state.videoDevices.first
                if let preferred { self.selectVideoDevice(preferred.id) } else { self.state.statusMessage = "No video device found.\nPlug in your capture card." }
            }
        }
    }

    // MARK: Devices

    private static func looksLikeCaptureCard(_ name: String) -> Bool {
        let n = name.lowercased()
        return ["elgato", "capture", "hd60", "4k x", "4k s", "cam link", "avermedia", "live gamer", "usb video", "hdmi", "uvc", "razer ripsaw"].contains { n.contains($0) }
    }

    private func videoDiscovery() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.external, .builtInWideAngleCamera, .continuityCamera, .deskViewCamera],
                                         mediaType: .video, position: .unspecified).devices
    }

    private func audioDiscovery() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.microphone, .external],
                                         mediaType: .audio, position: .unspecified).devices
    }

    func refreshDeviceLists() {
        state.videoDevices = videoDiscovery().map { DeviceOption(id: $0.uniqueID, name: $0.localizedName) }
        state.audioDevices = audioDiscovery().map { DeviceOption(id: $0.uniqueID, name: $0.localizedName) }
        if let id = state.selectedVideoID, !state.videoDevices.contains(where: { $0.id == id }) {
            state.statusMessage = "Capture card disconnected. Plug it back in and Flux will reconnect."
            if !deviceLost {
                // Drop the dead input right away: a session holding a vanished device keeps raising runtime errors.
                Log.event("capture card disconnected")
                queue.async { self.signal.deviceAttached = false }
                sessionQueue.async {
                    guard let old = self.videoInput else { return }
                    self.session.beginConfiguration()
                    self.session.removeInput(old)
                    self.session.commitConfiguration()
                    self.videoInput = nil
                }
            }
            deviceLost = true
        } else if deviceLost, let id = state.selectedVideoID, state.videoDevices.contains(where: { $0.id == id }) {
            // Same card is back: reconnect automatically.
            deviceLost = false
            Log.event("capture card reconnected")
            state.statusMessage = "Capture card reconnected."
            let wasClean = state.cleanView
            selectVideoDevice(id)
            let sz = Self.cleanSizes[max(0, min(Self.cleanSizes.count - 1, state.cleanRes))]
            if wasClean, let i = fastestFormatIndex(width: sz.0, height: sz.1) { selectFormat(i) }
        } else if state.selectedVideoID == nil, let card = state.videoDevices.first(where: { Self.looksLikeCaptureCard($0.name) }) {
            selectVideoDevice(card.id)
        }
    }
    private var deviceLost = false

    func selectVideoDevice(_ id: String) {
        guard !id.isEmpty, let device = AVCaptureDevice(uniqueID: id) else { return }
        if sources.isScreenActive { state.selectedVideoID = id; return }   // card is off; selectCaptureCard() starts it
        vlog("select video \(device.localizedName)")
        state.selectedVideoID = id
        state.statusMessage = ""
        videoDevice = device

        // Formats: 420/full-range video formats, de-duplicated by resolution + max fps.
        var options: [FormatOption] = []
        var seen = Set<String>()
        for (i, f) in device.formats.enumerated() {
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            let fps = f.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
            let label = "\(d.width)×\(d.height) @ \(Int(fps.rounded()))"
            if seen.insert(label).inserted { options.append(FormatOption(id: i, label: label)) }
        }
        state.formats = options
        var best = Self.bestFormatIndex(device)
        // The menu lists one entry per resolution/fps; point the selection at that entry.
        if let b = best {
            let d = CMVideoFormatDescriptionGetDimensions(device.formats[b].formatDescription)
            let fps = device.formats[b].videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
            let label = "\(d.width)×\(d.height) @ \(Int(fps.rounded()))"
            if let match = options.first(where: { $0.label == label }) { best = match.id }
        }
        state.selectedFormat = best

        // Matching audio device (capture cards expose a separate audio device with a similar name).
        let audioMatch = audioDiscovery().first { a in
            let an = a.localizedName.lowercased(), vn = device.localizedName.lowercased()
            return an.contains(vn) || vn.contains(an) || (Self.looksLikeCaptureCard(an) && Self.looksLikeCaptureCard(vn))
        }

        sessionQueue.async {
            self.session.beginConfiguration()
            if let old = self.videoInput { self.session.removeInput(old); self.videoInput = nil }
            do {
                let input = try AVCaptureDeviceInput(device: device)
                if self.session.canAddInput(input) { self.session.addInput(input); self.videoInput = input }
                try self.applyFormat(index: best, on: device)
            } catch {
                DispatchQueue.main.async { self.state.statusMessage = "Couldn't open \(device.localizedName): \(error.localizedDescription)" }
            }
            self.session.commitConfiguration()
            vlog("starting session")
            if !self.session.isRunning { self.session.startRunning() }
            // Re-apply after the session starts: committing the session can reset the device's format and frame rate.
            try? self.applyFormat(index: best, on: device)
            vlog("session running=\(self.session.isRunning)")
            let clock = self.session.synchronizationClock
            self.queue.async {
                self.signal.deviceSelected(now: CACurrentMediaTime())
                self.resetStream()
                self.display.start(clock: clock, delaySeconds: self.targetDelay())
                self.appliedDelay = self.display.delaySeconds
            }
            DispatchQueue.main.async {
                if self.state.selectedAudioID == nil || audioMatch != nil {
                    self.selectAudioDevice(audioMatch?.uniqueID)
                }
                // Resume the mode you were in last time.
                if !self.resumedMode {
                    self.resumedMode = true
                    if UserDefaults.standard.bool(forKey: "lastDirect") && !self.state.showWelcome {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { self.setCleanView(true) }
                    }
                }
            }
        }
    }

    /// Highest resolution up to 1920×1080, then highest frame rate (leaves GPU headroom).
    private static func bestFormatIndex(_ device: AVCaptureDevice) -> Int? {
        var best: (i: Int, px: Int32, fps: Double)?
        for (i, f) in device.formats.enumerated() {
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            guard d.width <= 1920, d.height <= 1080 else { continue }
            let px = d.width * d.height
            let fps = f.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
            if best == nil || px > best!.px || (px == best!.px && fps > best!.fps) { best = (i, px, fps) }
        }
        return best?.i ?? (device.formats.isEmpty ? nil : 0)
    }

    private func applyFormat(index: Int?, on device: AVCaptureDevice) throws {
        guard let index, index < device.formats.count else { return }
        formatIndex = index
        let f = device.formats[index]
        try device.lockForConfiguration()
        device.activeFormat = f
        let want = Double(captureFPS)
        let ranges = f.videoSupportedFrameRateRanges
        if let range = ranges.first(where: { abs($0.maxFrameRate - want) < 0.5 }) {
            // Discrete rate (capture cards): use the device's own exact duration.
            device.activeVideoMinFrameDuration = range.minFrameDuration
            device.activeVideoMaxFrameDuration = range.minFrameDuration
        } else if let range = ranges.first(where: { $0.minFrameRate - 0.5 <= want && want <= $0.maxFrameRate + 0.5 }) {
            // Continuous range (webcams): pick the duration inside it.
            var d = CMTime(value: 1000, timescale: CMTimeScale(want * 1000))
            if CMTimeCompare(d, range.minFrameDuration) < 0 { d = range.minFrameDuration }
            if CMTimeCompare(d, range.maxFrameDuration) > 0 { d = range.maxFrameDuration }
            device.activeVideoMinFrameDuration = d
            device.activeVideoMaxFrameDuration = d
        } else if let range = f.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) {
            device.activeVideoMinFrameDuration = range.minFrameDuration
            device.activeVideoMaxFrameDuration = range.minFrameDuration
        }
        device.unlockForConfiguration()
        let rangeText = ranges.map { "\(Int($0.maxFrameRate))" }.joined(separator: ",")
        let st = CMFormatDescriptionGetMediaSubType(f.formatDescription)
        let fourcc = String([24, 16, 8, 0].map { Character(UnicodeScalar(UInt8((st >> $0) & 0xff))) })
        vlog("format \(CMVideoFormatDescriptionGetDimensions(f.formatDescription)) native=\(fourcc) ranges=\(rangeText) want=\(want) active=\(device.activeVideoMinFrameDuration.seconds)")
    }

    func selectFormat(_ index: Int) {
        guard index >= 0, let device = videoDevice else { return }
        state.selectedFormat = index
        sessionQueue.async {
            self.session.beginConfiguration()
            do { try self.applyFormat(index: index, on: device) }
            catch { DispatchQueue.main.async { self.state.statusMessage = "Couldn't switch format: \(error.localizedDescription)" } }
            self.session.commitConfiguration()
            try? self.applyFormat(index: index, on: device)
            self.queue.async { self.resetStream() }
        }
    }

    func selectAudioDevice(_ id: String?) {
        state.selectedAudioID = id
        sessionQueue.async {
            self.session.beginConfiguration()
            if let old = self.audioInput { self.session.removeInput(old); self.audioInput = nil }
            if let id, let dev = AVCaptureDevice(uniqueID: id), let input = try? AVCaptureDeviceInput(device: dev), self.session.canAddInput(input) {
                self.session.addInput(input)
                self.audioInput = input
            }
            self.session.commitConfiguration()
            self.applyPreviewEnabled()
            // Reconfiguring the session resets the capture card's frame rate, so set it again.
            if let dev = self.videoDevice { try? self.applyFormat(index: self.formatIndex, on: dev) }
        }
    }

    private var previewWanted = true           // session-queue confined: the preview output plays game audio in every mode
    /// Call on sessionQueue. A muted preview output still renders audio; switch its connection off when unused.
    private func applyPreviewEnabled() {
        for c in audioPreview.connections where c.isEnabled != previewWanted { c.isEnabled = previewWanted }
        vlog("audio preview: \(audioPreview.connections.count) connection(s), enabled=\(audioPreview.connections.map { $0.isEnabled }), volume \(audioPreview.volume), device \(audioPreview.outputDeviceUniqueID ?? "default")")
    }

    func setVolume(_ v: Float) {
        state.volume = v
        audioPreview.volume = v
        syncedAudio.volume = v
        fileSource?.volume = v
    }

    // MARK: Settings

    func updateDisplayHz() {
        let screen = NSApp.keyWindow?.screen ?? NSApp.windows.first?.screen ?? NSScreen.main
        let hz = Double(screen?.maximumFramesPerSecond ?? 60)
        vlog("display refresh \(hz) Hz")
        queue.async { self.displayHz = hz }
        let edr = (screen?.maximumPotentialExtendedDynamicRangeColorComponentValue ?? 1) > 1.0
        queue.async { if self.edrAvailable != edr { self.edrAvailable = edr; vlog("display EDR \(edr)"); self.applyColorPolicy(reason: "screen") } }
    }

    func setFrameGen(_ m: FrameGenMode) {
        manualChange()
        state.frameGen = m
        queue.async { self.mode = m; self.resetStream() }
    }

    func cycleFrameGen() {
        let all = FrameGenMode.uiOrder.filter { $0 == .fps40 || $0.rawValue <= state.maxFrameGen.rawValue }
        guard let i = all.firstIndex(of: state.frameGen) else { return }
        setFrameGen(all[(i + 1) % all.count])
    }

    /// Deliver frames in the card's own pixel format (no conversion) — used by the clean viewer at high resolutions.
    func setNativeOutput(_ on: Bool) {
        sessionQueue.async {
            self.session.beginConfiguration()
            var vs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
                                     kCVPixelBufferMetalCompatibilityKey as String: true]
            if !on { vs[kCVPixelBufferPixelFormatTypeKey as String] = FrameGenerator.preferredPixelFormat }
            self.videoOutput.videoSettings = on ? [:] : vs
            self.session.commitConfiguration()
            if let d = self.videoDevice { try? self.applyFormat(index: self.formatIndex, on: d) }
            vlog("native output \(on) settings=\(self.videoOutput.videoSettings ?? [:])")
        }
    }

    func setUpscale(_ on: Bool) {
        guard state.upscaleAvailable || !on else { return }
        state.upscale = on
        queue.async { self.upscale = on; self.resetStream() }
    }

    func setCaptureFPS(_ fps: Int) {
        // A rate of 0 would make frameInterval infinite and trap in `mult`.
        guard fps >= 1 && fps <= 480 else { vlog("setCaptureFPS: ignoring \(fps)"); return }
        state.captureFPS = fps
        guard let device = videoDevice, let idx = state.selectedFormat else { return }
        queue.async { self.frameInterval = 1.0 / Double(fps) }
        sessionQueue.async {
            self.captureFPS = fps
            self.session.beginConfiguration()
            try? self.applyFormat(index: idx, on: device)
            self.session.commitConfiguration()
            try? self.applyFormat(index: idx, on: device)
            self.queue.async { self.resetStream() }
        }
    }

    func setEngine(_ e: Int) {
        manualChange()
        state.engine = e
        queue.async { self.generator.engine = FrameGenerator.Engine(rawValue: e) ?? .metal; self.lagPeakMs = 45; self.resetStream() }
    }

    func setDeband(_ on: Bool) {
        state.deband = on
        queue.async { self.post.deband = on }
    }

    func setAutoLevels(_ on: Bool) {
        state.autoLevels = on; UserDefaults.standard.set(on, forKey: "autoLevels")
        queue.async {
            self.autoLevels = on
            if !on { let n = self.colorDecision.nominalLevels(self.signal.format); self.post.black = n.black; self.post.white = n.white; self.levelBlack = -1 }
        }
    }

    func setContrast(_ v: Double) {
        state.contrast = v; UserDefaults.standard.set(v, forKey: "contrast")
        queue.async { self.userContrast = Float(v); self.post.contrast = self.colorDecision.hdr ? 1 : Float(v) }
    }

    func setSaturation(_ v: Double) {
        state.saturation = v; UserDefaults.standard.set(v, forKey: "saturation")
        queue.async { self.post.saturation = Float(v) }
    }

    private let power = PowerMonitor()
    private var maxAllowed = false
    private var throttleTicks = 0
    private var activity: NSObjectProtocol?

    /// Max = heavier GPU frame gen. Auto = max on the charger, normal on battery.
    func setPerfMode(_ m: Int) {
        manualChange()
        state.perfMode = m; UserDefaults.standard.set(m, forKey: "perfMode")
        applyPerf()
    }

    private func applyPerf() {
        let maxOn = (state.perfMode == 1 || (state.perfMode == 0 && power.onAC)) && thermalLevel == 0
        state.onAC = power.onAC
        state.maxActive = maxOn
        queue.async { self.maxAllowed = maxOn; self.generator.highPerformance = maxOn; self.lagPeakMs = max(self.lagPeakMs, 30); self.genLagRecent = [] }
        vlog("performance: \(maxOn ? "max" : "normal") (mode \(state.perfMode), AC \(power.onAC))")
    }

    private func startPerformanceServices() {
        // Keep macOS from napping/throttling us or sleeping the display while playing.
        activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical, .idleDisplaySleepDisabled],
                                                         reason: "Live game video")
        power.onChange = { [weak self] _ in self?.applyPerf() }
        power.start()
        applyPerf()
    }

    func updateHUD() {
        let zones = state.zoneEditor.zones + (state.hudPreset ? HUDMask.gta6Zones : [])
        generator.setHUD(zones: zones, auto: state.hudAuto)
    }
    func setHUDAuto(_ on: Bool) { state.hudAuto = on; UserDefaults.standard.set(on, forKey: "hudAuto"); updateHUD() }
    func setHUDPreset(_ on: Bool) { state.hudPreset = on; UserDefaults.standard.set(on, forKey: "hudPreset"); updateHUD() }

    static func strictness(_ level: Int) -> Float { [1.0, 1.6, 2.6][max(0, min(2, level))] }
    func setArtifactGuard(_ level: Int) {
        manualChange()
        state.artifactGuard = level; UserDefaults.standard.set(level, forKey: "artifactGuard")
        let s = Self.strictness(level)
        queue.async { self.generator.strictness = s }
    }

    func setLatencyMode(_ m: Int) {
        manualChange()
        state.latencyMode = m; UserDefaults.standard.set(m, forKey: "latencyMode")
        queue.async { self.lowLag = (m != 1); self.ultra = (m == 2); self.lagRecent = []; self.genLagRecent = []; self.lagPeakMs = 40; self.resetStream() }
    }

    func setGenScale(_ scale: Double) {
        state.genScale = scale
        queue.async { self.generator.scale = scale; self.resetStream() }
    }

    func setScaling(_ mode: Int) {
        state.scaling = mode
        UserDefaults.standard.set(mode, forKey: "scaling")
        displayView.scaling = DisplayView.Scaling(rawValue: mode) ?? .fit
    }

    func cycleScaling() { setScaling((state.scaling + 1) % 3) }

    func setFillAmount(_ v: Double) {
        state.fillAmount = v
        UserDefaults.standard.set(v, forKey: "fillAmount")
        displayView.fillAmount = CGFloat(v)
    }

    private var lastVideoSize = CGSize.zero
    private func noteVideoSize(_ pb: CVPixelBuffer) {
        let sz = CGSize(width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb))
        guard sz != lastVideoSize else { return }
        lastVideoSize = sz
        DispatchQueue.main.async { self.displayView.videoSize = sz }
    }

    func setBuffer(_ ms: Double) {
        state.bufferMs = ms
        queue.async { self.bufferMs = ms; self.updateDelayIfNeeded(force: true) }
    }

    // MARK: Frame path (on `queue`)

    /// Frame gen has to wait for the next real frame, so the display runs one frame behind plus a buffer.
    private func targetDelay() -> Double {
        guard mode != .off || upscale else { return (lagPeakMs + bufferMs) / 1000.0 }
        if mode == .fps40 { return frameInterval + (lagPeakMs + bufferMs) / 1000.0 }
        if lowLagActive {
            func pick(_ a: [Double], _ q: Double) -> Double? {
                guard a.count >= 15 else { return nil }
                let s = a.sorted(); return s[min(s.count - 1, Int(Double(s.count) * q))]
            }
            // Real frame must be ready, and predicted frames (shown one step later) must be ready too.
            let stepMs = frameInterval * 1000 / Double(mult)
            let q = ultra ? 0.9 : 0.98
            let realNeed = ultra ? (pick(lagRecent, q) ?? lagPeakMs) + 1 : lagPeakMs + bufferMs
            let genNeed = (pick(genLagRecent, q) ?? 0) - stepMs + (ultra ? 1 : 2)
            // If generation is too slow, don't raise the real frames' delay with it; late predictions are dropped.
            return (max(realNeed, ultra ? min(genNeed, realNeed + 10) : genNeed) + lossMarginMs) / 1000.0
        }
        // The first generated frame sits (1 - 1/n) of a frame before the real one, and can only be shown
        // once generation has finished: delay >= that gap + measured capture→done latency (+ user buffer).
        let n = Double(mult)
        return frameInterval * (1.0 - 1.0 / n) + lagPeakMs / 1000.0 + bufferMs / 1000.0
    }

    /// Re-timing the display causes a visible hitch, so do it rarely: grow right away when we need more time,
    /// shrink only in bigger, infrequent steps.
    private func updateDelayIfNeeded(force: Bool = false) {
        let d = targetDelay()
        if force || appliedDelay < 0 || d > appliedDelay + 0.002 || d < appliedDelay - 0.008 {
            display.setDelay(d)
            appliedDelay = d
        }
    }

    /// Extra delay (ms) in Low lag / Ultra while generated frames arrive too late to be shown. Grows while frames are being
    /// lost and shrinks again after 3 s without losses.
    private var lossMarginMs: Double = 0
    private var lossCleanSince = CACurrentMediaTime()
    private func updateLossMargin(generated: Int, lost: Int) {
        guard lowLagActive else { lossMarginMs = 0; return }
        let total = generated + lost
        if total > 4 && Double(lost) / Double(total) > 0.02 {
            lossMarginMs = min(8, lossMarginMs + 1.5); lossCleanSince = CACurrentMediaTime()
            updateDelayIfNeeded()
        } else if lost == 0 && CACurrentMediaTime() - lossCleanSince > 3 && lossMarginMs > 0 {
            lossMarginMs = max(0, lossMarginMs - 0.5); lossCleanSince = CACurrentMediaTime() - 2.5
        }
    }

    private var warmupFrames = 0
    private func noteLag(_ lag: Double) {
        guard lag > 0 && lag < 300 else { return }
        // The first frames after a (re)start include one-off setup costs (shader compile, buffer pools); ignore them.
        if warmupFrames < 20 { warmupFrames += 1; return }
        lagRecent.append(lag); if lagRecent.count > 60 { lagRecent.removeFirst() }
        if lag + 2 > lagPeakMs { lagPeakMs = lag + 2 }
        else { lagPeakMs = max(lag + 2, lagPeakMs - 0.15) }   // ~3.5 ms/s decay
    }

    private func resetStream() {
        // In-flight generator work belongs to the old stream: its callback is ignored and we don't wait for it, so a hung
        // request can't leave `busy` set forever.
        genToken &+= 1
        lastResetAt = CACurrentMediaTime()
        busy = false; busySince = 0
        genFailStreak = 0
        generatorErrorAt = 0
        lastShown = nil
        pending = nil
        lowLagPending = nil
        autoMult = 0; autoMultCandidate = 0; uniqueTimes.removeAll(keepingCapacity: true)
        warmupFrames = 0
        lastInputPTS = .invalid
        generatorError = nil
        generator.reset()
        syncedAudio.flush()
        DispatchQueue.main.async { if self.state.statusMessage.hasPrefix("Frame generation") || self.state.statusMessage.hasPrefix("Upscaling") { self.state.statusMessage = "" } }
        display.flush()
        updateDelayIfNeeded(force: true)
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if fileGate.on { return }           // a video file owns the pipeline; the card is detached (in-flight leftovers)
        if output === audioData {
            recorder.appendAudio(sampleBuffer); replay.appendAudio(sampleBuffer)
            return
        }
        if sources.isScreenActive { return }          // a window/display is the source: ignore stray card frames
        handleVideoSample(sampleBuffer)
    }

    /// One video frame from any source: the capture card (above) or ScreenCaptureKit (SourceManager). On `queue`.
    func handleVideoSample(_ sampleBuffer: CMSampleBuffer) {
        guard let captured = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        if fileGate.on { return }           // a video file owns the pipeline: drop card / window / display frames
        handleVideoFrame(captured, pts)
    }

    /// One real video frame from any source, as a pixel buffer and timestamp. On `queue`.
    func handleVideoFrame(_ captured: CVPixelBuffer, _ pts: CMTime) {
        if clean {
            lastCleanBuffer = captured
            if signal.observe(captured, pts: pts, now: CACurrentMediaTime()) { applyColorPolicy(reason: "signal") }
            if recorder.isRecording { recorder.appendVideo(captured, pts: pts) }
            replay.appendVideo(captured, pts: pts)
            if let r = cleanRenderer {
                // Optional picture settings for the clean view (same look as the other modes), plus sharpening.
                if cleanColor && autoLevels {
                    levelCounter2 += 1
                    if levelCounter2 % 2 == 0, Self.signature(captured, into: &sigScratch) { updateLevels(sigScratch) }
                }
                var p = CleanRenderer.Params()
                p.colorOn = cleanColor ? 1 : 0
                p.black = post.black; p.white = post.white
                p.contrast = post.contrast; p.saturation = post.saturation
                p.sharpen = [0, 0.55, 1.0][max(0, min(2, cleanSharpen))]
                r.params = p
                r.color = colorDecision
                r.submit(streamCleanup.process(captured) ?? captured)     // stream cleanup; no-op (nil) when off
            }
            let arrival = CMTimeSubtract(display.clockNow, pts).seconds * 1000
            if arrival > -50 && arrival < 500 { statArrival += arrival; statArrivalN += 1 }
            probeSample(arrival)
            statInput += 1
            display.enqueued += 1
            inLabel.update(captured); statSize = inLabel.text
            statOutSize = statSize
            return
        }

        if signal.observe(captured, pts: pts, now: CACurrentMediaTime()) { applyColorPolicy(reason: "signal") }
        // Drop exact repeats so frame gen works on the game's real frames; measure black/white levels on the way.
        if skipRepeats || autoLevels {
            // Sampled into a reused buffer: no allocation per frame.
            let ok = Self.signature(captured, into: &sigScratch)
            if skipRepeats && ok && lastSignature.count == sigScratch.count {
                // Count samples that clearly changed; a repeated frame has (almost) none, even in dark scenes.
                let changed = Self.countChanged(sigScratch, lastSignature)
                if diffLogCount < 60 { diffLogCount += 1; vlog("changed \(changed)") }
                let sinceUnique = lastUniquePTS.isValid ? CMTimeSubtract(pts, lastUniquePTS).seconds : 1
                if changed <= 2 && sinceUnique < 0.1 {
                    statRepeats += 1
                    return
                }
            }
            if ok { (lastSignature, sigScratch) = (sigScratch, lastSignature) } else { lastSignature.removeAll(keepingCapacity: true) }
            lastUniquePTS = pts
            signal.noteUnique(pts)
            if autoLevels && ok { updateLevels(lastSignature) }
        }
        // Copy out of the capture card's small buffer pool straight away. If it runs dry, the card drops frames.
        let pb = streamCleanup.process(captured) ?? copyOut(captured) ?? captured   // cleanup output is our own pool buffer too
        statInput += 1
        let arrival = CMTimeSubtract(display.clockNow, pts).seconds * 1000
        if arrival > -50 && arrival < 500 { statArrival += arrival; statArrivalN += 1 }
        if statInput == 1 && lastShown == nil { vlog("first frame \(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb)) fmt=\(CVPixelBufferGetPixelFormatType(pb))") }

        if lastInputPTS.isValid {
            let d = CMTimeSubtract(pts, lastInputPTS).seconds
            if d > 0.004 && d < 0.25 { frameInterval = frameInterval * 0.9 + d * 0.1 }
        }
        lastInputPTS = pts
        if mode == .auto { updateAutoMult(pts) }
        updateDelayIfNeeded()
        inLabel.update(pb); statSize = inLabel.text

        if lowLagActive {
            processLowLag(pb, pts)
            return
        }
        if busy {
            if pending != nil { statSkipped += 1 }
            pending = (pb, pts)       // only keep the newest frame waiting
            return
        }
        process(pb, pts)
    }

    private var lowLagActive: Bool { lowLag && mode != .off && mode != .fps40 && !upscale && FrameGenerator.predicts(generator.engine) && generatorError == nil }

    /// Low-lag frame gen: show each real frame the moment it arrives, then add predicted frames *after* it
    /// (extrapolated from the motion between the last two frames). Nothing waits for a future frame.
    private func processLowLag(_ pb: CVPixelBuffer, _ pts: CMTime) {
        let n = Double(mult)
        let prev = usablePrev(for: pb)
        let gap = prev.map { CMTimeSubtract(pts, $0.pts).seconds } ?? frameInterval
        let validGap = gap > 0.004 && gap < 0.25
        // Use the shorter of last gap / typical interval so predictions stay before the next real frame.
        let step = min(validGap ? gap : frameInterval, frameInterval * 1.05) / n
        let dur = CMTime(seconds: step, preferredTimescale: 1_000_000)

        var p = post
        if ultra { p.deband = false }          // shave the deband pass off the critical path
        let shown = generator.postSync(pb, p) ?? pb
        noteLag(CMTimeSubtract(display.clockNow, pts).seconds * 1000)
        noteVideoSize(shown)
        display.enqueue(shown, pts: pts, duration: dur, supersede: true)
        outLabel.update(shown); statOutSize = outLabel.text
        lastShown = (pb, pts)

        guard let prev, validGap else { return }
        let job = LowLagJob(prev: prev.pb, cur: pb, pts: pts, count: mult - 1, step: step, dur: dur, post: p, deferred: false)
        if busy {
            // Don't drop the pair: start it as soon as the GPU is free. That keeps MetalInterpolator's pyramid reuse and temporal
            // prior intact, and predictions that are already late are still skipped below.
            if lowLagPending != nil { statSkipped += 1 }      // overtaken by a newer frame → really skipped
            var j = job; j.deferred = true
            lowLagPending = j
            return
        }
        startLowLag(job)
    }

    private struct LowLagJob {
        var prev: CVPixelBuffer, cur: CVPixelBuffer, pts: CMTime, count: Int, step: Double, dur: CMTime, post: PostSettings
        var deferred: Bool
    }
    private var lowLagPending: LowLagJob?

    private func startLowLag(_ job: LowLagJob) {
        busy = true
        let started = CACurrentMediaTime()
        let pts = job.pts, step = job.step, dur = job.dur, deferred = job.deferred
        let token = genToken
        generator.process(previous: job.prev, current: job.cur, generatedCount: job.count, upscale: false,
                          extrapolate: true, post: job.post, callbackQueue: queue) { [weak self] result in
            guard let self, token == self.genToken else { return }      // stream was reset meanwhile
            let elapsed = (CACurrentMediaTime() - started) * 1000
            self.noteGenTiming(elapsed)
            let genLag = CMTimeSubtract(self.display.clockNow, pts).seconds * 1000
            // A deferred pair's latency includes its wait; don't let it drag the Ultra delay up.
            if !deferred && genLag > 0 && genLag < 300 && self.warmupFrames >= 20 {
                self.genLagRecent.append(genLag); if self.genLagRecent.count > 60 { self.genLagRecent.removeFirst() }
            }
            switch result {
            case .success(let out):
                let nowShown = self.display.now
                for (k, f) in out.generated.enumerated() {
                    let t = CMTimeAdd(pts, CMTime(seconds: step * Double(k + 1), preferredTimescale: 1_000_000))
                    // A prediction that would already be late is skipped: showing it late breaks the even pacing.
                    if nowShown.isValid && CMTimeCompare(t, CMTimeAdd(nowShown, CMTime(value: 2, timescale: 1000))) < 0 {
                        self.statLateSkipped += 1; continue
                    }
                    self.display.enqueue(f, pts: t, duration: dur, kind: "G")
                }
                self.genFailStreak = 0
            case .failure(let error):
                self.noteGenFailure(error, path: "low-lag")
            }
            self.busy = false
            if let next = self.lowLagPending {
                self.lowLagPending = nil
                // Only if it's still the newest real frame and we're still in a low-lag mode (resetStream clears it too).
                if self.lowLagActive, let last = self.lastShown, CMTimeCompare(last.pts, next.pts) == 0 { self.startLowLag(next) }
            }
        }
    }

    /// Low-lag or 40 fps generation failed for one frame. The real frame is already on screen, so skip it. After 30
    /// failures in a row, fall back to the real frames only; retryGeneratorIfDue turns frame gen back on later.
    private func noteGenFailure(_ error: Error, path: String) {
        genFailStreak += 1; genFailTotal += 1
        if genFailTotal <= 5 || genFailTotal % 100 == 0 { vlog("\(path) gen error #\(genFailTotal): \(error)") }
        if genFailStreak >= 30 && generatorError == nil {
            generatorError = error.localizedDescription
            Log.event("\(path) frame gen failed \(genFailStreak)× in a row — plain feed for now")
            let msg = "Frame gen paused (\(error.localizedDescription)). Showing real frames only."
            DispatchQueue.main.async { self.state.statusMessage = msg }
        }
    }

    /// The previous frame, if frame gen may use it with `pb`. Mixing frames of different size or pixel format (the console
    /// switched resolution or HDR) would make the GPU read out of bounds, so start over from this frame instead.
    private func usablePrev(for pb: CVPixelBuffer) -> (pb: CVPixelBuffer, pts: CMTime)? {
        guard let p = lastShown else { return nil }
        if CVPixelBufferGetWidth(p.pb) == CVPixelBufferGetWidth(pb) && CVPixelBufferGetHeight(p.pb) == CVPixelBufferGetHeight(pb)
            && CVPixelBufferGetPixelFormatType(p.pb) == CVPixelBufferGetPixelFormatType(pb) { return p }
        vlog("source changed \(CVPixelBufferGetWidth(p.pb))x\(CVPixelBufferGetHeight(p.pb)) → \(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb)) fmt \(CVPixelBufferGetPixelFormatType(pb)) — restarting frame gen")
        lastShown = nil
        generator.reset()
        return nil
    }

    /// Track the source's real black and white levels (slowly, so scenes don't pump) and stretch them to full range.
    private func updateLevels(_ sig: [UInt8]) {
        if colorDecision.hdr { return }                // HDR: SDR levels would clip PQ highlights
        var hist = [Int](repeating: 0, count: 256)
        for v in sig { hist[Int(v)] += 1 }
        func pct(_ f: Double) -> Double {
            let target = Int(Double(sig.count) * f); var acc = 0
            for i in 0..<256 { acc += hist[i]; if acc > target { return Double(i) } }
            return 255
        }
        let b = pct(0.002), w = pct(0.998)
        if levelBlack < 0 { levelBlack = b; levelWhite = w }
        if b < levelBlack { levelBlack += (b - levelBlack) * 0.25 } else { levelBlack = min(b, levelBlack + 0.04) }
        if w > levelWhite { levelWhite += (w - levelWhite) * 0.25 } else { levelWhite = max(w, levelWhite - 0.04) }
        let lim = colorDecision.levelLimits(signal.format)   // full-range data may reach 0 / 255
        let black = min(max(levelBlack, lim.blackMin), lim.blackMax)
        let white = min(max(levelWhite, lim.whiteMin), lim.whiteMax)
        post.black = Float(black / 255.0)
        post.white = Float(white / 255.0)
        levelCounter += 1
        if levelCounter % 150 == 1 { vlog(String(format: "levels black %.1f white %.1f (frame %.0f / %.0f)", black, white, b, w)) }
    }

    /// Luma fingerprint (128×72 samples) used to spot repeated frames, written into `out` (reused between frames).
    /// Returns false if the buffer can't be read.
    private var sigScratch = [UInt8](repeating: 0, count: 128 * 72)
    private static func signature(_ pb: CVPixelBuffer, into out: inout [UInt8]) -> Bool {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let planar = CVPixelBufferIsPlanar(pb)
        guard let base = planar ? CVPixelBufferGetBaseAddressOfPlane(pb, 0) : CVPixelBufferGetBaseAddress(pb) else { return false }
        let w = planar ? CVPixelBufferGetWidthOfPlane(pb, 0) : CVPixelBufferGetWidth(pb)
        let h = planar ? CVPixelBufferGetHeightOfPlane(pb, 0) : CVPixelBufferGetHeight(pb)
        let stride = planar ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0) : CVPixelBufferGetBytesPerRow(pb)
        guard w > 0, h > 0, stride > 0 else { return false }
        // Bytes per sample from the real row size: packed 4:2:2 ('2vuy'/'yuvs') and 10-bit planar ('x420') have 2, BGRA 4.
        let bpp = max(1, min(4, stride / w))
        let yuvs = CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_422YpCbCr8_yuvs
        let lumaOffset = (bpp == 1 || yuvs) ? 0 : 1        // BGRA → G, 2vuy → Y, 16-bit LE → high byte
        let limit = stride * h
        let p = base.assumingMemoryBound(to: UInt8.self)
        if out.count != 128 * 72 { out = [UInt8](repeating: 0, count: 128 * 72) }
        out.withUnsafeMutableBufferPointer { o in
            var i = 0
            for gy in 0..<72 {
                let rowOff = ((gy * h) / 72 + h / 144) * stride
                for gx in 0..<128 {
                    let k = rowOff + ((gx * w) / 128 + w / 256) * bpp + lumaOffset
                    o[i] = k < limit ? p[k] : 0
                    i += 1
                }
            }
        }
        return true
    }

    /// Samples whose luma moved by more than 3 levels.
    private static func countChanged(_ a: [UInt8], _ b: [UInt8]) -> Int {
        var changed = 0
        a.withUnsafeBufferPointer { pa in
            b.withUnsafeBufferPointer { pc in
                for i in 0..<min(pa.count, pc.count) {
                    let d = Int(pa[i]) - Int(pc[i])
                    if d > 3 || d < -3 { changed += 1 }
                }
            }
        }
        return changed
    }

    func setSkipRepeats(_ on: Bool) {
        state.skipRepeats = on
        queue.async { self.skipRepeats = on; self.lastSignature = []; self.resetStream() }
    }

    private func copyOut(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src), fmt = CVPixelBufferGetPixelFormatType(src)
        let key = "\(w)x\(h)x\(fmt)"
        if copyPool == nil || key != copyKey {
            var pool: CVPixelBufferPool?
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: fmt,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            CVPixelBufferPoolCreate(kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 12] as CFDictionary, attrs as CFDictionary, &pool)
            copyPool = pool; copyKey = key
        }
        if copySession == nil { VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &copySession) }
        guard let pool = copyPool, let session = copySession else { return nil }
        var dst: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dst) == kCVReturnSuccess, let dst else { return nil }
        guard VTPixelTransferSessionTransferImage(session, from: src, to: dst) == noErr else { return nil }
        CVBufferPropagateAttachments(src, dst)
        MetalInterpolator.tagColor(dst)
        return dst
    }

    // MARK: 40 fps mode
    private var gridAnchor = CMTime.invalid

    /// Evenly paced 40 fps: each output instant on a 25 ms grid (every 3rd refresh at 120 Hz) is shown either as the real
    /// frame, when it lands on one, or as a frame interpolated at exactly that instant.
    private func process40(_ pb: CVPixelBuffer, _ pts: CMTime) {
        let period = 1.0 / 40.0
        guard let prev = usablePrev(for: pb) else {
            let shown = generator.postSync(pb, post) ?? pb
            display.enqueue(shown, pts: pts, duration: CMTime(seconds: period, preferredTimescale: 1_000_000))
            gridAnchor = pts; lastShown = (pb, pts); return
        }
        let gap = CMTimeSubtract(pts, prev.pts).seconds
        guard gap > 0.004 && gap < 0.25 else {
            let shown = generator.postSync(pb, post) ?? pb
            display.enqueue(shown, pts: pts, duration: CMTime(seconds: period, preferredTimescale: 1_000_000))
            gridAnchor = pts; lastShown = (pb, pts); return
        }
        if !gridAnchor.isValid || CMTimeSubtract(pts, gridAnchor).seconds > 600 { gridAnchor = prev.pts }
        let since = CMTimeSubtract(prev.pts, gridAnchor).seconds
        var k = Int(floor(since / period)) + 1
        var times: [Double] = []      // offsets after prev.pts
        while true {
            let off = Double(k) * period - since
            if off > gap + 0.003 { break }
            if off > 0.003 { times.append(off) }
            k += 1
        }
        var genPhases: [Float] = [], genTimes: [Double] = [], showReal = false, realTime = gap
        for off in times {
            let ph = off / gap
            if ph >= 0.92 { showReal = true; realTime = off } else { genPhases.append(Float(ph)); genTimes.append(off) }
        }
        let dur = CMTime(seconds: period, preferredTimescale: 1_000_000)
        func at(_ off: Double) -> CMTime { CMTimeAdd(prev.pts, CMTime(seconds: off, preferredTimescale: 1_000_000)) }

        if genPhases.isEmpty {
            if showReal {
                let shown = generator.postSync(pb, post) ?? pb
                noteLag(CMTimeSubtract(display.clockNow, pts).seconds * 1000)
                display.enqueue(shown, pts: at(realTime), duration: dur)
            }
            lastShown = (pb, pts)
            return
        }
        busy = true
        let started = CACurrentMediaTime()
        let token = genToken
        generator.process(previous: prev.pb, current: pb, generatedCount: genPhases.count, upscale: false,
                          post: post, phases: genPhases, callbackQueue: queue) { [weak self] result in
            guard let self, token == self.genToken else { return }      // stream was reset meanwhile
            let elapsed = (CACurrentMediaTime() - started) * 1000
            self.noteGenTiming(elapsed)
            self.noteLag(CMTimeSubtract(self.display.clockNow, pts).seconds * 1000)
            switch result {
            case .success(let out):
                for (i, f) in out.generated.enumerated() where i < genTimes.count {
                    self.display.enqueue(f, pts: at(genTimes[i]), duration: dur, kind: "G")
                }
                if showReal {
                    let shown = out.current ?? self.generator.postSync(pb, self.post) ?? pb
                    self.display.enqueue(shown, pts: at(realTime), duration: dur)
                }
                self.genFailStreak = 0
            case .failure(let e):
                self.noteGenFailure(e, path: "40fps")
                if showReal { self.display.enqueue(pb, pts: at(realTime), duration: dur) }
            }
            self.lastShown = (pb, pts)
            self.busy = false
            if let next = self.pending { self.pending = nil; self.process(next.pb, next.pts) }
        }
    }

    // MARK: Direct view
    private var clean = false
    private var resumedMode = false
    let recorder = Recorder()
    let replay = ReplayBuffer()
    let resources = ResourceMonitor()
    private let audioData = AVCaptureAudioDataOutput()
    private let audioQueue = DispatchQueue(label: "flux.audio", qos: .userInitiated)
    private var formatBeforeClean: Int?
    private var lastCleanBuffer: CVPixelBuffer?

    // MARK: Direct view resolution
    // Uses the card's high-speed format variant, which delivers frames sooner than the standard one.
    static let cleanSizes: [(Int32, Int32)] = [(1920, 1080), (2560, 1440), (3840, 2160)]
    private func fastestFormatIndex(width: Int32, height: Int32) -> Int? {
        guard let d = videoDevice else { return nil }
        var best: (Int, Double)?
        for (i, f) in d.formats.enumerated() {
            let dd = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            guard dd.width == width, dd.height == height else { continue }
            let maxFps = f.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
            guard maxFps >= 59 else { continue }
            if best == nil || maxFps > best!.1 { best = (i, maxFps) }
        }
        return best?.0
    }
    func setCleanRes(_ r: Int) {
        manualChange()
        let ri = max(0, min(Self.cleanSizes.count - 1, r))          // index into cleanSizes: never trust the caller
        state.cleanRes = ri; UserDefaults.standard.set(ri, forKey: "cleanRes")
        if state.cleanView, let i = fastestFormatIndex(width: Self.cleanSizes[ri].0, height: Self.cleanSizes[ri].1) {
            selectFormat(i); startLatencyProbe()
        }
    }

    // MARK: Direct view latency probe
    // Measures 60 and 120 fps capture and keeps whichever arrives sooner. A 120 Hz signal arrives sooner at 120, a 60 Hz
    // signal at 60.
    private var probePhase = 0              // 0 idle, 1 measuring 60, 2 measuring 120
    private var probeSum = 0.0, probeN = 0, probeStart = CACurrentMediaTime(), probe60 = 0.0
    private func startLatencyProbe() {
        guard !sources.isScreenActive else { return }
        guard let dev = videoDevice, let idx = state.selectedFormat, idx < dev.formats.count else { return }
        let can120 = dev.formats[idx].videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 119 }
        setCaptureFPS(60)
        guard can120 else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) {
            self.queue.async { self.probePhase = 1; self.probeSum = 0; self.probeN = 0; self.probeStart = CACurrentMediaTime() }
        }
    }
    private func probeSample(_ arrival: Double) {
        guard probePhase != 0, arrival > 0, arrival < 200 else { return }
        probeSum += arrival; probeN += 1
        guard CACurrentMediaTime() - probeStart > 1.5, probeN > 20 else { return }
        let avg = probeSum / Double(probeN)
        if probePhase == 1 {
            probe60 = avg; probePhase = 0
            DispatchQueue.main.async {
                self.setCaptureFPS(120)
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) {
                    self.queue.async { self.probePhase = 2; self.probeSum = 0; self.probeN = 0; self.probeStart = CACurrentMediaTime() }
                }
            }
        } else {
            probePhase = 0
            let keep120 = avg < probe60 - 1
            let best = keep120 ? avg : probe60
            vlog(String(format: "direct probe: 60 fps %.1f ms, 120 fps %.1f ms → %d", probe60, avg, keep120 ? 120 : 60))
            DispatchQueue.main.async {
                if !keep120 { self.setCaptureFPS(60) }
                self.state.statusMessage = String(format: "Direct mode tuned: %.0f ms from the card%@", best, keep120 ? " (120 Hz)" : "")
            }
        }
    }

    // MARK: Screenshot / recording
    func takeScreenshot() {
        // Both buffers are replaced on `queue` for every frame. Reading them from main would race the release of the old
        // buffer, so read them on `queue`.
        let cleanView = state.cleanView
        queue.async {
            let buf: CVPixelBuffer? = cleanView ? self.lastCleanBuffer : self.display.lastBuffer
            DispatchQueue.main.async {
                guard let buf else { self.state.statusMessage = "Nothing on screen to capture yet."; return }
                Recorder.saveScreenshot(buf) { [weak self] u in
                    self?.state.statusMessage = u != nil ? "Screenshot saved to Pictures › Flux" : "Couldn't save the screenshot."
                }
            }
        }
    }

    /// Presets: 0 Competitive (Direct 1080p), 1 Smooth (Auto, Ultra latency), 2 Cinematic (2×, Smooth latency, Strict, Max),
    /// 3 Max detail (Direct 4K).
    private var applyingPreset = false
    /// Any manual change means we're no longer on a preset.
    private func manualChange() {
        guard !applyingPreset, state.activePreset != -1 else { return }
        state.activePreset = -1; UserDefaults.standard.set(-1, forKey: "activePreset")
    }

    func applyPreset(_ id: Int) {
        applyingPreset = true; defer { applyingPreset = false }
        state.activePreset = id; UserDefaults.standard.set(id, forKey: "activePreset")
        switch id {
        case 0:
            setCleanRes(0); setCleanSharpen(1); setCleanColor(true); setCleanView(true)
        case 3:
            setCleanRes(2); setCleanSharpen(1); setCleanColor(true); setCleanView(true)
        case 2:
            setCleanView(false); setEngine(0); setFrameGen(.x2); setLatencyMode(1); setPerfMode(1); setArtifactGuard(2)
        default:
            setCleanView(false); setEngine(0); setFrameGen(.auto); setLatencyMode(2); setPerfMode(0); setArtifactGuard(1)
        }
        state.statusMessage = ["Competitive: Direct at 1080p, lowest delay", "Smooth: Auto frame gen, Ultra latency mode",
                               "Cinematic: 2× frame gen, Smooth latency mode", "Max detail: Direct at 4K"][max(0, min(3, id))]
    }

    func setReplayEnabled(_ on: Bool) { state.replayEnabled = on; UserDefaults.standard.set(on, forKey: "replayEnabled"); replay.enabled = on }
    func setReplaySeconds(_ s: Int) { state.replaySeconds = s; UserDefaults.standard.set(s, forKey: "replaySeconds"); replay.seconds = s }
    func saveReplay() {
        guard state.replayEnabled else { state.statusMessage = "Instant replay is off. Turn it on in Settings › Play."; return }
        state.statusMessage = "Saving the last \(state.replaySeconds) seconds…"
        replay.save { [weak self] u in
            self?.state.statusMessage = u != nil ? "Replay saved to Movies › Flux" : "Nothing to save yet."
        }
    }

    func toggleRecording() {
        if recorder.isRecording {
            recorder.stop { [weak self] u in
                self?.state.recording = false; self?.state.recordStart = nil
                self?.state.statusMessage = u != nil ? "Clip saved to Movies › Flux" : "Recording failed."
            }
            return
        }
        // Frame buffers belong to `queue` and audioInput to the session queue: read each there, then start on main.
        let cleanView = state.cleanView
        let fps = state.stats.outFps > 1 ? state.stats.outFps : 60
        queue.async {
            let buf: CVPixelBuffer? = cleanView ? self.lastCleanBuffer : self.display.lastBuffer
            let size = buf.map { (CVPixelBufferGetWidth($0), CVPixelBufferGetHeight($0)) }
            self.sessionQueue.async {
                let withAudio = self.audioInput != nil || (self.sources.isScreenActive && self.sources.captureAudio)
                DispatchQueue.main.async {
                    guard !self.recorder.isRecording else { return }          // double tap while we were looking
                    guard let (w, h) = size else { self.state.statusMessage = "No picture to record yet."; return }
                    do {
                        _ = try self.recorder.start(width: w, height: h, fps: fps, withAudio: withAudio)
                        self.state.recording = true; self.state.recordStart = Date()
                    } catch {
                        self.state.statusMessage = "Couldn't start recording: \(error.localizedDescription)"
                    }
                }
            }
        }
    }
    private var cleanColor = true
    private var cleanSharpen = 1
    func setCleanColor(_ on: Bool) {
        state.cleanColor = on; UserDefaults.standard.set(on, forKey: "cleanColor")
        queue.async { self.cleanColor = on }
    }
    func setCleanSharpen(_ level: Int) {
        state.cleanSharpen = level; UserDefaults.standard.set(level, forKey: "cleanSharpen")
        queue.async { self.cleanSharpen = level }
    }
    private lazy var cleanRenderer: CleanRenderer? = CleanRenderer()
    func setCleanView(_ on: Bool) {
        guard on != state.cleanView else { return }
        UserDefaults.standard.set(on, forKey: "lastDirect")
        audioPreview.volume = state.volume              // instant preview audio in every mode
        sessionQueue.async { self.previewWanted = true; self.applyPreviewEnabled() }
        manualChange()
        state.cleanView = on
        if on {
            formatBeforeClean = state.selectedFormat
            let sz = Self.cleanSizes[max(0, min(2, state.cleanRes))]
            if let i = fastestFormatIndex(width: sz.0, height: sz.1) ?? fastestFormatIndex(width: 1920, height: 1080) { selectFormat(i) }
            startLatencyProbe()
        } else if let f = formatBeforeClean {
            selectFormat(f); formatBeforeClean = nil
        }
        if let r = cleanRenderer {
            displayView.cleanRenderer = r
            displayView.setCleanLayer(on ? r.layer : nil)
        } else {
            displayView.setPreview(on ? session : nil)     // fallback: Apple's preview layer
        }
        // Start at 60 fps; the latency probe switches to 120 if frames arrive sooner that way.
        if on && state.captureFPS != 60 { setCaptureFPS(60) }
        queue.async {
            self.clean = on
            self.resetStream()
            if on { self.display.flush() }
            else { self.lastCleanBuffer = nil }      // don't pin a (4K) capture-pool buffer while in frame-gen modes
        }
    }

    private func process(_ pb: CVPixelBuffer, _ pts: CMTime) {
        if mode == .fps40 && generatorError == nil && generator.engine != .apple {
            if generator.engine == .metalFX {      // MetalFX can only make midpoints → use the GPU engine for 40
                generator.engine = .metal
                DispatchQueue.main.async { self.state.engine = 0; self.state.statusMessage = "The 40 fps mode doesn't work with MetalFX, so Flux switched to the GPU engine." }
            }
            process40(pb, pts); return
        }
        let generated = (generatorError == nil && mode != .off) ? mult - 1 : 0
        let wantUpscale = upscale && generatorError == nil

        guard generated > 0 || wantUpscale else {
            let shown = generator.postSync(pb, post) ?? pb
            noteLag(CMTimeSubtract(display.clockNow, pts).seconds * 1000)
            noteVideoSize(shown)
            display.enqueue(shown, pts: pts, duration: CMTime(seconds: frameInterval, preferredTimescale: 1_000_000))
            outLabel.update(pb); statOutSize = outLabel.text
            lastShown = (pb, pts)
            return
        }

        // Need a previous frame for interpolation; on the first frame just upscale/show it.
        let prev = usablePrev(for: pb)
        let gap = prev.map { CMTimeSubtract(pts, $0.pts).seconds } ?? 0
        let canInterpolate = generated > 0 && prev != nil && gap > 0.004 && gap < 0.25
        let count = canInterpolate ? generated : 0

        busy = true
        let started = CACurrentMediaTime()
        generator.lastGap = Float(gap)
        let token = genToken
        generator.process(previous: canInterpolate ? prev?.pb : nil, current: pb,
                          generatedCount: count, upscale: wantUpscale, post: post, callbackQueue: queue) { [weak self] result in
            guard let self, token == self.genToken else { return }      // stream was reset meanwhile
            let elapsed = (CACurrentMediaTime() - started) * 1000
            self.noteLag(CMTimeSubtract(self.display.clockNow, pts).seconds * 1000)
            self.noteGenTiming(elapsed)

            switch result {
            case .success(let out):
                if let srErr = out.srError {
                    vlog("SR error: \(srErr)")
                    self.upscale = false
                    DispatchQueue.main.async {
                        self.state.upscale = false
                        self.state.upscaleAvailable = false
                        self.state.statusMessage = "Upscaling isn't available for this video size on your Mac."
                        DispatchQueue.main.asyncAfter(deadline: .now() + 4) { if self.state.statusMessage.hasPrefix("Upscaling") { self.state.statusMessage = "" } }
                    }
                }
                let n = Double(count + 1)
                let step = canInterpolate ? gap / n : self.frameInterval
                let dur = CMTime(seconds: step, preferredTimescale: 1_000_000)
                if canInterpolate, let prev {
                    for (k, frame) in out.generated.enumerated() {
                        let t = CMTimeAdd(prev.pts, CMTime(seconds: gap * Double(k + 1) / n, preferredTimescale: 1_000_000))
                        self.display.enqueue(frame, pts: t, duration: dur, kind: "G")
                    }
                }
                let shownCurrent = out.current ?? self.generator.postSync(pb, self.post) ?? pb
                self.noteVideoSize(shownCurrent)
                self.display.enqueue(shownCurrent, pts: pts, duration: dur)
                self.outLabel.update(shownCurrent); self.statOutSize = self.outLabel.text
                // Interpolation always works on source-resolution frames.
                self.lastShown = (pb, pts)
            case .failure(let error):
                vlog("framegen error: \(error)")
                self.generatorError = error.localizedDescription
                // Retrying can't fix "this engine can't do this size" — only transient (GPU/processing) errors.
                if let fe = error as? FrameGenError, case .unsupported = fe { self.generatorRetries = 3 }
                self.display.enqueue(pb, pts: pts, duration: CMTime(seconds: self.frameInterval, preferredTimescale: 1_000_000))
                self.lastShown = (pb, pts)
                let msg = "Frame gen stopped (\(error.localizedDescription)). Showing real frames only."
                DispatchQueue.main.async { self.state.statusMessage = msg }
            }

            self.busy = false
            if let next = self.pending {
                self.pending = nil
                self.process(next.pb, next.pts)
            }
        }
    }

    // MARK: Stream cleanup

    /// Deblock / denoise pre-filter for compressed sources. Configured and used on `queue`.
    let streamCleanup = StreamCleanup()
    private var cleanupAutoBinding: AnyObject?
    private var fileLooksCompressed = false          // main: Auto-cleanup verdict for the open file (bitrate)

    func setCleanup(_ level: Int) {
        let l = max(0, min(3, level))
        state.cleanup = l; UserDefaults.standard.set(l, forKey: "cleanup")
        queue.async { self.streamCleanup.level = l }
    }

    func setAntiFlicker(_ on: Bool) {
        state.antiFlicker = on; UserDefaults.standard.set(on, forKey: "antiFlicker")
        queue.async { self.streamCleanup.antiFlicker = on }
    }

    /// Main thread. Auto cleanup = Light for window / display capture and low-bitrate files, Off for the card.
    private func sourceKindChanged(_ kind: SourceKind) {
        let compressed = kind == .window || kind == .display || (kind == .file && fileLooksCompressed)
        queue.async { self.streamCleanup.autoCompressed = compressed; self.streamCleanup.invalidateHistory() }
    }

    // MARK: Video file source

    private var fileSource: FileSource?              // main
    private let fileGate = FileSourceGate()          // read on the capture / audio delegate queues
    private var fileRestore: (video: String?, audio: String?, kind: SourceKind)?   // main: what to go back to
    private var fileLoop = true                      // main
    /// True while a video file feeds the pipeline (the card's inputs are detached and anything in flight is dropped).
    var isPlayingFile: Bool { fileGate.on }

    func setFileLoop(_ on: Bool) { fileLoop = on; fileSource?.loop = on }

    /// Plays a local video file through the pipeline. The capture card's inputs are detached while it plays and re-attached
    /// by closeVideoFile().
    func openVideoFile(_ url: URL) {
        guard Thread.isMainThread else { DispatchQueue.main.async { self.openVideoFile(url) }; return }
        guard FileManager.default.isReadableFile(atPath: url.path) else {
            state.statusMessage = "Can't open \(url.lastPathComponent). The file is missing or can't be read."
            vlog("file: can't read \(url.path)")
            return
        }
        if let old = fileSource {
            old.stop(); fileSource = nil                 // switching files: everything else stays as it is
        } else {
            fileRestore = (state.selectedVideoID, state.selectedAudioID, state.sourceKind)
            fileGate.on = true                           // from here card and window/display frames are dropped
            if !sources.isScreenActive {
                // The card is the live source: stop it and detach its inputs, so the session-restart and hot-plug logic can't bring
                // it back while the file plays. With a window/display source the card is already stopped; that stream keeps running
                // and handleVideoSample drops its frames.
                sessionQueue.async {
                    self.session.beginConfiguration()
                    if let v = self.videoInput { self.session.removeInput(v); self.videoInput = nil }
                    if let a = self.audioInput { self.session.removeInput(a); self.audioInput = nil }
                    self.session.commitConfiguration()
                    if self.session.isRunning { self.session.stopRunning() }
                    vlog("file: capture card stopped, inputs detached")
                }
            }
        }
        let src = FileSource(url: url, deliverOn: queue) { [weak self] source, pb, pts in
            self?.fileFrame(source, pb, pts)
        }
        src.loop = fileLoop
        src.volume = state.volume
        src.onMessage = { [weak self] m in self?.state.statusMessage = m }
        fileSource = src
        fileLooksCompressed = false
        state.filePath = url.path
        state.sourceKind = .file
        state.statusMessage = "Playing \(url.lastPathComponent)"
        queue.async {
            self.probePhase = 0                          // no Direct-mode 60/120 fps probe on a file
            self.lastSignature = []
            self.streamCleanup.invalidateHistory()
            self.resetStream()
            // FileSource stamps frames on the host clock.
            self.display.start(clock: CMClockGetHostTimeClock(), delaySeconds: self.targetDelay())
            self.appliedDelay = self.display.delaySeconds
            src.lead = self.clean ? 0 : max(0, self.appliedDelay)
        }
        src.start()
        Task { [weak self] in
            let info = await FileSource.inspect(url)
            DispatchQueue.main.async {
                guard let self, self.fileSource === src else { return }
                if let info {
                    vlog(String(format: "file: %@ %dx%d %.2f fps %@ bpp %.3f → auto cleanup %@", url.lastPathComponent,
                                info.width, info.height, info.fps, info.codec, info.bitsPerPixel ?? -1,
                                info.looksCompressed ? "light" : "off"))
                    self.fileLooksCompressed = info.looksCompressed
                    self.sourceKindChanged(.file)
                } else {
                    self.state.statusMessage = "\(url.lastPathComponent) has no playable video track."
                    self.closeVideoFile()
                }
            }
        }
    }

    /// Stops the file and hands the pipeline back to the source that was active before it.
    func closeVideoFile() {
        guard Thread.isMainThread else { DispatchQueue.main.async { self.closeVideoFile() }; return }
        guard let src = fileSource else { return }
        src.stop(); fileSource = nil
        fileGate.on = false
        state.filePath = nil
        let restore = fileRestore; fileRestore = nil
        queue.async { self.streamCleanup.invalidateHistory(); self.resetStream() }
        if sources.isScreenActive {
            // A window/display source is (still, or newly) active: its frames flow again now that the gate is off;
            // the display already runs on the host clock. The card stays stopped.
            if state.sourceKind == .file {
                let k = restore?.kind ?? .window
                state.sourceKind = k == .captureCard ? .window : k
            }
        } else {
            state.sourceKind = .captureCard
            if let id = restore?.video ?? state.selectedVideoID {
                selectVideoDevice(id)                    // re-attaches the card, restarts session + display clock
                if let r = restore { selectAudioDevice(r.audio) }
            }
        }
        vlog("file: closed → \(state.sourceKind)")
    }

    /// File frames enter the normal frame path here (on `queue`), exactly like the card's.
    private func fileFrame(_ source: FileSource, _ pb: CVPixelBuffer, _ pts: CMTime) {
        guard fileGate.on, !source.isStopped else { return }
        source.lead = clean ? 0 : max(0, appliedDelay)   // pick-up lead = display delay → picture meets AVPlayer's audio
        handleVideoFrame(pb, pts)
    }

    // MARK: Stats

    private func startStatsTimer() {
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + 1, repeating: 0.5)
        t.setEventHandler { [weak self] in self?.publishStats() }
        t.resume()
        statsTimer = t
    }

    private var lastPublishedStats = StatsSnapshot()
    private static func sameStats(_ a: StatsSnapshot, _ b: StatsSnapshot) -> Bool {
        a.signalFps == b.signalFps && a.inFps == b.inFps && a.outFps == b.outFps && a.genMs == b.genMs
            && a.genMaxMs == b.genMaxMs && a.delayMs == b.delayMs && a.late == b.late && a.skipped == b.skipped
            && a.inSize == b.inSize && a.outSize == b.outSize && a.mode == b.mode && a.error == b.error
    }

    /// Stats for one finished generation. `gen` = the generator's own execution time (Metal engine: measured inside
    /// MetalInterpolator.generate — CPU encode + GPU + wake-up); `queue` = the rest of submit→callback.
    private func noteGenTiming(_ elapsed: Double) {
        let wall = generator.lastGenWallMs
        let exec = (generator.engine == .metal && !upscale && wall > 0) ? min(wall, elapsed) : elapsed
        statProcTotal += exec; statProcCount += 1; statProcMax = max(statProcMax, exec)
        statQueueTotal += elapsed - exec
        let g = generator.lastGPUms
        if g > 0 {
            let i = generator.highPerformance ? 1 : 0
            gpuModeEMA[i] = gpuModeEMA[i] == 0 ? g : gpuModeEMA[i] * 0.85 + g * 0.15
        }
    }

    /// Ultra only: (generation is what currently sets the display delay, ms of latency headroom generation has left).
    /// Same quantities as targetDelay(): genNeed = q90(capture→predictions ready) − step, realNeed = q90(capture→real).
    private func ultraGenHeadroom() -> (over: Bool, headroom: Double) {
        guard lowLagActive && ultra else { return (false, .infinity) }
        guard lagRecent.count >= 15, genLagRecent.count >= 15 else { return (false, 0) }   // no evidence yet: don't step up
        func q90(_ a: [Double]) -> Double { let s = a.sorted(); return s[min(s.count - 1, Int(Double(s.count) * 0.9))] }
        let stepMs = frameInterval * 1000 / Double(mult)
        let real = q90(lagRecent), gen = q90(genLagRecent) - stepMs
        return (gen > real + 2, real - gen)
    }

    private func publishStats() {
        let now = CACurrentMediaTime()
        let dt = max(now - lastStatsTime, 0.001)
        lastStatsTime = now
        queueBeat.tick()
        runWatchdog(now: now, inputThisTick: statInput + statRepeats > 0, enqueuedThisTick: display.enqueued > 0)
        retryGeneratorIfDue(now: now)
        let inFps = Double(statInput) / dt
        let outFps = Double(display.enqueued) / dt
        let avg = statProcCount > 0 ? statProcTotal / Double(statProcCount) : 0
        // Auto quality: if Max-quality generation can't keep up (e.g. a 60 fps game), use the lighter engine;
        // go back to Max once there's room again (30 fps games). Needs ~2 s of evidence either way.
        if !clean && mode != .off && statProcCount > 3 {
            let budget = frameInterval * 1000
            // Ultra: use Max mode (~2× GPU time) only while generation doesn't set the display delay.
            let lat = ultraGenHeadroom()
            if generator.highPerformance && (avg > budget * 0.85 || statSkipped > 4 || lat.over) {
                throttleTicks += 1
                if throttleTicks >= 4 {
                    generator.highPerformance = false; throttleTicks = 0; genLagRecent.removeAll()
                    vlog("auto quality → normal (gen \(Int(avg)) ms, budget \(Int(budget)) ms\(lat.over ? ", generation set the Ultra delay" : ""))")
                }
            } else if !generator.highPerformance && maxAllowed && avg < budget * 0.35 && statSkipped == 0 && lat.headroom > avg * 1.2 {
                throttleTicks += 1
                if throttleTicks >= 6 { generator.highPerformance = true; throttleTicks = 0; genLagRecent.removeAll(); vlog("auto quality → max") }
            } else { throttleTicks = 0 }
        }
        let engineText: String = {
            switch generator.engine {
            case .metal: return generator.highPerformance ? "GPU max" : "GPU"
            case .apple: return "Apple ML"
            case .metalFX: return "MetalFX"
            case .appleFlow: return "Apple flow"
            case .appleHQ: return "Apple ML HQ"
            }
        }()
        let modeText = clean ? "Direct" : generatorError != nil ? "error" : (mode == .off ? "off" : "\(mode == .auto ? "Auto \(mult)×" : mode.label) \(engineText)\(lowLagActive ? (ultra ? " · ultra" : " · low lag") : "")")
        var lines = [
            String(format: "in   %5.1f fps  %@", inFps, statSize),
            String(format: "out  %5.1f fps  %@", outFps, statOutSize),
            String(format: "gen  %@ @%d%%%@   %4.1f ms avg / %4.1f max", modeText, Int(generator.scale * 100), upscale ? " + 2× SR" : "", avg, statProcMax),
            String(format: "delay %3.0f ms   late %d   skipped %d   repeats %d   superseded %d   predLate %d   rejOld %d   margin %.1f", appliedDelay * 1000, display.late, statSkipped, statRepeats, display.superseded, statLateSkipped, display.rejectedOld, lossMarginMs),
        ]
        let shownDelay = clean ? (statArrivalN > 0 ? statArrival / Double(statArrivalN) : 0) : appliedDelay * 1000
        if let s = sources.statsLine(arrivalMs: statArrivalN > 0 ? statArrival / Double(statArrivalN) : -1,
                                     presentDelayMs: clean ? -1 : appliedDelay * 1000) { lines.append(s) }
        if statArrivalN > 0 {
            let tl = GPUTimeline.shared.drain()
            lines.append(String(format: "arrival %4.1f ms after capture   lagPeak %4.1f   gpu %4.1f (excl %4.1f, overlap %3.1f; post %3.1f×%d, copy %3.2f×%d)   queue %4.1f   gpuNormal %4.1f gpuMax %4.1f",
                                statArrival / Double(statArrivalN), lagPeakMs,
                                tl.gens > 0 ? tl.genMs : generator.lastGPUms, tl.genExclusiveMs, tl.overlapMs,
                                tl.postMs, tl.posts, tl.copyMs, tl.copies,
                                statProcCount > 0 ? statQueueTotal / Double(statProcCount) : 0, gpuModeEMA[0], gpuModeEMA[1]))
        }
        statArrival = 0; statArrivalN = 0
        let al = syncedAudio.takeLeadStats()
        lines.append(String(format: "audio shift %.0f ms need %.0f ms drift %.1f ms resyncs %d enq %d drop %d lead min %.0f ms late %d vol %.2f", syncedAudio.audioShiftMs, syncedAudio.requiredDelayMs, syncedAudio.lastDriftMs, syncedAudio.resyncs, syncedAudio.enqueuedBuffers, syncedAudio.droppedBuffers, al.minLead.isFinite ? al.minLead : -1, al.late, syncedAudio.volume))
        if let cl = streamCleanup.statsLine() { lines.append(cl) }
        let rs = resources.sample()
        lines.append(String(format: "res cpu %.0f%% mem %.0f MB thermal %@", rs.cpu, rs.memMB, rs.thermal))
        let sigFps = Double(statInput + statRepeats) / dt
        lines.append(signal.statsLine(colorDecision, fps: sigFps))
        publishSignalInfo(fps: sigFps, now: now)
        if let e = generatorError { lines.append("! \(e)") }
        // Quantized to what the HUD prints (whole fps / ms, 0.1 ms gen) so an unchanged reading can be detected below.
        let snap = StatsSnapshot(signalFps: (Double(statInput + statRepeats) / dt).rounded(), inFps: inFps.rounded(), outFps: outFps.rounded(),
                                 genMs: ((clean ? 0 : avg) * 10).rounded() / 10, genMaxMs: (statProcMax * 10).rounded() / 10,
                                 delayMs: shownDelay.rounded(),
                                 late: display.late, skipped: statSkipped, inSize: statSize, outSize: statOutSize,
                                 mode: modeText, error: generatorError)
        let cleanGpuErr = clean ? (cleanRenderer?.gpuErrors ?? 0) : 0
        let health = String(format: "health wd %d genErr %d cleanGpuErr %d rFail %d notReady %d dispReset %d capRestart %d replay %.0fs/%.0fMB",
                            watchdogRecoveries, genFailTotal, cleanGpuErr, display.failures, display.notReadyDrops, display.resets,
                            sessionRestarts, replay.ringSeconds, Double(replay.ringBytes) / 1_048_576)
        if Int(now) % 4 == 0 { vlog((lines + [health]).joined(separator: " | ")) }
        Log.crumb(state: "\(modeText) | in \(Int(inFps)) out \(Int(outFps)) fps \(statSize)→\(statOutSize) | busy \(busy) pending \(pending != nil) err \(generatorError ?? "-") | \(health) | mem \(Int(rs.memMB)) MB \(rs.thermal)")
        statRepeats = 0
        updateLossMargin(generated: max(0, display.enqueued - statInput), lost: statLateSkipped + display.rejectedOld)
        display.superseded = 0; statLateSkipped = 0; display.rejectedOld = 0
        statInput = 0; display.enqueued = 0; display.late = 0; statSkipped = 0
        statProcTotal = 0; statProcCount = 0; statProcMax = 0
        statQueueTotal = 0
        if !Self.sameStats(snap, lastPublishedStats) {
            lastPublishedStats = snap
            DispatchQueue.main.async { self.state.stats = snap }
        }
    }

    // MARK: Console, HDR and colour range

    /// 0 Auto, 1 Xbox, 2 PS5. PS5 accepts HDR that arrives untagged; the others go by what the frames say.
    func setConsoleProfile(_ p: Int) {
        let v = max(0, min(2, p))
        state.consoleProfile = v; UserDefaults.standard.set(v, forKey: "consoleProfile")
        if v == 2 {
            if state.hdrMode == 3 { setHDRMode(0) }
            if state.colorRange != 0 { setColorRange(0) }
        }
        queue.async {
            self.colorPolicy.console = v
            self.signal.consoleProfile = v
            self.signal.rate = SignalMonitor.RateProbe()        // re-check 120 Hz under the new profile
            self.hdrHintShown = false
            self.applyColorPolicy(reason: "console")
        }
    }

    /// 0 Auto, 1 HDR on the XDR screen (EDR), 2 tone-map to SDR, 3 off (treat as SDR).
    func setHDRMode(_ m: Int) {
        let v = max(0, min(3, m))
        state.hdrMode = v; UserDefaults.standard.set(v, forKey: "hdrMode")
        queue.async { self.colorPolicy.hdrMode = v; self.applyColorPolicy(reason: "hdr mode") }
    }

    /// 0 Auto (from the pixel format), 1 Limited, 2 Full.
    func setColorRange(_ r: Int) {
        let v = max(0, min(2, r))
        state.colorRange = v; UserDefaults.standard.set(v, forKey: "colorRange")
        queue.async { self.colorPolicy.colorRange = v; self.applyColorPolicy(reason: "range") }
    }

    /// Queue. Re-resolves the colour decision; pushes it to the display stage, Direct view (per frame) and levels.
    private func applyColorPolicy(reason: String) {
        let d = colorPolicy.resolve(tags: signal.tags, suspectHDR: signal.suspectHDR, edrAvailable: edrAvailable)
        colorStage.configure(d, captureFormat: signal.format)
        guard d != colorDecision else { return }
        let old = colorDecision
        colorDecision = d
        if d.hdr || !autoLevels || old.rangeOverride != d.rangeOverride || old.hdr != d.hdr {
            let n = d.nominalLevels(signal.format)
            post.black = n.black; post.white = n.white; levelBlack = -1
        }
        post.contrast = d.hdr ? 1 : userContrast
        let edr = d.hdr && d.output == .edr
        DispatchQueue.main.async { self.displayView.setHighDynamicRange(edr) }
        vlog("colour (\(reason)): \(d.transfer.label) matrix \(d.matrix.label) → \(d.output.label), range \(["auto", "limited", "full"][d.rangeOverride]), source \(d.source), EDR screen \(edrAvailable)")
        if d.source == "heuristic" && old.source != "heuristic" {
            let msg = "HDR signal detected. \(edr ? "Showing it in HDR" : "Converting it to SDR"). You can change this in Settings › Source."
            DispatchQueue.main.async { self.state.statusMessage = msg }
        }
    }

    /// Queue, from publishStats: UI signal line, the no-picture tip, the HDR hint and the 120 Hz probe.
    private func publishSignalInfo(fps: Double, now: Double) {
        let screenSource = sources.isScreenActive          // window / display source: none of this is about the card
        let info = screenSource ? "" : signal.signalInfo(colorDecision, fps: fps)
        if info != lastSignalInfo { lastSignalInfo = info; DispatchQueue.main.async { self.state.signalInfo = info } }
        if screenSource { return }
        if let tip = signal.tick(now: now, framesThisTick: statInput + statRepeats) {
            DispatchQueue.main.async { self.state.statusMessage = tip }
        }
        // Auto profile: only suggest (a dark SDR game can look like PQ). PS5 profile switches by itself.
        if signal.suspectHDR && !hdrHintShown && colorDecision.transfer == .sdr && colorPolicy.hdrMode == 0 && colorPolicy.console == 0 {
            hdrHintShown = true
            DispatchQueue.main.async { self.state.statusMessage = "This looks like an HDR signal. For correct colours, set HDR to Convert in Settings › Source." }
        }
        rateProbeTick(now: now)
    }

    /// The card's format list can't say whether the console sends 120 Hz, so capture at 120 for a few seconds and look at
    /// the gaps between unique frames in 1/120 s. Odd gaps only happen with a 120 Hz signal. Keep 120 when that's true and
    /// frame gen can still at least double the frame rate on this display. Frame-gen modes only (Direct has its own probe),
    /// and not for the Xbox profile.
    private func rateProbeTick(now: Double) {
        if signal.rate.phase == 1 || signal.rate.phase == 2 {
            guard let verdict = signal.probeTick(now: now) else { return }
            let gaps = signal.rate.gaps
            let uniqueFps = gaps.isEmpty ? 0 : 120.0 / (Double(gaps.reduce(0, +)) / Double(gaps.count))
            let keep = verdict == "120" && uniqueFps * 2 <= displayHz * 1.1
            vlog(String(format: "120 Hz probe: verdict %@, unique %.0f fps on %.0f Hz → capture %d", verdict, uniqueFps, displayHz, keep ? 120 : 60))
            DispatchQueue.main.async {
                if keep { self.state.statusMessage = "120 Hz signal detected. Capturing at 120 fps." }
                else { self.setCaptureFPS(60) }
            }
            return
        }
        guard !clean, skipRepeats, colorPolicy.console != 1, signal.hadPicture, !signal.black,
              now - lastResetAt > 3, signal.width > 0 else { return }
        let key = "\(signal.width)x\(signal.height)"
        let r = signal.rate
        let retry = r.verdict == "inconclusive" && now - r.lastFinished > 30 && r.attempts < 3
        guard r.key != key || retry else { return }
        signal.rate.key = key; signal.rate.phase = 3; signal.rate.verdict = "pending"
        DispatchQueue.main.async {
            guard !self.state.cleanView, self.state.captureFPS == 60, let dev = self.videoDevice,
                  let idx = self.state.selectedFormat, idx < dev.formats.count,
                  dev.formats[idx].videoSupportedFrameRateRanges.contains(where: { $0.maxFrameRate >= 119 }) else {
                self.queue.async { self.signal.rate.verdict = "n/a" }
                return
            }
            vlog("120 Hz probe: capturing at 120 for ~3.5 s (\(key))")
            self.setCaptureFPS(120)
            self.queue.async { self.signal.probeBegin(now: CACurrentMediaTime(), key: key) }
        }
    }

    // MARK: Watchdog (runs on `queue` from the 0.5 s stats tick)

    /// No frame handed to the display for > 2 s while the card is sending, a generator request stuck for > 2 s,
    /// a failed renderer or a stopped display clock → log it, reset the stream and the display, count it.
    /// Three recoveries within 20 s → plain feed (frame gen off) until the retry logic or a mode change.
    private func runWatchdog(now: Double, inputThisTick: Bool, enqueuedThisTick: Bool) {
        if inputThisTick { lastInputAt = now }
        if enqueuedThisTick { lastEnqueueAt = now }
        // "Stuck" = busy at this tick AND no generator request completed since the last tick (normally dozens do).
        // Sampling `busy` alone would misfire under heavy load, where it is true at most ticks by chance.
        if busy && statProcCount == 0 { if busySince == 0 { busySince = now } } else { busySince = 0 }
        if clean { checkCleanStall(now: now, inputThisTick: inputThisTick); return }
        guard now - lastResetAt > 4 else { return }             // mode switch / reset still settling
        let sourceLive = now - lastInputAt < 0.6
        var reason: String?
        if sourceLive && now - lastEnqueueAt > 2.0 {
            reason = String(format: "no frame presented for %.1f s while the card is sending", now - lastEnqueueAt)
        } else if busySince > 0 && now - busySince > 2.0 {
            reason = String(format: "frame generation stuck for %.1f s", now - busySince)
        } else if sourceLive, let p = display.healthProblem(hostNow: now) {
            reason = p
        }
        guard let reason, now - watchdogLastAt > 1.5 else { return }
        watchdogRecoveries += 1
        watchdogLastAt = now
        Log.event("watchdog: \(reason) [mode \(mode.label) busy \(busy) pending \(pending != nil) renderer \(display.rendererStatusText) err \(generatorError ?? "-")] → recovery #\(watchdogRecoveries)")
        resetStream()                                           // also clears busy and invalidates in-flight work
        display.hardReset(delaySeconds: targetDelay())          // flush + re-anchor the shared timebase
        appliedDelay = display.delaySeconds
        lastEnqueueAt = now                                     // give the recovery 2 s before judging again
        recentRecoveries.append(now)
        recentRecoveries.removeAll { now - $0 > 20 }
        if recentRecoveries.count >= 3 && generatorError == nil && (mode != .off || upscale) {
            generatorError = "display kept stalling"
            generatorErrorAt = now
            Log.event("watchdog: \(recentRecoveries.count) recoveries in 20 s — frame gen paused, plain feed")
            DispatchQueue.main.async { self.state.statusMessage = "Frame gen paused after repeated stalls. Showing real frames only." }
        }
    }

    /// Direct mode: the clean renderer draws on its own queue; we can only observe it. Log (no auto action) when
    /// frames arrive but nothing is drawn for > 2 s — e.g. the window is on a screen that stopped giving drawables.
    private func checkCleanStall(now: Double, inputThisTick: Bool) {
        guard let r = cleanRenderer else { return }
        let drawn = r.drawn
        if drawn != lastCleanDrawn || !inputThisTick { lastCleanDrawn = drawn; cleanStallSince = 0; return }
        if cleanStallSince == 0 { cleanStallSince = now; return }
        if now - cleanStallSince > 2 {
            Log.event(String(format: "watchdog: Direct view drew nothing for %.1f s while the card is sending (drawn=%d)", now - cleanStallSince, drawn))
            cleanStallSince = now + 8                           // log at most every ~10 s
        }
    }

    /// Frame gen stopped on an error (GPU timeout, failing engine, watchdog): try again after 8 s, at most 3 times
    /// per error streak; the counter resets after a minute without errors.
    private func retryGeneratorIfDue(now: Double) {
        guard let e = generatorError else {
            if generatorRetries > 0 && now - lastRetryAt > 60 { generatorRetries = 0 }
            return
        }
        if generatorErrorAt == 0 { generatorErrorAt = now; return }
        guard now - generatorErrorAt > 8, generatorRetries < 3 else { return }
        generatorRetries += 1
        lastRetryAt = now
        Log.event("frame gen: retrying after \"\(e)\" (attempt \(generatorRetries)/3)")
        generatorError = nil
        generatorErrorAt = 0
        genFailStreak = 0
        lastShown = nil
        generator.reset()
        updateDelayIfNeeded(force: true)
    }

    // MARK: Screen sources (window / display via ScreenCaptureKit)
    let sources = SourceManager()
    private func attachSources() {
        sources.attach(state: state, displayView: displayView, videoQueue: queue, hooks: SourceManager.Hooks(
            stopCard: { [weak self] in
                guard let self else { return }
                self.sessionQueue.async { if self.session.isRunning { self.session.stopRunning() } }
            },
            startCard: { [weak self] in
                guard let self else { return }
                if let id = self.state.selectedVideoID { self.selectVideoDevice(id) } else { self.refreshDeviceLists() }
            },
            screenClockStart: { [weak self] in
                guard let self else { return }
                self.queue.async {
                    self.resetStream()
                    self.display.start(clock: CMClockGetHostTimeClock(), delaySeconds: self.targetDelay())
                    self.appliedDelay = self.display.delaySeconds
                }
            },
            resetStream: { [weak self] in self?.queue.async { self?.resetStream() } },
            video: { [weak self] sb in self?.handleVideoSample(sb) },
            audio: { [weak self] sb in self?.recorder.appendAudio(sb); self?.replay.appendAudio(sb) }
        ))
    }
}

/// Thread-safe "last time this ran" stamp for the hang detector.
final class Heartbeat {
    private let lock = NSLock()
    private var t = CACurrentMediaTime()
    func tick() { lock.lock(); t = CACurrentMediaTime(); lock.unlock() }
    var age: Double { lock.lock(); defer { lock.unlock() }; return CACurrentMediaTime() - t }
}
