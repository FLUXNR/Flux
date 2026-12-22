import Foundation
import AVFoundation
import CoreMedia

/// Lip-synced game audio for the frame-gen modes.
///
/// Today audio goes through AVCaptureAudioPreviewOutput, which plays the instant it arrives, while video is shown at
/// "capture time + delay" (25–80 ms). This class plays the capture audio through an AVSampleBufferAudioRenderer that
/// sits on the SAME AVSampleBufferRenderSynchronizer as the display layer, so both are scheduled on one timebase:
///     presentation time = capture-clock time − delay
///
/// Rules this respects (AVFoundation):
///  • A renderer added to a synchronizer must NOT have its own controlTimebase → FrameDisplay stops creating one and
///    uses `synchronizer.timebase` (read-only) for `now` instead. See INTEGRATION.md.
///  • The synchronizer's timebase is driven by the audio output device clock while an audio renderer is attached, not
///    by the capture session clock → a slow drift corrector slews the rate (±0.2 %) and hard-resyncs on big errors.
///
/// Direct mode doesn't use this (it presents video immediately) — keep the preview output there (no added delay).
/// Thread-safety: all mutation happens on `q`; public methods can be called from any queue.
final class SyncedAudio {
    let synchronizer = AVSampleBufferRenderSynchronizer()
    private let renderer = AVSampleBufferAudioRenderer()
    private let q = DispatchQueue(label: "flux.syncedaudio", qos: .userInteractive)

    private var clock: CMClock = CMClockGetHostTimeClock()   // capture session clock (same as frame/audio PTS)
    private var delay: Double = 0.05                         // seconds video (and now audio) trail capture time
    private var started = false
    private var enabledFlag = false
    private var displayAttached = false
    private var driftTimer: DispatchSourceTimer?
    private var observers: [NSObjectProtocol] = []

    // Audio that arrives too late for the current delay is shifted later (by at most `maxAudioShift`) instead of
    // being dropped by the renderer — keeps sound continuous; lip-sync error is then = the shift (shown in stats).
    private var audioLagPeak: Double = 0          // seconds: capture-clock now − sample PTS on arrival (peak-held)
    private(set) var audioShift: Double = 0       // seconds currently added to audio PTS
    private let maxAudioShift = 0.150      // the Elgato 4K S delivers audio ~95–100 ms after its video
    private var lastAudioArrival = CFAbsoluteTimeGetCurrent()

    // Stats (read from any thread; approximate is fine)
    private(set) var enqueuedBuffers = 0
    private(set) var droppedBuffers = 0
    private(set) var resyncs = 0
    private(set) var lastDriftMs: Double = 0

    /// The shared timebase both renderers follow (read-only; use for "what time is on screen now").
    var timebase: CMTimebase { synchronizer.timebase }

    /// How much display delay audio needs to be perfectly in sync with no shift (ms). The pipeline may fold this
    /// into its target delay if it prefers exact sync over the last few ms of video latency.
    var requiredDelayMs: Double { (audioLagPeak + 0.004) * 1000 }
    var audioShiftMs: Double { audioShift * 1000 }

    init() {
        renderer.audioTimePitchAlgorithm = .timeDomain        // needed for the tiny ±0.2 % drift slews
        synchronizer.addRenderer(renderer)
        // Don't hold the clock back waiting for audio: video must keep running even with no/late audio.
        synchronizer.delaysRateChangeUntilHasSufficientMediaData = false

        let nc = NotificationCenter.default
        observers.append(nc.addObserver(forName: .AVSampleBufferAudioRendererWasFlushedAutomatically, object: renderer, queue: nil) { [weak self] _ in
            // Output route changed (headphones, AirPods…): renderer flushed itself → re-anchor the clock.
            self?.q.async { self?.resync(reason: "audio route changed") }
        })
        observers.append(nc.addObserver(forName: .AVSampleBufferAudioRendererOutputConfigurationDidChange, object: renderer, queue: nil) { [weak self] _ in
            self?.q.async { self?.resync(reason: "audio output configuration changed") }
        })
    }

    deinit {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        driftTimer?.cancel()
    }

    // MARK: Display hookup

    /// Put the display layer on the synchronizer (once). The layer must not have a controlTimebase.
    func attachDisplay(_ layer: AVSampleBufferDisplayLayer) {
        q.sync {
            guard !displayAttached else { return }
            layer.controlTimebase = nil
            synchronizer.addRenderer(layer)
            displayAttached = true
        }
    }

    /// Start (or restart) the shared clock: presentation time = capture clock − delay, rate 1.
    func start(clock: CMClock?, delaySeconds: Double) {
        q.sync {
            self.clock = clock ?? CMClockGetHostTimeClock()
            self.delay = delaySeconds
            anchor()
            started = true
            startDriftCorrection()
        }
    }

    /// Re-time when the pipeline changes its delay (FrameDisplay.setDelay).
    func setDelay(_ seconds: Double) {
        q.async {
            let changed = abs(seconds - self.delay) > 0.0005
            self.delay = seconds
            guard self.started, changed else { return }
            self.anchor()
            // Queued audio was scheduled for the old delay: drop it so we don't hear a stutter/echo; the next buffers
            // (~10 ms each) refill immediately.
            self.renderer.flush()
            self.recomputeShift()
        }
    }

    // MARK: Audio

    /// Frame-gen modes: true → play synced audio (caller mutes the preview output).
    /// Direct mode: false → flush and stay silent (caller unmutes the preview output for zero added delay).
    func setEnabled(_ on: Bool) {
        q.async {
            guard on != self.enabledFlag else { return }
            self.enabledFlag = on
            if !on { self.renderer.flush() }
        }
    }

    var volume: Float {
        get { renderer.volume }
        set { renderer.volume = max(0, min(1, newValue)) }
    }
    var isMuted: Bool {
        get { renderer.isMuted }
        set { renderer.isMuted = newValue }
    }

    /// Call with every capture audio buffer (any queue).
    func enqueue(_ sb: CMSampleBuffer) {
        q.async { self.enqueueOnQueue(sb) }
    }

    /// Re-anchor the shared clock (e.g. after the display renderer failed and was flushed). Any queue.
    func resyncNow(reason: String) {
        q.async { self.resync(reason: reason) }
    }

    /// Stream reset (device/format/mode change): drop everything queued.
    func flush() {
        q.async {
            self.renderer.flush()
            self.audioLagPeak = 0
            self.audioShift = 0
        }
    }

    // MARK: Internals (on q)

    private func enqueueOnQueue(_ sb: CMSampleBuffer) {
        guard enabledFlag, started, CMSampleBufferDataIsReady(sb) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sb)
        guard pts.isValid else { return }

        // Starvation recovery: after a gap (> 0.5 s, e.g. console silent/HDMI audio off, device swap) the renderer
        // has nothing queued; just continue — the synchronizer keeps running because we never wait for media.
        let nowAbs = CFAbsoluteTimeGetCurrent()
        if nowAbs - lastAudioArrival > 0.5 { audioLagPeak = 0 }
        lastAudioArrival = nowAbs

        // How late is audio when it reaches us? Peak-hold with slow decay (~2 ms/s at 100 buffers/s).
        let lag = CMTimeSubtract(CMClockGetTime(clock), pts).seconds
        if lag > -0.05 && lag < 0.5 {
            audioLagPeak = lag > audioLagPeak ? lag : max(lag, audioLagPeak - 0.00002)
            recomputeShift()
        }

        var buf = sb
        if audioShift > 0.0005, let shifted = Self.shift(sb, by: audioShift) { buf = shifted }

        // Check for failure BEFORE readiness: a failed renderer reports not-ready, so checking readiness first meant
        // a failure was never seen and synced audio stayed silent until the next mode change.
        if renderer.status == .failed {
            renderer.flush()
            resync(reason: "audio renderer failed: \(renderer.error?.localizedDescription ?? "?")")
        }
        guard renderer.isReadyForMoreMediaData else { droppedBuffers += 1; return }
        renderer.enqueue(buf)
        enqueuedBuffers += 1
    }

    /// Audio needs (lag + margin) ≤ delay to play on time. If the display delay is shorter, shift audio later by the
    /// difference (capped) — small, consistent lip-sync offset instead of dropouts.
    private func recomputeShift() {
        let need = audioLagPeak + 0.004 - delay
        let target = min(max(need, 0), maxAudioShift)
        // Change in ≥2 ms steps to avoid constant re-timing.
        if abs(target - audioShift) > 0.002 { audioShift = target }
    }

    /// Anchor the synchronizer so that, right now, timebase time = capture clock time − delay.
    private func anchor() {
        let hostNow = CMClockGetTime(CMClockGetHostTimeClock())
        let capNow = CMClockGetTime(clock)
        let t = CMTimeSubtract(capNow, CMTime(seconds: delay, preferredTimescale: 1_000_000))
        synchronizer.setRate(1.0, time: t, atHostTime: hostNow)
    }

    private func resync(reason: String) {
        guard started else { return }
        anchor()
        resyncs += 1
        vlog("synced audio: resync (\(reason))")
    }

    /// The synchronizer follows the audio device clock; the capture clock drifts relative to it (tens of ppm).
    /// Every 0.5 s compare and correct: slew the rate for small errors, hard re-anchor for big ones.
    private func startDriftCorrection() {
        driftTimer?.cancel()
        let t = DispatchSource.makeTimerSource(queue: q)
        t.schedule(deadline: .now() + 1, repeating: 0.5)
        t.setEventHandler { [weak self] in
            guard let self, self.started else { return }
            let expected = CMTimeSubtract(CMClockGetTime(self.clock), CMTime(seconds: self.delay, preferredTimescale: 1_000_000))
            let actual = CMTimebaseGetTime(self.synchronizer.timebase)
            let err = CMTimeSubtract(actual, expected).seconds        // + = synchronizer ahead
            self.lastDriftMs = err * 1000
            if abs(err) > 0.010 || !err.isFinite {
                self.resync(reason: String(format: "drift %.1f ms", err * 1000))
            } else if abs(err) > 0.0015 {
                // Converge over ~1 s, never more than ±0.2 % (inaudible with .timeDomain).
                let r = Float(max(0.998, min(1.002, 1.0 - err)))
                if abs(self.synchronizer.rate - r) > 0.00005 { self.synchronizer.rate = r }
            } else if self.synchronizer.rate != 1.0 {
                self.synchronizer.rate = 1.0
            }
        }
        t.resume()
        driftTimer = t
    }

    private static func shift(_ sb: CMSampleBuffer, by seconds: Double) -> CMSampleBuffer? {
        var count: CMItemCount = 0
        CMSampleBufferGetSampleTimingInfoArray(sb, entryCount: 0, arrayToFill: nil, entriesNeededOut: &count)
        guard count > 0 else { return nil }
        var timing = [CMSampleTimingInfo](repeating: CMSampleTimingInfo(), count: count)
        CMSampleBufferGetSampleTimingInfoArray(sb, entryCount: count, arrayToFill: &timing, entriesNeededOut: &count)
        let d = CMTime(seconds: seconds, preferredTimescale: 1_000_000)
        for i in 0..<timing.count {
            if timing[i].presentationTimeStamp.isValid { timing[i].presentationTimeStamp = CMTimeAdd(timing[i].presentationTimeStamp, d) }
            if timing[i].decodeTimeStamp.isValid { timing[i].decodeTimeStamp = CMTimeAdd(timing[i].decodeTimeStamp, d) }
        }
        var out: CMSampleBuffer?
        CMSampleBufferCreateCopyWithNewTiming(allocator: kCFAllocatorDefault, sampleBuffer: sb, sampleTimingEntryCount: count,
                                              sampleTimingArray: &timing, sampleBufferOut: &out)
        return out
    }
}
