import Foundation
import IOKit.ps

/// Watches whether the Mac is on the charger. Polls every few seconds (cheap) and reports changes on main.
final class PowerMonitor {
    private(set) var onAC: Bool = PowerMonitor.readOnAC()
    var onChange: ((Bool) -> Void)?
    private var timer: Timer?

    static func readOnAC() -> Bool {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue() else { return true }   // desktops: no battery
        guard let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() as String? else { return true }
        return type == "AC Power"
    }

    func start() {
        timer = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in
            guard let self else { return }
            let now = Self.readOnAC()
            if now != self.onAC { self.onAC = now; self.onChange?(now) }
        }
    }
}
