import Foundation
import Darwin

/// Cheap process-level resource sampling for the stats log: CPU % (all threads, 100 % = one core),
/// resident memory (phys_footprint, what Activity Monitor shows) and thermal state.
final class ResourceMonitor {
    private var lastCPU: Double = 0
    private var lastWall: Double = 0

    struct Sample { var cpu: Double; var memMB: Double; var thermal: String }

    func sample() -> Sample {
        var ru = rusage()
        getrusage(RUSAGE_SELF, &ru)
        let cpuSec = Double(ru.ru_utime.tv_sec) + Double(ru.ru_utime.tv_usec) / 1e6
                   + Double(ru.ru_stime.tv_sec) + Double(ru.ru_stime.tv_usec) / 1e6
        let wall = CFAbsoluteTimeGetCurrent()
        var cpu = 0.0
        if lastWall > 0, wall > lastWall { cpu = (cpuSec - lastCPU) / (wall - lastWall) * 100 }
        lastCPU = cpuSec; lastWall = wall

        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        let mem = kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : 0

        let t: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: t = "nominal"
        case .fair: t = "fair"
        case .serious: t = "serious"
        case .critical: t = "critical"
        @unknown default: t = "?"
        }
        return Sample(cpu: cpu, memMB: mem, thermal: t)
    }
}
