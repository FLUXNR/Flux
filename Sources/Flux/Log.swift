import Foundation
import Darwin

/// Local debug log: ~/Library/Logs/Flux/app.log. Nothing is sent anywhere.
enum Log {
    static let url: URL = {
        let dir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/Flux", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("app.log")
    }()
    private static let lock = NSLock()
    private static var handle: FileHandle? = {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        return try? FileHandle(forWritingTo: url)
    }()

    private static let writer = DispatchQueue(label: "flux.log", qos: .utility)

    /// Never blocks the caller (hot paths log too): formatted now, written in order on a utility queue, no fsync.
    static func write(_ s: String) {
        let line = String(format: "%.3f ", Date().timeIntervalSince1970.truncatingRemainder(dividingBy: 1000)) + s + "\n"
        writer.async {
            Log.lock.lock(); defer { Log.lock.unlock() }
            Log.handle?.write(Data(line.utf8))
        }
    }

    /// Synchronous + flushed (crash handlers: the process is about to die).
    static func writeSync(_ s: String) {
        let line = String(format: "%.3f ", Date().timeIntervalSince1970.truncatingRemainder(dividingBy: 1000)) + s + "\n"
        lock.lock(); defer { lock.unlock() }
        handle?.write(Data(line.utf8))
        try? handle?.synchronize()
    }

    // MARK: Crash breadcrumbs
    //
    // Two fixed C buffers hold the last known state ("state": refreshed by every stats tick) and the last notable
    // event ("event": control commands, recoveries, sleep/wake, thermal…). On a fatal signal the handler writes both
    // plus a raw backtrace straight to app.log's file descriptor with write(2) — no locks, no allocation, so it can't
    // deadlock on Log.lock if the crash happened while another thread was logging (the old handler called Log.write,
    // which takes an NSLock and allocates: a crash during logging turned into a silent hang).

    private static let crumbCap = 1024
    private static func makeBuf() -> UnsafeMutablePointer<CChar> {
        let p = UnsafeMutablePointer<CChar>.allocate(capacity: crumbCap)
        p.initialize(repeating: 0, count: crumbCap)
        return p
    }
    private static let stateBuf = makeBuf()
    private static let eventBuf = makeBuf()
    private static let crumbLock = NSLock()
    private static var crashFD: Int32 = -1
    private static let frames: UnsafeMutablePointer<UnsafeMutableRawPointer?> = {
        let p = UnsafeMutablePointer<UnsafeMutableRawPointer?>.allocate(capacity: 64)
        p.initialize(repeating: nil, count: 64)
        return p
    }()
    private static let sigTable: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?> = {
        let p = UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>.allocate(capacity: 33)
        p.initialize(repeating: nil, count: 33)
        return p
    }()
    private static let txtState: UnsafeMutablePointer<CChar> = strdup("*** last state: ")!
    private static let txtEvent: UnsafeMutablePointer<CChar> = strdup("*** last event: ")!
    private static let txtTrace: UnsafeMutablePointer<CChar> = strdup("*** backtrace:\n")!
    private static let txtUnknown: UnsafeMutablePointer<CChar> = strdup("\n*** CRASH: fatal signal\n")!

    private static func copy(_ s: String, into buf: UnsafeMutablePointer<CChar>) {
        crumbLock.lock(); defer { crumbLock.unlock() }
        let bytes = Array(s.utf8.prefix(crumbCap - 2))
        bytes.withUnsafeBufferPointer { src in
            if let base = src.baseAddress { memcpy(buf, base, src.count) }
            buf[src.count] = 0x0A          // newline
            buf[src.count + 1] = 0
        }
    }

    /// Last known pipeline state (cheap; called ~2×/s from the stats tick).
    static func crumb(state s: String) { copy(s, into: stateBuf) }

    /// Log a notable event to app.log AND keep it as the "last event" breadcrumb for crash reports.
    static func event(_ s: String) {
        write(s)
        copy(s, into: eventBuf)
    }

    /// Async-signal-safe write of a NUL-terminated buffer to app.log.
    private static func rawWrite(_ p: UnsafePointer<CChar>) {
        let fd = crashFD
        guard fd >= 0 else { return }
        _ = Darwin.write(fd, p, strlen(p))
    }

    private static func dumpCrumbs() {
        rawWrite(txtState); rawWrite(stateBuf)
        rawWrite(txtEvent); rawWrite(eventBuf)
    }

    static func installCrashHandlers() {
        // Open the log now (the signal handler must never run a lazy initialiser) and remember its descriptor.
        lock.lock()
        crashFD = handle?.fileDescriptor ?? -1
        lock.unlock()
        _ = stateBuf; _ = eventBuf; _ = frames; _ = sigTable
        _ = txtState; _ = txtEvent; _ = txtTrace; _ = txtUnknown
        copy("(launching)", into: stateBuf)
        copy("(none)", into: eventBuf)

        let sigs: [(Int32, String)] = [(SIGTRAP, "SIGTRAP (Swift runtime trap: nil unwrap, index out of range, overflow, fatalError)"),
                                       (SIGSEGV, "SIGSEGV"), (SIGBUS, "SIGBUS"), (SIGILL, "SIGILL"),
                                       (SIGABRT, "SIGABRT"), (SIGFPE, "SIGFPE")]
        for (sig, name) in sigs where sig >= 0 && sig < 33 {
            sigTable[Int(sig)] = strdup("\n*** CRASH signal \(sig) \(name)\n")
        }

        NSSetUncaughtExceptionHandler { e in
            // Not a signal context, but stay off Log.lock in case the exception was raised while it was held.
            let text = "\n*** UNCAUGHT EXCEPTION \(e.name.rawValue): \(e.reason ?? "")\n" + e.callStackSymbols.joined(separator: "\n") + "\n"
            text.withCString { Log.rawWrite($0) }
            Log.dumpCrumbs()
            if Log.crashFD >= 0 { fsync(Log.crashFD) }
            // abort() follows → the SIGABRT handler adds a native backtrace.
        }
        for (sig, _) in sigs {
            signal(sig) { s in
                if s >= 0 && s < 33, let msg = Log.sigTable[Int(s)] { Log.rawWrite(msg) } else { Log.rawWrite(Log.txtUnknown) }
                Log.dumpCrumbs()
                Log.rawWrite(Log.txtTrace)
                let n = backtrace(Log.frames, 64)
                if Log.crashFD >= 0 {
                    backtrace_symbols_fd(Log.frames, n, Log.crashFD)
                    fsync(Log.crashFD)
                }
                signal(s, SIG_DFL)
                raise(s)
            }
        }
    }
}

func vlog(_ s: @autoclosure () -> String) { Log.write(s()) }
