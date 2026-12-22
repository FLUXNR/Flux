import AppKit

Log.installCrashHandlers()
vlog("launch")
let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
