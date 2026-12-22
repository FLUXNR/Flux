// swift-tools-version:5.9
import PackageDescription
import Foundation

// Info.plist and the logo are embedded in the executable, so camera/microphone prompts and
// branding also work when the app is run straight from Xcode or `swift run`.
let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().path
func embed(_ section: String, _ path: String) -> [String] {
    ["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", section, "-Xlinker", packageDir + "/" + path]
}

let package = Package(
    name: "Flux",
    platforms: [.macOS("26.0")],
    targets: [
        .executableTarget(
            name: "Flux",
            path: "Sources/Flux",
            exclude: ["Info.plist"],
            linkerSettings: [
                .unsafeFlags(embed("__info_plist", "Sources/Flux/Info.plist")
                             + embed("__flux_icon", "Resources/AppIcon-1024.png")
                             + embed("__flux_orb", "Resources/Mark-512.png"))
            ]
        )
    ]
)
