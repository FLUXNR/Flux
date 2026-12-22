import AppKit
import MachO
import SwiftUI

/// App name + logo. The logo PNGs are linked into the executable (see Package.swift `-sectcreate`), so they work
/// whether or not the .app has a Resources folder.
enum Branding {
    static let name = "Flux"

    private static func section(_ name: String) -> Data? {
        var size: UInt = 0
        let mh = #dsohandle.assumingMemoryBound(to: mach_header_64.self)
        guard let p = getsectiondata(mh, "__TEXT", name, &size), size > 0 else { return nil }
        return Data(bytes: p, count: Int(size))
    }

    /// Full app icon (orb on the dark tile), for the Dock.
    static let appIcon: NSImage? = section("__flux_icon").flatMap { NSImage(data: $0) }
    /// Just the glossy orb (transparent background), for in-app branding.
    static let orb: NSImage? = section("__flux_orb").flatMap { NSImage(data: $0) }
}

/// The orb logo as a SwiftUI view (falls back to a plain green circle if the image is missing).
struct FluxOrb: View {
    var size: CGFloat
    var body: some View {
        Group {
            if let img = Branding.orb {
                Image(nsImage: img).resizable().interpolation(.high).aspectRatio(contentMode: .fit)
            } else {
                Circle().fill(Color(red: 0.09, green: 0.69, blue: 0.17))
            }
        }
        .frame(width: size, height: size)
        .shadow(color: Theme.tealP.opacity(0.35), radius: size * 0.2)
    }
}
