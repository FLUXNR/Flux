import SwiftUI

/// "Sunset" theme: Vice-City-at-dusk palette, neon edges on dark glass, bold italic condensed type.
enum Theme {
    // Palette (Leonida dusk): teal #7AB3C9 · periwinkle #7679B5 · mint #C1E1CD · lavender #9993C3 · navy #2B3F5A
    static let tealP = Color(red: 0x7A / 255.0, green: 0xB3 / 255.0, blue: 0xC9 / 255.0)
    static let periwinkle = Color(red: 0x76 / 255.0, green: 0x79 / 255.0, blue: 0xB5 / 255.0)
    static let mint = Color(red: 0xC1 / 255.0, green: 0xE1 / 255.0, blue: 0xCD / 255.0)
    static let lavender = Color(red: 0x99 / 255.0, green: 0x93 / 255.0, blue: 0xC3 / 255.0)
    static let navy = Color(red: 0x2B / 255.0, green: 0x3F / 255.0, blue: 0x5A / 255.0)

    // Roles (names kept so the rest of the UI picks the palette up automatically)
    static let pink = tealP            // accent: active icons, switches, highlights
    static let orange = lavender       // warning / no signal
    static let violet = periwinkle
    static let teal = mint             // "signal OK"
    static let night = Color(red: 0x1B / 255.0, green: 0x28 / 255.0, blue: 0x3A / 255.0)

    static let sunset = LinearGradient(colors: [periwinkle, tealP], startPoint: .leading, endPoint: .trailing)
    static let sunsetDiag = LinearGradient(colors: [navy, periwinkle, tealP, mint], startPoint: .topLeading, endPoint: .bottomTrailing)
    static let edge = LinearGradient(colors: [tealP.opacity(0.8), lavender.opacity(0.6), periwinkle.opacity(0.8)],
                                     startPoint: .topLeading, endPoint: .bottomTrailing)
    static let logo = LinearGradient(colors: [lavender, tealP, mint], startPoint: .leading, endPoint: .trailing)

    /// Brand / big numbers only.
    static func display(_ size: CGFloat, _ weight: Font.Weight = .heavy) -> Font {
        .system(size: size, weight: weight, design: .default).width(.condensed).italic()
    }
    /// Everyday UI text: clean, upright, slightly condensed.
    static func ui(_ size: CGFloat, _ weight: Font.Weight = .semibold) -> Font {
        .system(size: size, weight: weight, design: .default)
    }
    static let panel = Color(red: 0x22 / 255.0, green: 0x33 / 255.0, blue: 0x4A / 255.0)   // deep navy glass
}

/// Dark glass panel with a neon gradient edge and a soft pink glow.
struct NeonPanel<S: InsettableShape>: ViewModifier {
    let shape: S
    var glow: Double = 0.35
    func body(content: Content) -> some View {
        content
            .background(shape.fill(Theme.panel.opacity(0.78)))
            .background(.ultraThinMaterial, in: shape)
            .overlay(shape.strokeBorder(Theme.tealP.opacity(0.18), lineWidth: 1))
            .shadow(color: .black.opacity(0.45), radius: 16, y: 6)
    }
}

extension View {
    func neonPanel<S: InsettableShape>(_ shape: S, glow: Double = 0.35) -> some View { modifier(NeonPanel(shape: shape, glow: glow)) }
    /// Fill text/symbols with the sunset gradient.
    func sunsetFill() -> some View { foregroundStyle(Theme.logo) }
}
