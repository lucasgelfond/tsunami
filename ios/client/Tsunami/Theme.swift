import SwiftUI
import UIKit

/// Tsunami's colors. Wherever Apple names one it is Apple's own, so it follows Increase
/// Contrast and the like. Ours are only the two page colors, the main button's white and the
/// five parts of the memory bar. No view writes a color of its own.
///
/// Names from before the redesign stay, each mapped to its new value, because other branches
/// still use them: see the list at the end of this file of those to rename later.
enum Theme {
    private static func dynamic(_ light: UInt32, _ dark: UInt32) -> Color {
        Color(UIColor { traits in
            let hex = traits.userInterfaceStyle == .dark ? dark : light
            return UIColor(
                red: CGFloat((hex >> 16) & 0xFF) / 255,
                green: CGFloat((hex >> 8) & 0xFF) / 255,
                blue: CGFloat(hex & 0xFF) / 255,
                alpha: 1
            )
        })
    }

    // MARK: ours

    /// The chat: pure black, its own layer beside the sidebar.
    static let chat = Color.black
    /// The sidebar and every other page.
    static let ground = Color(red: 14 / 255, green: 14 / 255, blue: 15 / 255)
    /// The main button.
    static let main = Color.white
    /// Text and icons on the main button: the page's own color.
    static let onMain = ground
    /// What dims the screen behind a sheet.
    static let scrim = Color.black.opacity(0.65)
    /// The shadow of a floating menu or sheet.
    static let shadow = Color.black.opacity(0.6)

    /// The five parts of a memory bar, under white figures.
    static let weightsPart = Color(red: 0x4F / 255, green: 0x6D / 255, blue: 0x89 / 255)
    static let expertsPart = Color(red: 0xA0 / 255, green: 0x62 / 255, blue: 0x2F / 255)
    static let drafterPart = Color(red: 0x46 / 255, green: 0x7A / 255, blue: 0x58 / 255)
    static let contextPart = Color(red: 0x7B / 255, green: 0x62 / 255, blue: 0x99 / 255)
    static let otherPart = Color(red: 0x66 / 255, green: 0x63 / 255, blue: 0x5E / 255)

    /// The round buttons of the chat's top bar: translucent dark grey, with a hairline edge.
    static let circle = Color(uiColor: .systemGray4).opacity(0.55)
    static let circleEdge = Color.white.opacity(0.08)

    // MARK: Apple's

    /// Cards and the message box.
    static let card = Color(uiColor: .secondarySystemGroupedBackground)
    /// Grey buttons.
    static let button = Color(uiColor: .secondarySystemFill)
    /// Tracks and fields.
    static let inset = Color(uiColor: .tertiarySystemFill)
    /// The one hairline.
    static let line = Color(uiColor: .separator)
    /// A sheet over the chat, and the cards and buttons in it: Apple's elevated pair. Only full
    /// pages use `ground`.
    static let sheet = Color(uiColor: .secondarySystemBackground)
    static let sheetCard = Color(uiColor: .tertiarySystemBackground)
    /// A held row's menu.
    static let menu = Color(uiColor: .tertiarySystemBackground)

    static let text = Color.primary
    static let muted = Color.secondary
    static let faint = Color(uiColor: .tertiaryLabel)
    /// A radio that is off, a precision that cannot be chosen, a field's placeholder.
    static let ring = Color(uiColor: .tertiaryLabel)
    static let red = Color(uiColor: .systemRed)
    /// The context ring: blue, orange from 85% of the context used, red from 95%, on a dark grey track (also the bar's free part).
    static let ringBlue = Color(uiColor: .systemBlue)
    static let ringOrange = Color(uiColor: .systemOrange)
    static let ringRed = Color(uiColor: .systemRed)
    static let ringTrack = Color(uiColor: .systemGray).opacity(0.36)
    /// The bar's track and its free part, in the sheet's card: darker than the card, as the card is lighter than the sheet.
    static let barTrack = Color(uiColor: .systemGray5)
    /// The stripes of memory no model may use.
    static let reserved = Color(uiColor: .systemGray3)
    /// Memory that is over: the "N GB over" number, the striped part of the bar, "Doesn't fit".
    static let over = Color(red: 0xF0 / 255, green: 0x89 / 255, blue: 0x7C / 255)

    // MARK: names from before the redesign that other branches still use
    // Rename after they are merged: sheetLine -> line, choice -> text, figure -> muted.

    static let sheetLine = line
    static let choice = text
    static let figure = muted
}
