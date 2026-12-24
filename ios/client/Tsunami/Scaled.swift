import SwiftUI

/// A font that grows and shrinks with the phone's text size, from the size the design gives.
private struct ScaledFont: ViewModifier {
    @ScaledMetric private var size: CGFloat
    let weight: Font.Weight
    let design: Font.Design

    init(size: CGFloat, weight: Font.Weight, design: Font.Design) {
        _size = ScaledMetric(wrappedValue: size, relativeTo: .body)
        self.weight = weight
        self.design = design
    }

    func body(content: Content) -> some View {
        content.font(.system(size: size, weight: weight, design: design))
    }
}

extension View {
    /// `.font(.system(size:))` that follows Dynamic Type.
    func scaled(_ size: CGFloat, _ weight: Font.Weight = .regular, design: Font.Design = .default) -> some View {
        modifier(ScaledFont(size: size, weight: weight, design: design))
    }
}

/// A length that follows the phone's text size: row heights and the like.
struct ScaledLength {
    static func of(_ points: CGFloat) -> CGFloat {
        UIFontMetrics(forTextStyle: .body).scaledValue(for: points)
    }
}

/// The sizes of a list of chats, the same in the sidebar and in search: both read them here, so
/// that one can't change without the other.
enum ChatList {
    static let title: CGFloat = 17
    static let row: CGFloat = 46
    static let icon: CGFloat = 20
    static let gap: CGFloat = 13
    static let section: CGFloat = 15
    static let date: CGFloat = 14
    static let snippet: CGFloat = 15
}
