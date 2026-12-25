import SwiftUI

extension Glyph {
    /// How much of the glyph's box is empty on its right, in its 24-point grid, before the
    /// line's own width: where the drawing ends.
    fileprivate var emptyRight: CGFloat {
        switch self {
        case .forward: 9
        case .down, .up: 6
        case .tick: 5
        case .clock: 3.5
        case .add, .download, .done: 2.5
        default: 0
        }
    }
}

extension GlyphIcon {
    /// Lines the icon up by what is drawn, not by its box: the drawing, not the empty space
    /// after it, ends at the right edge, where the numbers and the lines of its row end.
    func flushRight() -> some View {
        padding(.trailing, -max(glyph.emptyRight * size / 24 - 1.8 * size / 24 / 2, 0))
    }
}
