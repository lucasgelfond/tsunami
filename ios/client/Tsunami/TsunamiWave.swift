import SwiftUI

/// Tsunami's unified B1 Tapered Wall dot-matrix wave: 15×10 uniform orthogonal grid
/// (pitch 64, dot radius 21.5), filling bottom-up row-by-row via `CupFillOrder`.
struct TsunamiWave: View {
    var color: Color = Theme.text
    /// How full the wave is, dot by dot from the bottom row up, snaking row by row; the rest is dim.
    var fill = 1.0

    private static let pitch: CGFloat = 64
    private static let radius: CGFloat = 21.5
    /// Row index -> y coordinate and occupied columns on the 15-column grid (B1 Tapered Wall).
    private static let rows: [(CGFloat, [Int])] = [
        (0,   [7, 8, 9, 10]),
        (64,  [5, 6, 7, 8, 9, 10, 11]),
        (128, [4, 5, 6, 7, 10, 11, 12]),
        (192, [3, 4, 5, 6, 11, 12]),
        (256, [3, 4, 5, 10, 11]),
        (320, [2, 3, 4, 5]),
        (384, [1, 2, 3, 4, 5, 6]),
        (448, [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13]),
        (512, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]),
        (576, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
    ]
    private static let box = CGRect(x: -21.5, y: -21.5, width: 13 * 64 + 43, height: 9 * 64 + 43)

    var body: some View {
        Canvas { context, size in
            let scale = min(size.width / Self.box.width, size.height / Self.box.height)
            let ox = (size.width - Self.box.width * scale) / 2
            let oy = (size.height - Self.box.height * scale) / 2
            let order = CupFillOrder.order(rows: Self.rows.map { $0.1 })
            let lit = Int((Double(order.count) * max(0, min(1, fill))).rounded())
            let r = Self.radius * scale
            for (index, dotAt) in order.enumerated() {
                let x = CGFloat(dotAt.column) * Self.pitch
                let y = Self.rows[dotAt.row].0
                let cx = ox + (x - Self.box.minX) * scale
                let cy = oy + (y - Self.box.minY) * scale
                let rect = CGRect(x: cx - r, y: cy - r, width: 2 * r, height: 2 * r)
                context.fill(Path(ellipseIn: rect), with: .color(index < lit ? color : Theme.button))
            }
        }
        .aspectRatio(Self.box.width / Self.box.height, contentMode: .fit)
        .accessibilityLabel("Tsunami")
    }
}
