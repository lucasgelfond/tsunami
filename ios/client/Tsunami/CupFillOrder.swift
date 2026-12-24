/// The order in which the cup's dots fill during the hardware profile: from the bottom row up,
/// snaking: the bottom row left to right, the next right to left, and so on.
enum CupFillOrder {
    /// Each row's dotted columns, top row first, as the cup is drawn.
    /// Returns (row, column) pairs in fill order: bottom row first.
    static func order(rows: [[Int]]) -> [(row: Int, column: Int)] {
        var out: [(row: Int, column: Int)] = []
        for (step, row) in rows.indices.reversed().enumerated() {
            let columns = step.isMultiple(of: 2) ? rows[row] : rows[row].reversed()
            out += columns.map { (row: row, column: $0) }
        }
        return out
    }
}
