import XCTest
@testable import TsunamiCore

/// The cup fills from the bottom row up, snaking: left to right, then right to left, row by row.
final class CupFillOrderTests: XCTestCase {
    func testTheCupFillsUpwardsSnakingRowByRow() {
        let rows = [[0, 1, 2], [0, 1, 2, 3], [1, 2]]  // top row first
        let order = CupFillOrder.order(rows: rows).map { "\($0.row):\($0.column)" }
        XCTAssertEqual(order, ["2:1", "2:2", "1:3", "1:2", "1:1", "1:0", "0:0", "0:1", "0:2"])
    }

    func testEveryDotIsFilledOnce() {
        let rows = [Array(0...8), Array(0...10), Array(0...8) + [10], Array(1...7)]
        let order = CupFillOrder.order(rows: rows)
        XCTAssertEqual(order.count, rows.reduce(0) { $0 + $1.count })
        XCTAssertEqual(Set(order.map { "\($0.row):\($0.column)" }).count, order.count)
    }
}
