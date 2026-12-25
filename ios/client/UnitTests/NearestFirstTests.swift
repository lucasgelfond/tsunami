import XCTest
@testable import TsunamiCore

final class NearestFirstTests: XCTestCase {
    func testItStartsAtTheChosenOneAndTakesItsNeighboursInTurn() {
        XCTAssertEqual(NearestFirst.order(count: 7, from: 3), [3, 4, 2, 5, 1, 6, 0])
    }

    func testAtAnEndItGoesOneWay() {
        XCTAssertEqual(NearestFirst.order(count: 4, from: 0), [0, 1, 2, 3])
        XCTAssertEqual(NearestFirst.order(count: 4, from: 3), [3, 2, 1, 0])
    }
}
