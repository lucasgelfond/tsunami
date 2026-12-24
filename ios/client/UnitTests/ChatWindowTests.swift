@testable import TsunamiCore
import XCTest

final class ChatWindowTests: XCTestCase {
    func testAChatOpensWithItsLatestMessagesAndAShortOneWithAll() {
        var window = ChatWindow()
        XCTAssertEqual(window.start(in: "a", count: 200), 176, "before the list was told of the chat")
        window.open("a", count: 200)
        XCTAssertEqual(window.start(in: "a", count: 200), 176)
        window.open("b", count: 5)
        XCTAssertEqual(window.start(in: "b", count: 5), 0)
    }

    func testNothingGoesAwayAboveAsTheChatGrows() {
        var window = ChatWindow()
        window.open("a", count: 30)
        XCTAssertEqual(window.start(in: "a", count: 30), 6)
        XCTAssertEqual(window.start(in: "a", count: 90), 6)
    }

    func testEarlierMessagesComeInStepsUpToTheFirst() {
        var window = ChatWindow()
        window.open("a", count: 60)
        XCTAssertEqual(window.start(in: "a", count: 60), 36)
        XCTAssertTrue(window.showEarlier(from: 36)); XCTAssertEqual(window.start(in: "a", count: 60), 12)
        XCTAssertTrue(window.showEarlier(from: 12)); XCTAssertEqual(window.start(in: "a", count: 60), 0)
        XCTAssertFalse(window.showEarlier(from: 0))
    }

    func testAMessageFoundBySearchIsThere() {
        var window = ChatWindow()
        window.open("a", count: 200)
        XCTAssertEqual(window.start(in: "a", count: 200, revealed: 10), 8)
        XCTAssertEqual(window.start(in: "a", count: 200, revealed: 0), 0)
        XCTAssertEqual(window.start(in: "a", count: 200, revealed: 190), 176)
    }

    func testMessagesTakenAwayLeaveAValidStart() {
        var window = ChatWindow()
        window.open("a", count: 100)
        XCTAssertEqual(window.start(in: "a", count: 10), 9)
        XCTAssertEqual(window.start(in: "a", count: 0), 0)
    }
}
