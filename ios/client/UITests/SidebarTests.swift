import XCTest

/// The sidebar under the chat: pulled, flicked, dropped short, tapped away, and out of the
/// way of scrolling.
final class SidebarTests: XCTestCase {
    private var app: XCUIApplication!

    override func setUp() {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchOnPort()
    }

    private var newSession: XCUIElement { app.buttons["New session"] }
    private func at(_ x: Double, _ y: Double) -> XCUICoordinate { app.coordinate(withNormalizedOffset: CGVector(dx: x, dy: y)) }
    private func drag(_ from: XCUICoordinate, _ to: XCUICoordinate, _ speed: XCUIGestureVelocity = .default, hold: Double = 0) {
        from.press(forDuration: 0.01, thenDragTo: to, withVelocity: speed, thenHoldForDuration: hold)
    }
    private var isOpen: Bool { newSession.waitForExistence(timeout: 1) && newSession.isHittable }

    func testPullOpensFromTheMiddle() {
        drag(at(0.4, 0.5), at(0.95, 0.5), .slow, hold: 0.3)
        XCTAssertTrue(isOpen)
        drag(at(0.9, 0.5), at(0.2, 0.5), .slow, hold: 0.3)
        XCTAssertFalse(isOpen)
    }

    func testDroppedShortGoesBack() {
        drag(at(0.3, 0.5), at(0.5, 0.5), .slow, hold: 0.5)
        XCTAssertFalse(isOpen)
    }

    func testFlickOpensAndCloses() {
        drag(at(0.3, 0.5), at(0.6, 0.5), .fast)
        XCTAssertTrue(isOpen)
        drag(at(0.9, 0.5), at(0.6, 0.5), .fast)
        XCTAssertFalse(isOpen)
    }

    func testMenuOpensAndEdgeCloses() {
        app.buttons["Chats"].tap()
        XCTAssertTrue(isOpen)
        at(0.95, 0.5).tap()
        XCTAssertFalse(isOpen)
    }

    private func type(_ text: String) -> XCUIElement {
        let box = app.textViews.firstMatch.exists ? app.textViews.firstMatch : app.textFields.firstMatch
        box.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 3))
        box.typeText(text)
        return box
    }

    func testDragHidesTheKeyboard() {
        let box = type("half a thought")
        drag(at(0.3, 0.3), at(0.9, 0.3), .slow, hold: 0.2)
        XCTAssertTrue(isOpen)
        XCTAssertFalse(app.keyboards.firstMatch.exists)
        at(0.95, 0.5).tap()
        XCTAssertFalse(isOpen)
        XCTAssertFalse(app.keyboards.firstMatch.exists)
        XCTAssertEqual(box.value as? String, "half a thought")
    }

    func testMenuButtonHidesTheKeyboard() {
        let box = type("half a thought")
        app.buttons["Chats"].tap()
        XCTAssertTrue(isOpen)
        XCTAssertTrue(app.keyboards.firstMatch.waitForNonExistence(timeout: 2))
        at(0.95, 0.5).tap()
        XCTAssertFalse(isOpen)
        sleep(1)
        XCTAssertFalse(app.keyboards.firstMatch.exists)
        XCTAssertEqual(box.value as? String, "half a thought")
    }

    func testScrollingStaysScrolling() {
        app.terminate()
        app.launchEnvironment["TSUNAMI_SEND"] = "A long reply"
        app.launchOnPort()
        let first = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch
        XCTAssertTrue(first.waitForExistence(timeout: 20))
        let last = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch
        sleep(12)
        // Mostly up, a little sideways: the list moves, the chat does not.
        drag(at(0.4, 0.3), at(0.55, 0.7), .default)
        XCTAssertFalse(isOpen)
        // Scrolled away from, a reply goes on without pulling the list back.
        for _ in 0..<4 { app.swipeDown(velocity: .fast) }
        let place = last.frame.minY
        sleep(3)
        XCTAssertEqual(last.frame.minY, place, accuracy: 2)
    }
}
