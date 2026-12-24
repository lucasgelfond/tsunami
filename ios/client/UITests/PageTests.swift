import XCTest

/// A page slides in from the right and a swipe from the left edge takes it back; in the
/// chat the same swipe opens the sidebar, so the two must not meet.
final class PageTests: XCTestCase {
    private var app: XCUIApplication!

    override func setUp() {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_SCREEN"] = "more"
        app.launchOnPort()
    }

    private func swipeFromLeftEdge() {
        let start = app.coordinate(withNormalizedOffset: CGVector(dx: 0.002, dy: 0.5))
        let end = app.coordinate(withNormalizedOffset: CGVector(dx: 0.9, dy: 0.5))
        start.press(forDuration: 0.05, thenDragTo: end, withVelocity: .slow, thenHoldForDuration: 0.1)
    }

    func testSwipeBackFromTheLeftEdgeClosesModels() {
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 15))
        swipeFromLeftEdge()
        XCTAssertTrue(app.staticTexts["Your models"].waitForNonExistence(timeout: 5), "the page is gone")
        XCTAssertTrue(app.staticTexts["Select model"].waitForExistence(timeout: 5), "the sheet it came from is back")
        XCTAssertFalse(app.buttons["New session"].isHittable, "the swipe did not open the sidebar")
    }

    func testTheBackButtonSlidesItBack() {
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 15))
        sleep(1) // the page has stopped sliding in
        app.buttons["Back"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForNonExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Select model"].waitForExistence(timeout: 5))
    }

    func testAShortSwipeLeavesThePageOpen() {
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 15))
        let start = app.coordinate(withNormalizedOffset: CGVector(dx: 0.002, dy: 0.5))
        let end = app.coordinate(withNormalizedOffset: CGVector(dx: 0.12, dy: 0.5))
        start.press(forDuration: 0.05, thenDragTo: end, withVelocity: .slow, thenHoldForDuration: 0.5)
        sleep(1)
        XCTAssertTrue(app.staticTexts["Your models"].exists, "dropped short, it goes back to where it was")
    }

    private func tapEdgeSwipe(velocity: XCUIGestureVelocity, hold: TimeInterval) {
        let start = app.coordinate(withNormalizedOffset: CGVector(dx: 0.002, dy: 0.5))
        let end = app.coordinate(withNormalizedOffset: CGVector(dx: 0.9, dy: 0.5))
        start.press(forDuration: 0.01, thenDragTo: end, withVelocity: velocity, thenHoldForDuration: hold)
    }

    /// Models, then a profile page over it: each swipe takes the top one back, and Models can be
    /// opened again at the end.
    func testPagesOverPagesGoBackOneByOneAndOpenAgain() {
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 15))
        app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Qwen 4 35B A3B, '")).firstMatch.tap()
        XCTAssertTrue(app.buttons["Profiles"].waitForExistence(timeout: 5))
        app.buttons["Profiles"].tap()
        XCTAssertTrue(app.staticTexts["GPU tuning"].waitForExistence(timeout: 10))
        XCTAssertFalse(app.staticTexts["Your models"].exists, "the page under it is out of the accessibility tree")
        swipeFromLeftEdge()
        XCTAssertTrue(app.staticTexts["GPU tuning"].waitForNonExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5))
        swipeFromLeftEdge()
        XCTAssertTrue(app.staticTexts["Your models"].waitForNonExistence(timeout: 5))
        let more = app.buttons["More models"]
        XCTAssertTrue(more.waitForExistence(timeout: 5))
        more.tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5), "it opens again")
    }

    /// A flick: the finger is up before the transition has well begun.
    func testAQuickFlickClosesThePageAndItOpensAgain() {
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 15))
        tapEdgeSwipe(velocity: .fast, hold: 0)
        XCTAssertTrue(app.staticTexts["Your models"].waitForNonExistence(timeout: 5), "the page is gone")
        let more = app.buttons["More models"]
        XCTAssertTrue(more.waitForExistence(timeout: 5))
        more.tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5), "it opens again")
        app.buttons["Back"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForNonExistence(timeout: 5), "and the button still takes it back")
    }

    /// What is under a page is out of the accessibility tree: a control behind it cannot be reached by
    /// VoiceOver or tapped by a test (the clock of the Select model sheet was, under Models).
    func testWhatIsUnderAPageCannotBeReached() {
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 15))
        sleep(1)
        XCTAssertFalse(app.staticTexts["Select model"].exists, "the sheet under Models is not in the tree")
        let behind = app.buttons.matching(NSPredicate(format: "label == 'Close' OR label == 'Profile, Default'"))
        XCTAssertEqual(behind.count, 0, "its buttons are not either")
        // Qwen's clock is there once, in Models; the sheet's own was a second one behind it.
        let qwen = app.buttons.matching(NSPredicate(format: "label == 'Work out the speed of Qwen 4 35B A3B'"))
        XCTAssertLessThanOrEqual(qwen.count, 1, "a clock behind the page would be a second one")
    }
}
