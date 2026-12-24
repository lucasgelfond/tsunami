import XCTest

/// The first screen (hardware profile): opening a row grows the content and the screen scrolls as one; what is above the
/// row keeps its size and place.
final class FirstScreenTests: XCTestCase {
    var app: XCUIApplication!

    override func tearDown() {
        app?.terminate()
        super.tearDown()
    }

    private func row(_ title: String) -> XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH %@", title)).firstMatch
    }
    /// A tap on the row's own line, which stays where it is when the row opens.
    private func tapLine(of row: XCUIElement) {
        row.coordinate(withNormalizedOffset: .zero).withOffset(CGVector(dx: 120, dy: 30)).tap()
    }

    func testOpeningRowsDoesNotShrinkWhatIsAboveAndTheEndIsReachedByScrolling() throws {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_SCREEN"] = "startDone"
        app.launchOnPort()
        let title = app.staticTexts["Hardware profile complete"]
        XCTAssertTrue(title.waitForExistence(timeout: 30))
        let first = row("Storage speed")
        XCTAssertTrue(first.waitForExistence(timeout: 5))
        tapLine(of: first)
        Thread.sleep(forTimeInterval: 0.6)
        let titleBefore = title.frame, firstBefore = first.frame
        for name in ["Memory speed", "GPU math", "Unpacking quants", "KV cache"] {
            let next = row(name)
            XCTAssertTrue(next.exists, name)
            tapLine(of: next)
            Thread.sleep(forTimeInterval: 0.6)
            XCTAssertEqual(title.frame.width, titleBefore.width, accuracy: 1, "the title changed size when \(name) opened")
            XCTAssertEqual(title.frame.height, titleBefore.height, accuracy: 1, "the title changed size when \(name) opened")
            XCTAssertEqual(title.frame.origin.y, titleBefore.origin.y, accuracy: 1, "the title moved when \(name) opened")
            XCTAssertEqual(first.frame.height, firstBefore.height, accuracy: 1, "the row above changed size when \(name) opened")
            XCTAssertEqual(first.frame.origin.y, firstBefore.origin.y, accuracy: 1, "the row above moved when \(name) opened")
        }
        let button = app.buttons["Pick a model"]
        var swipes = 0
        while !button.isHittable, swipes < 6 { app.swipeUp(); swipes += 1 }
        XCTAssertTrue(button.isHittable, "the end of the screen can't be scrolled to")
    }
}
