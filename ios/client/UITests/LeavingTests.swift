import XCTest

/// The app left in the middle of a reply, against dev/sim/engine.py.
final class LeavingTests: XCTestCase {
    private var app: XCUIApplication!

    private func text(containing part: String) -> XCUIElement {
        app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", part)).firstMatch
    }
    /// The reply is a numbered list, whose numbers are labels of their own.
    private var secondLine: XCUIElement {
        app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "A line of a long reply")).element(boundBy: 1)
    }
    /// Ask for a reply of half a minute and wait until some of it is there.
    private func askForALongReply() {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_SEND"] = "A long reply please"
        app.launchOnPort()
        XCTAssertTrue(secondLine.waitForExistence(timeout: 30))
    }

    /// The app lives on behind another: the reply is taken up again and reaches its end.
    func testReturningTakesTheReplyUpAgain() {
        askForALongReply()
        XCUIDevice.shared.press(.home)
        sleep(4)
        app.activate()
        XCTAssertTrue(text(containing: "A long reply please").waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["Stop"].waitForExistence(timeout: 20), "the reply does not go on")
        XCTAssertTrue(app.buttons["Send"].waitForExistence(timeout: 120), "the reply does not end")
        XCTAssertFalse(app.staticTexts["Stopped"].exists)
    }

    /// iOS ends the app behind another: the question and what was written are still there.
    func testEndedInTheBackgroundKeepsWhatWasWritten() {
        askForALongReply()
        XCUIDevice.shared.press(.home)
        sleep(1)
        relaunchAndLook()
    }

    /// And then the reply goes on by itself, to its end.
    func testEndedInTheBackgroundTakesTheReplyUpAgain() {
        askForALongReply()
        XCUIDevice.shared.press(.home)
        sleep(1)
        relaunch()
        XCTAssertTrue(app.buttons["Stop"].waitForExistence(timeout: 10), "the reply does not go on")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'tok/s decode'")).firstMatch.waitForExistence(timeout: 90), "the reply does not end")
        XCTAssertFalse(app.staticTexts["Stopped"].exists)
    }

    /// One the user stopped stays as it is.
    func testAStoppedReplyStaysStoppedAfterALaunch() {
        askForALongReply()
        app.buttons["Stop"].tap()
        XCTAssertTrue(app.staticTexts["Stopped"].waitForExistence(timeout: 5))
        XCUIDevice.shared.press(.home)
        sleep(1)
        relaunch()
        XCTAssertTrue(app.staticTexts["Stopped"].waitForExistence(timeout: 10))
        sleep(4)
        XCTAssertFalse(app.buttons["Stop"].exists, "a stopped reply goes on")
    }

    /// The app ends in front, in the middle of a reply.
    func testEndedInFrontKeepsWhatWasWritten() {
        askForALongReply()
        sleep(6)
        relaunchAndLook()
    }

    private func relaunch() {
        app.terminate()
        app.launchEnvironment["TSUNAMI_SEND"] = nil
        app.launchArguments += ["-tsunami_load_deaths", "0"]
        app.launchOnPort()
    }

    private func relaunchAndLook() {
        relaunch()
        if !secondLine.waitForExistence(timeout: 5) {
            // The app opens on a new chat: the one before is in the sidebar.
            app.buttons["Chats"].tap()
            let chat = text(containing: "long reply")
            XCTAssertTrue(chat.waitForExistence(timeout: 5), "the chat is gone")
            chat.tap()
        }
        XCTAssertTrue(text(containing: "A long reply please").waitForExistence(timeout: 5), "the question is gone")
        XCTAssertTrue(secondLine.waitForExistence(timeout: 5), "what was written is gone")
    }
}
