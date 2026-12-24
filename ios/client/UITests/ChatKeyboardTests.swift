import XCTest

/// Like Messages: after Send the keyboard stays up and the message box keeps its focus, so that the next message is typed
/// with no tap. It goes down when the chat is scrolled or its area (not a button) is tapped.
extension ChatModelTests {
    private func focused(_ element: XCUIElement) -> Bool { (element.value(forKey: "hasKeyboardFocus") as? Bool) ?? false }

    func testTheKeyboardStaysUpAfterSendAndTheNextMessageNeedsNoTap() throws {
        open(chats: [Self.chats[0]], speed: 60)
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        input.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 5), "no keyboard to begin with")
        input.typeText("One")
        app.buttons["Send"].tap()
        eventually("the first reply", timeout: 30) { !self.requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        eventually("the reply ends") { self.app.buttons["Send"].exists }
        XCTAssertTrue(app.keyboards.firstMatch.exists, "the keyboard went down after Send")
        XCTAssertTrue(focused(input), "the message box lost its focus")
        // The second message: typed with no tap in between.
        app.typeText("Two")
        XCTAssertEqual(input.value as? String, "Two")
        app.buttons["Send"].tap()
        eventually("the second request", timeout: 30) { self.requests.filter { $0["stream"] as? Bool == true }.count == 2 }
        XCTAssertTrue(app.keyboards.firstMatch.exists, "the keyboard went down after the second Send")
    }

    /// A new session's first message, a slow reply: the keyboard is looked at at once, while the reply streams and at its end.
    func testTheKeyboardStaysUpThroughTheFirstMessageOfANewSession() throws {
        open(chats: [], speed: 8)
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        input.tap()
        input.typeText("What is tea?")
        app.buttons["Send"].tap()
        XCTAssertTrue(app.keyboards.firstMatch.exists, "the keyboard went down at Send")
        XCTAssertTrue(focused(input), "the message box lost its focus at Send")
        eventually("the reply streams", timeout: 30) { !self.requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        Thread.sleep(forTimeInterval: 1.5)
        XCTAssertTrue(app.keyboards.firstMatch.exists, "the keyboard went down while the reply streamed")
        XCTAssertTrue(focused(input), "the message box lost its focus while the reply streamed")
        app.typeText("More")
        XCTAssertEqual(input.value as? String, "More")
    }

    func testTheKeyboardGoesDownWhenTheChatAreaIsTapped() throws {
        open(chats: [Self.chats[0]])
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        input.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 5))
        app.staticTexts["It is tea."].firstMatch.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForNonExistence(timeout: 3), "the keyboard stays after a tap on the chat")
    }

    func testTheKeyboardGoesDownWhenTheChatIsScrolled() throws {
        open(chats: [Self.chats[0]])
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        input.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 5))
        app.staticTexts["It is tea."].firstMatch.swipeDown()
        XCTAssertTrue(app.keyboards.firstMatch.waitForNonExistence(timeout: 3), "the keyboard stays after scrolling the chat")
    }
}
