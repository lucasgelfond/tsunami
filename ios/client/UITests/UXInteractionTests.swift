import XCTest

/// Verifies Tsunami branding, fresh chat on launch, natural keyboard swipe-down dismissal,
/// and queued follow-up messages (no "Queued" label, cancel X to the right, auto-send on turn end).
extension ChatModelTests {
    func testFreshChatOnLaunchKeepsPreviousChatsInSidebar() throws {
        let folder = try chatsFolder()
        let saved: [[String: Any]] = [[
            "id": "prev-chat-1",
            "title": "Previous alpine chat",
            "updatedAt": 100,
            "modelId": Self.qwen,
            "messages": [
                ["id": UUID().uuidString, "role": "user", "content": "Tell me about tea", "reasoning": "", "toolEvents": [], "tokenCount": 0, "createdAt": 1],
                ["id": UUID().uuidString, "role": "assistant", "content": "It is tea.", "reasoning": "", "toolEvents": [], "tokenCount": 4, "createdAt": 2],
            ],
        ]]
        try JSONSerialization.data(withJSONObject: saved).write(to: folder.appendingPathComponent("tsunami_chats.json"))

        open(chats: nil, more: ["TSUNAMI_CHATS_FOLDER": folder.path])
        XCTAssertTrue(app.staticTexts["Tsunami"].waitForExistence(timeout: 15), "nav title should say Tsunami")
        XCTAssertTrue(app.staticTexts["What’s on your mind?"].waitForExistence(timeout: 10), "launch should open to a fresh blank chat")
        XCTAssertFalse(app.staticTexts["It is tea."].exists, "previous chat should not open automatically")

        app.buttons["Chats"].tap()
        XCTAssertTrue(app.descendants(matching: .any)["Previous alpine chat"].firstMatch.waitForExistence(timeout: 5), "previous chat must remain in sidebar")
    }

    func testSwipeDownDismissesKeyboardOnEmptyAndShortChats() throws {
        open(chats: [])
        XCTAssertTrue(input.waitForExistence(timeout: 15))
        input.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 6), "keyboard did not appear")

        let win = app.windows.firstMatch
        win.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.28))
            .press(forDuration: 0.04, thenDragTo: win.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.74)), withVelocity: .fast, thenHoldForDuration: 0.05)
        XCTAssertTrue(app.keyboards.firstMatch.waitForNonExistence(timeout: 6), "swiping down on empty chat should dismiss keyboard")

        // Now test a short chat (1 message) where content does not fill the viewport.
        open(chats: [[
            "title": "Short chat", "model": Self.qwen,
            "messages": [["user", "Hello"], ["assistant", "Hi there."]],
        ]])
        XCTAssertTrue(app.staticTexts["Hi there."].waitForExistence(timeout: 15))
        input.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 6))

        win.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.25))
            .press(forDuration: 0.04, thenDragTo: win.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.78)), withVelocity: .fast, thenHoldForDuration: 0.05)
        XCTAssertTrue(app.keyboards.firstMatch.waitForNonExistence(timeout: 6), "swiping down on short chat should dismiss keyboard")
    }

    func testQueuedFollowUpMessagesCanBeRemovedAndAutoSendWhenTurnEnds() throws {
        open(chats: [[
            "title": "Queue test", "model": Self.qwen,
            "messages": [["user", "Tell me about tea"], ["assistant", "It is tea."]],
        ]], speed: 15)
        XCTAssertTrue(input.waitForExistence(timeout: 15))
        input.tap()
        input.typeText("Please ponder this")
        app.buttons["Send"].tap()
        XCTAssertTrue(app.buttons["Stop"].waitForExistence(timeout: 15))

        // Queue two follow-ups while the first turn streams.
        input.typeText("First follow up")
        XCTAssertTrue(app.buttons["Queue"].waitForExistence(timeout: 5))
        app.buttons["Queue"].tap()

        input.typeText("Second follow up")
        XCTAssertTrue(app.buttons["Queue"].waitForExistence(timeout: 5))
        app.buttons["Queue"].tap()

        XCTAssertTrue(app.staticTexts["First follow up"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Second follow up"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["Queued"].exists, "queued row should not display 'Queued' text")

        // Cancel the first queued item with its X button.
        let cancelButtons = app.buttons.matching(identifier: "Remove queued message")
        XCTAssertEqual(cancelButtons.count, 2)
        cancelButtons.element(boundBy: 0).tap()
        XCTAssertTrue(app.staticTexts["First follow up"].waitForNonExistence(timeout: 5), "removed queued message should disappear")
        XCTAssertTrue(app.staticTexts["Second follow up"].exists)

        // Wait for the remaining queued message to be promoted and answered automatically.
        eventually("the remaining queued message was sent to the engine", timeout: 60) {
            self.requests.contains { ($0["text"] as? String)?.contains("Second follow up") == true }
        }
        XCTAssertTrue(app.buttons["Remove queued message"].waitForNonExistence(timeout: 10), "queued X button should vanish once promoted")
    }
}
