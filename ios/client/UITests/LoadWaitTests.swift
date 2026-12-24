import XCTest

/// A fresh install's first message waits minutes for the model (the engine prepares GPU programs for this iPhone). The chat said
/// nothing but a spinner, so that it looked hung. It now says the model's stage in words, and the line goes when the reply starts.
extension ChatModelTests {
    private var stage: XCUIElement { app.staticTexts["load-wait-stage"] }

    func testTheChatSaysWhatTheLoadIsDoingWhileTheFirstMessageWaits() throws {
        open(chats: nil, load: 24, speed: 60, firstLoad: true)
        send("hello")
        XCTAssertTrue(stage.waitForExistence(timeout: 15), "a spinner and no words")
        XCTAssertTrue(app.staticTexts["Loading. The first time takes a few minutes."].waitForExistence(timeout: 20))
        // The reply starts: the line is gone.
        eventually("the line goes when the reply starts", timeout: 60) { !self.stage.exists }
        eventually("a reply", timeout: 60) { !self.requests.isEmpty }
    }

    /// A model is prepared as its download ends; a message sent meanwhile waits for that preparation (no second load) and says so.
    func testAMessageSentWhileTheDownloadedModelIsPreparedWaitsForThatAndSaysSo() throws {
        open(chats: [Self.chats[3], Self.chats[0]], load: 20, speed: 60, firstLoad: true, more: ["TSUNAMI_REMOVE_FILES": Self.missingFile])
        let download = app.buttons.containing(NSPredicate(format: "label BEGINSWITH 'Download '")).firstMatch
        XCTAssertTrue(download.waitForExistence(timeout: 10))
        download.tap()
        XCTAssertTrue(input.waitForExistence(timeout: 30))
        eventually("it is being prepared", timeout: 30) { memory.last == "load \(Self.missing)" }
        send("Back again")
        XCTAssertTrue(stage.waitForExistence(timeout: 10), "a spinner and no words")
        XCTAssertTrue(app.staticTexts["Loading. The first time takes a few minutes."].waitForExistence(timeout: 15))
        eventually("the reply", timeout: 60) { !self.requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(memory.filter { $0 == "load \(Self.missing)" }.count, 1, "a second load: \(memory)")
    }
}
