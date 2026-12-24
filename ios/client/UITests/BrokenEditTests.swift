import XCTest

/// An edit call that is lost is ended as soon as that shows: the key `old` twice, or an `old` that is a whole page and no text
/// after it. At 1.2 tokens a second such a call would run for half an hour and then fail. The reply ends in order, the call
/// is shown as not saved, and the model is told why in the tool's answer, so that it can try again with a small one.
extension ChatModelTests {
    private func lost(_ message: String, reason: String, file: StaticString = #filePath, line: UInt = #line) throws {
        let folder = try chatsFolder()
        open(chats: nil, speed: 25, more: ["TSUNAMI_CHATS_FOLDER": folder.path].merging(ProcessInfo.processInfo.environment["TSUNAMI_UNFIX"].map { ["TSUNAMI_UNFIX": $0] } ?? [:]) { $1 })
        send(message)
        // The question is for the file, as for any: it is asked once its name is known, and the person says yes.
        if app.buttons["Allow once"].waitForExistence(timeout: 20) { app.buttons["Allow once"].tap() }
        XCTAssertTrue(app.staticTexts["Not saved"].waitForExistence(timeout: 40), "the call was not ended as lost", file: file, line: line)
        XCTAssertFalse(app.buttons["Allow once"].exists, "it was asked about twice", file: file, line: line)
        // It was ended in order, and the model was given the reason with the call's answer.
        XCTAssertFalse(log.filter { $0["event"] as? String == "stop" }.isEmpty, "the reply was not ended in order", file: file, line: line)
        eventually("the model is told", timeout: 40) { requests.contains { !(($0["tools"] as? [String]) ?? []).isEmpty } }
        let told = requests.compactMap { ($0["tools"] as? [String])?.first }.first ?? ""
        XCTAssertTrue(told.hasPrefix(reason), "the model was told: \(told)", file: file, line: line)
        // It does not stay on the screen as writing, and nothing was saved.
        XCTAssertFalse(app.buttons["Wrote hangglide.html"].exists, file: file, line: line)
        XCTAssertFalse(app.buttons["Edited hangglide.html"].exists, file: file, line: line)
    }

    func testAnEditWithTheKeyOldTwiceEndsEarlyAndTheModelIsTold() throws {
        try lost("Please brokenedit now", reason: "Not saved: the call wrote “old” twice.")
    }

    func testAnEditWithAHugeOldAndNoTextEndsEarlyAndTheModelIsTold() throws {
        try lost("Please longold now", reason: "Not saved: “old” is longer than 2000 characters and no “text” follows it.")
    }
}

