import XCTest

/// A reply that is cut off goes on from its last token: nothing written is lost, replaced or
/// written twice. The stand-in numbers its tokens, so it can tell whether it was asked to go
/// on with the turn it had begun, after the same prompt; the chats on disk show every word.
extension ChatModelTests {
    private static let thoughts = String(repeating: "Let me think about this carefully, one step at a time. ", count: 20)
    private static let pondered = "After all that thought: the answer is forty-two."
    private static let longReply = (1..<60).map { "\($0). A line of a long reply, to see that scrolling stays smooth while it grows." }.joined(separator: "\n\n")

    /// The last message of the chat that was asked `question`, as it is on the disk.
    private func reply(to question: String, _ folder: URL) -> [String: Any]? {
        let chats = (try? JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("tsunami_chats.json")))) as? [[String: Any]] ?? []
        let messages = chats.compactMap { $0["messages"] as? [[String: Any]] }.first { $0.contains { $0["content"] as? String == question } }
        return messages?.last
    }
    /// The reply right after `question`, wherever it stands in its chat.
    private func answer(to question: String, _ folder: URL) -> [String: Any]? {
        let chats = (try? JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("tsunami_chats.json")))) as? [[String: Any]] ?? []
        guard let messages = chats.compactMap({ $0["messages"] as? [[String: Any]] }).first(where: { $0.contains { $0["content"] as? String == question } }),
              let asked = messages.firstIndex(where: { $0["content"] as? String == question }), asked + 1 < messages.count else { return nil }
        return messages[asked + 1]
    }
    private func written(_ question: String, _ folder: URL) -> (thoughts: String, text: String) {
        let reply = reply(to: question, folder)
        return (reply?["reasoning"] as? String ?? "", reply?["content"] as? String ?? "")
    }
    private func events(_ name: String) -> [[String: Any]] {
        ((call("sim/log") as? [[String: Any]]) ?? []).filter { $0["event"] as? String == name }
    }

    private func ask(_ question: String, speed: Double = 25, more: [String: String] = [:]) throws -> URL {
        let folder = try chatsFolder()
        let other: [String: Any] = ["id": "other", "title": "Another chat", "updatedAt": 1, "modelId": Self.qwen, "messages": [
            ["id": UUID().uuidString, "role": "user", "content": "Hello", "reasoning": "", "toolEvents": [], "tokenCount": 0, "createdAt": 1],
            ["id": UUID().uuidString, "role": "assistant", "content": "Hello to you.", "reasoning": "", "toolEvents": [], "tokenCount": 3, "createdAt": 1],
        ]]
        try JSONSerialization.data(withJSONObject: [other]).write(to: folder.appendingPathComponent("tsunami_chats.json"))
        open(chats: nil, speed: speed, more: ["TSUNAMI_CHATS_FOLDER": folder.path].merging(more) { $1 })
        XCTAssertTrue(app.buttons["Chats"].waitForExistence(timeout: 15))
        startNewSession()
        send(question)
        return folder
    }

    /// Cut the reply off with `leave` once `far` has been written, come back with `back`, and see it through.
    private func cutOff(_ question: String, _ folder: URL, far: (String, String) -> Bool, leave: () -> Void, back: () -> Void,
                        file: StaticString = #filePath, line: UInt = #line) {
        // The disk lags behind by up to five seconds.
        eventually("far enough", timeout: 60, file: file, line: line) { let w = written(question, folder); return far(w.thoughts, w.text) }
        leave()
        sleep(2)
        var last = written(question, folder)
        XCTAssertTrue(far(last.thoughts, last.text), "what was written is gone", file: file, line: line)
        back()
        eventually("the reply is taken up again", timeout: 20, file: file, line: line) { app.buttons["Stop"].exists }
        let end = Date().addingTimeInterval(150)
        while reply(to: question, folder)?["cutOff"] != nil {
            let now = written(question, folder)
            XCTAssertTrue(now.thoughts.hasPrefix(last.thoughts) && now.text.hasPrefix(last.text),
                          "written before: \(last.thoughts.count) + \(last.text.count) characters, now replaced by \(now.thoughts.count) + \(now.text.count)", file: file, line: line)
            last = now
            if Date() > end { return XCTFail("the reply does not end", file: file, line: line) }
            usleep(500_000)
        }
        XCTAssertFalse(events("stop").isEmpty, "it was not ended in order", file: file, line: line)
        XCTAssertFalse(events("continue").isEmpty, "the whole reply was asked for again", file: file, line: line)
        for event in events("continue") {
            XCTAssertEqual(event["right"] as? Bool, true, "not the same prompt, or not its tokens: \(event)", file: file, line: line)
            XCTAssertGreaterThan(event["after"] as? Int ?? 0, 5, file: file, line: line)
        }
    }

    private func startNewSession() {
        openChats()
        eventually("a button for a new session") { app.buttons.matching(identifier: "New session").allElementsBoundByIndex.contains { $0.isHittable } }
        app.buttons.matching(identifier: "New session").allElementsBoundByIndex.first { $0.isHittable }?.tap()
    }
    private func home() { XCUIDevice.shared.press(.home) }
    private func openChats() { app.buttons["Chats"].tap() }
    private func chat(_ title: String) -> XCUIElement { app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH %@", title)).firstMatch }
    private func open(chat title: String) {
        openChats()
        XCTAssertTrue(chat(title).waitForExistence(timeout: 5), "no chat “\(title)”")
        chat(title).tap()
    }

    func testGoesOnMidThoughtAfterTheBackground() throws {
        let question = "Please ponder this", folder = try ask(question)
        cutOff(question, folder, far: { thoughts, _ in thoughts.count > 60 }, leave: home) { sleep(2); app.activate() }
        XCTAssertEqual(written(question, folder).thoughts, Self.thoughts)
        XCTAssertEqual(written(question, folder).text, Self.pondered)
    }

    func testGoesOnMidAnswerAfterTheBackground() throws {
        let question = "A long reply please", folder = try ask(question, speed: 60)
        cutOff(question, folder, far: { $1.count > 200 }, leave: home) { sleep(2); app.activate() }
        XCTAssertEqual(written(question, folder).text, Self.longReply)
    }

    func testGoesOnMidThoughtAfterAnotherChat() throws {
        let question = "Please ponder this", folder = try ask(question)
        cutOff(question, folder, far: { thoughts, _ in thoughts.count > 60 }, leave: { open(chat: "Another chat") }) {
            XCTAssertTrue(app.staticTexts["Hello to you."].waitForExistence(timeout: 5))
            open(chat: "Please ponder")
        }
        XCTAssertEqual(written(question, folder).thoughts, Self.thoughts)
        XCTAssertEqual(written(question, folder).text, Self.pondered)
    }

    func testGoesOnMidAnswerAfterANewSession() throws {
        let question = "A long reply please", folder = try ask(question, speed: 60)
        cutOff(question, folder, far: { $1.count > 200 }, leave: startNewSession) { open(chat: "A long reply") }
        XCTAssertEqual(written(question, folder).text, Self.longReply)
    }

    func testGoesOnMidThoughtAfterALaunch() throws {
        let question = "Please ponder this", folder = try ask(question)
        cutOff(question, folder, far: { thoughts, _ in thoughts.count > 60 }, leave: home) {
            app.terminate()
            app.launchOnPort()
        }
        XCTAssertEqual(written(question, folder).thoughts, Self.thoughts)
        XCTAssertEqual(written(question, folder).text, Self.pondered)
    }

    /// The tool ran before the cut: its result goes along, and it does not run again.
    func testGoesOnAfterAToolRound() throws {
        let question = "Compute at length", folder = try ask(question, speed: 60, more: [:])
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 20))
        app.buttons["Allow once"].tap()
        cutOff(question, folder, far: { thoughts, _ in thoughts.count > 60 }, leave: home) { sleep(2); app.activate() }
        XCTAssertFalse(app.buttons["Allow once"].exists, "the tool is asked for again")
        XCTAssertEqual((reply(to: question, folder)?["toolEvents"] as? [[String: Any]])?.map { $0["output"] as? String }, ["42"])
        XCTAssertEqual(written(question, folder).thoughts, String(repeating: "The result is there. ", count: 20))
        let told = ((call("sim/log") as? [[String: Any]]) ?? []).last { $0["event"] as? String == "chat" && $0["stream"] as? Bool == true }
        XCTAssertEqual(told?["tools"] as? [String], ["42"])
    }

    private static let bigFile = (1...40).map { "Line \($0): a \"quoted\" café ☕ \\ and more." }.joined(separator: "\n")

    /// A file is cut off while it is written: its text stays, goes on from there, and is saved whole, once.
    private func cutAFile(_ question: String, leave: () -> Void, back: () -> Void, file: StaticString = #filePath, line: UInt = #line) throws {
        let folder = try ask(question, speed: 7) // so that it is not whole before it is cut off
        func calls() -> [[String: Any]] { reply(to: question, folder)?["toolEvents"] as? [[String: Any]] ?? [] }
        func written() -> String { calls().first?["arguments"] as? String ?? "" }
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 20), "it is not asked before it writes", file: file, line: line)
        app.buttons["Allow once"].tap()
        eventually("the file is being written", timeout: 40, file: file, line: line) { written().count > 100 }
        leave()
        sleep(2)
        var last = written()
        XCTAssertGreaterThan(last.count, 100, "what was written of the file is gone", file: file, line: line)
        back()
        eventually("the reply is taken up again", timeout: 20, file: file, line: line) { app.buttons["Stop"].exists }
        XCTAssertEqual(app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Didn’t save")).count, 0, file: file, line: line)
        let end = Date().addingTimeInterval(90)
        while reply(to: question, folder)?["cutOff"] != nil {
            let now = written()
            XCTAssertTrue(now.hasPrefix(last), "written of the file before: \(last.count) characters, now replaced by \(now.count)", file: file, line: line)
            last = now
            XCTAssertFalse(app.buttons["Allow once"].exists, "it is asked about twice", file: file, line: line)
            if Date() > end { return XCTFail("the file does not get finished", file: file, line: line) }
            usleep(300_000)
        }
        let call = try XCTUnwrap(calls().first, file: file, line: line)
        XCTAssertEqual(calls().count, 1, "the file was written twice", file: file, line: line)
        let arguments = try XCTUnwrap(JSONSerialization.jsonObject(with: Data((call["arguments"] as? String ?? "").utf8)) as? [String: String], file: file, line: line)
        XCTAssertEqual(arguments["text"], Self.bigFile, "not the file an uninterrupted reply writes", file: file, line: line)
        XCTAssertEqual(call["output"] as? String, "Saved big.md.", file: file, line: line)
        // Once after the answer, once after the return.
        XCTAssertEqual(events("continue").map { $0["right"] as? Bool }, [true, true], file: file, line: line)
    }

    // MARK: asked before it writes

    private func calls(_ question: String, _ folder: URL) -> [[String: Any]] { reply(to: question, folder)?["toolEvents"] as? [[String: Any]] ?? [] }

    func testAFileIsAskedAboutBeforeItIsWritten() throws {
        let question = "Write a big file", folder = try ask(question, speed: 15)
        XCTAssertTrue(app.staticTexts["Save big.md?"].waitForExistence(timeout: 20))
        sleep(6) // and while the question stands, nothing more is written
        let before = calls(question, folder).first?["arguments"] as? String ?? ""
        XCTAssertTrue(before.contains("big.md"), before)
        XCTAssertLessThan(before.count, 80, "its text was already being written")
        app.buttons["Allow once"].tap()
        eventually("the reply ends", timeout: 60) { reply(to: question, folder)?["cutOff"] == nil }
        XCTAssertEqual(calls(question, folder).map { $0["output"] as? String }, ["Saved big.md."])
        XCTAssertEqual(events("continue").map { $0["right"] as? Bool }, [true])
        XCTAssertFalse(app.buttons["Allow once"].exists)

        // What is on disk is the whole text, with nothing lost or doubled where it stopped to ask.
        let call = try XCTUnwrap(calls(question, folder).first?["arguments"] as? String)
        let meant = try XCTUnwrap((JSONSerialization.jsonObject(with: Data(call.utf8)) as? [String: Any])?["text"] as? String)
        XCTAssertGreaterThan(meant.count, 1000)
        send("readback")
        eventually("the file is read", timeout: 40) { calls("readback", folder).first?["output"] as? String == meant }
    }

    func testAFileThatIsRefusedIsNeverWritten() throws {
        let question = "Write a big file", folder = try ask(question, speed: 15)
        XCTAssertTrue(app.buttons["No"].waitForExistence(timeout: 20))
        app.buttons["No"].tap()
        eventually("the reply ends", timeout: 60) { reply(to: question, folder)?["cutOff"] == nil }
        let call = try XCTUnwrap(calls(question, folder).first)
        XCTAssertEqual(call["refused"] as? Bool, true)
        XCTAssertLessThan((call["arguments"] as? String ?? "").count, 80, "it went on being written")
        let whole = try? JSONSerialization.jsonObject(with: Data((call["arguments"] as? String ?? "").utf8)) as? [String: String]
        XCTAssertEqual(whole, ["action": "write", "name": "big.md"], "it would be drawn as still being written")
        XCTAssertTrue(events("continue").isEmpty)
        let told = ((self.call("sim/log") as? [[String: Any]]) ?? []).last { $0["event"] as? String == "chat" && $0["stream"] as? Bool == true }
        XCTAssertEqual(told?["tools"] as? [String], ["The user said no."], "the model was not told")
    }

    /// The question stands while the app is ended; the answer then holds for this call to its end.
    func testTheQuestionAndItsAnswerOutliveALaunch() throws {
        let question = "Write a big file", folder = try ask(question, speed: 8)
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 20))
        home(); sleep(1); app.terminate(); app.launchOnPort()
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 20), "the question is gone")
        app.buttons["Allow once"].tap()
        eventually("it is being written", timeout: 40) { (calls(question, folder).first?["arguments"] as? String ?? "").count > 150 }
        home(); sleep(1); app.terminate(); app.launchOnPort()
        let end = Date().addingTimeInterval(90)
        while reply(to: question, folder)?["cutOff"] != nil, Date() < end {
            XCTAssertFalse(app.buttons["Allow once"].exists, "it is asked about twice")
            usleep(400_000)
        }
        XCTAssertEqual(calls(question, folder).map { $0["output"] as? String }, ["Saved big.md."])
    }

    func testAFileThatIsAlwaysAllowedIsWrittenInOneGo() throws {
        let folder = try ask("Hello"); _ = folder
        app.terminate()
        app.launchArguments += ["-tsunami_tool_files", "always"]
        app.launchOnPort()
        let question = "Write a big file"
        startNewSession()
        send(question)
        eventually("the reply ends", timeout: 60) { reply(to: question, folder) != nil && reply(to: question, folder)?["cutOff"] == nil }
        XCTAssertEqual(calls(question, folder).map { $0["output"] as? String }, ["Saved big.md."])
        XCTAssertTrue(events("stop").isEmpty && events("continue").isEmpty)
    }

    // MARK: in the order it happened

    private func steps(_ question: String, _ folder: URL) -> [(kind: String, text: String)] {
        (reply(to: question, folder)?["steps"] as? [[String: Any]] ?? []).map { ($0["kind"] as? String ?? "", $0["text"] as? String ?? "") }
    }

    /// What it thought before a tool stays where it was, and what it thinks after it comes below.
    func testAReplyIsKeptInTheOrderItHappened() throws {
        let question = "Compute this in steps, at length", folder = try ask(question, speed: 40)
        var last: [(kind: String, text: String)] = []
        let end = Date().addingTimeInterval(120)
        while reply(to: question, folder) == nil || reply(to: question, folder)?["cutOff"] != nil {
            if app.buttons["Allow once"].exists { app.buttons["Allow once"].tap() }
            let now = steps(question, folder)
            XCTAssertGreaterThanOrEqual(now.count, last.count)
            for (before, after) in zip(last, now) { XCTAssertTrue(before.kind == after.kind && after.text.hasPrefix(before.text), "a step changed: \(before) to \(after)") }
            last = now
            if Date() > end { return XCTFail("the reply does not end") }
            usleep(400_000)
        }
        let done = steps(question, folder)
        XCTAssertEqual(done.map(\.kind), ["thinking", "text", "tool", "thinking", "text"])
        XCTAssertTrue(done.first?.text.hasPrefix("First I think") == true && done[3].text.hasPrefix("The result is there"))
        XCTAssertEqual(done[1].text, "Let me compute it.")
        XCTAssertTrue(written(question, folder).text.hasPrefix("Let me compute it.\n\n1. A line"), "Copy has all of its words")
    }

    func testAFileGoesOnAfterTheBackground() throws {
        try cutAFile("Write a big file", leave: home) { sleep(2); app.activate() }
    }
    func testAFileGoesOnAfterAnotherChat() throws {
        try cutAFile("Write a big file", leave: { open(chat: "Another chat") }) {
            XCTAssertTrue(app.staticTexts["Hello to you."].waitForExistence(timeout: 5))
            open(chat: "Write a big file")
        }
    }
    /// With every character that is not ASCII written as an escape, so that many pieces end inside one.
    func testAFileOfEscapesGoesOnAfterALaunch() throws {
        try cutAFile("Write a big file in ascii", leave: home) {
            app.terminate()
            app.launchOnPort()
        }
    }

    /// The connection goes in the middle: the same way on as after leaving.
    func testGoesOnAfterALostConnection() throws {
        let question = "A long reply please", folder = try ask(question, speed: 60)
        eventually("far enough", timeout: 60) { written(question, folder).text.count > 200 }
        let before = written(question, folder).text
        _ = call("sim/leave", body: [:])
        eventually("the reply goes on", timeout: 30) { !events("continue").isEmpty }
        XCTAssertTrue(written(question, folder).text.hasPrefix(before))
        eventually("the reply ends", timeout: 120) { reply(to: question, folder)?["cutOff"] == nil }
        XCTAssertEqual(events("continue").first?["right"] as? Bool, true)
        XCTAssertEqual(written(question, folder).text, Self.longReply)
    }

    /// Left before the model said a word: there are no tokens to go on from, so it is asked again from the start.
    func testAReplyLeftBeforeItsFirstWordIsAnsweredOnReturn() throws {
        let question = "A long reply please, slowly", folder = try ask(question, speed: 60)
        sleep(2)
        XCTAssertEqual(written(question, folder).text, "", "it had begun already")
        home(); sleep(4); app.activate()
        eventually("the reply ends", timeout: 120) { reply(to: question, folder)?["cutOff"] == nil && !written(question, folder).text.isEmpty }
        XCTAssertEqual(written(question, folder).text, Self.longReply)
    }
    func testAReplyLeftBeforeItsFirstWordIsAnsweredAfterALaunch() throws {
        let question = "A long reply please, slowly", folder = try ask(question, speed: 60)
        sleep(2)
        home(); sleep(2); app.terminate(); app.launchOnPort()
        eventually("the reply ends", timeout: 120) { reply(to: question, folder)?["cutOff"] == nil && !written(question, folder).text.isEmpty }
        XCTAssertEqual(written(question, folder).text, Self.longReply)
    }

    /// The model was lost while the app was away: the reply says that it waits for the model, and goes on once it is there.
    private func loseTheModelWhileAway(_ question: String, _ folder: URL) -> String {
        eventually("far enough", timeout: 60) { written(question, folder).text.count > 200 }
        home()
        _ = call("sim/state", body: ["state": "idle", "load_seconds": 10])
        sleep(2)
        let before = written(question, folder).text
        app.activate()
        return before
    }

    func testAReplyWhoseModelWasLostSaysItIsLoadingAndGoesOn() throws {
        let question = "A long reply please", folder = try ask(question, speed: 40)
        let before = loseTheModelWhileAway(question, folder)
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Reloading '")).firstMatch.waitForExistence(timeout: 10), "nothing says why nothing moves")
        eventually("the reply ends", timeout: 120) { reply(to: question, folder)?["cutOff"] == nil }
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Reloading '")).firstMatch.exists)
        XCTAssertEqual(events("continue").map { $0["right"] as? Bool }, [true])
        XCTAssertTrue(written(question, folder).text.hasPrefix(before))
        XCTAssertEqual(written(question, folder).text, Self.longReply)
    }

    /// Stop while it waits for the model: everything written stays, as a stopped reply, and the next message is answered.
    func testStopWhileItWaitsForTheModelKeepsWhatWasWritten() throws {
        let question = "A long reply please", folder = try ask(question, speed: 40)
        let before = loseTheModelWhileAway(question, folder)
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Reloading '")).firstMatch.waitForExistence(timeout: 10))
        app.buttons["Stop"].tap()
        sleep(1)
        XCTAssertEqual(written(question, folder).text, before, "what was written changed")
        XCTAssertEqual(reply(to: question, folder)?["cutOff"] as? Bool, true, "it is not shown as stopped")
        XCTAssertFalse(app.staticTexts["The model stopped before it finished."].exists, "it is shown as lost")
        send("Hello")
        eventually("the new message is answered", timeout: 60) { answer(to: "Hello", folder).map { $0["cutOff"] == nil && !(($0["content"] as? String) ?? "").isEmpty } ?? false }
        XCTAssertEqual(answer(to: question, folder)?["content"] as? String, before, "what was written changed")
        XCTAssertEqual(answer(to: question, folder)?["cutOff"] as? Bool, true, "it is not shown as stopped any more")
        XCTAssertTrue(events("continue").isEmpty, "the stopped reply went on")
    }

    /// Pulling the screen down (the app becomes inactive, not yet background) already ends the reply in order, while the
    /// GPU is still the app's; back in front it goes on at once, with nothing lost or doubled.
    func testPullingDownTheScreenEndsTheReplyInOrderAndItGoesOnAtOnce() throws {
        let question = "A long reply please", folder = try ask(question, speed: 40)
        eventually("far enough", timeout: 60) { written(question, folder).text.count > 200 }
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        springboard.coordinate(withNormalizedOffset: CGVector(dx: 0.25, dy: 0.0)).press(forDuration: 0.1, thenDragTo: springboard.coordinate(withNormalizedOffset: CGVector(dx: 0.25, dy: 0.75)))
        eventually("it ends in order while the screen is down", timeout: 10) { !events("stop").isEmpty }
        app.activate()
        eventually("the reply ends", timeout: 120) { reply(to: question, folder)?["cutOff"] == nil }
        XCTAssertEqual(events("continue").first?["right"] as? Bool, true)
        XCTAssertEqual(written(question, folder).text, Self.longReply)
    }

    func testAStoppedReplyStaysStoppedInAnotherChatAndBack() throws {
        let question = "A long reply please", folder = try ask(question)
        eventually("far enough", timeout: 60) { written(question, folder).text.count > 100 }
        app.buttons["Stop"].tap()
        open(chat: "Another chat")
        open(chat: "A long reply")
        XCTAssertTrue(app.staticTexts["Stopped"].waitForExistence(timeout: 5))
        sleep(4)
        XCTAssertTrue(events("continue").isEmpty, "a stopped reply goes on")
        XCTAssertNil(reply(to: question, folder)?["open"])
    }
}
