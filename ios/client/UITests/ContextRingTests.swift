import XCTest

extension ChatModelTests {
    private static let tea = String(repeating: "Tea is picked and dried. ", count: 64) // 1,600 characters: 400 tokens by the stand-in
    private static let tea2 = String(repeating: "Tea is picked and dried. ", count: 48) // 1,200: 300
    private var ring: XCUIElement { app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'context-ring-'")).firstMatch }
    private func row(_ part: String) -> XCUIElement { app.descendants(matching: .any)["context-row-\(part)"] }
    /// What the stand-in counts for a chat of those two messages: "Be brief." and an empty message are 14 tokens, and the rest is what was said.
    private static let counted = (system: 14, messages: 400 + 300 + 4)

    private func openWithChat(window: Int, more: [String: String] = [:]) {
        open(chats: [["title": "Tea", "model": Self.qwen, "messages": [["user", Self.tea], ["assistant", Self.tea2]]]], more: more)
        _ = call("sim/state", body: ["state": "ready", "context": window])
    }

    /// Blue at 41%, orange at 88%, red at 97% of one window (the thresholds are unit-tested in ContextUsageTests).
    func testTheRingChangesColorWhenTheContextFills() {
        openWithChat(window: 1751)
        XCTAssertTrue(app.buttons["context-ring-blue"].waitForExistence(timeout: 20))
        // The ring shows before the window is told: wait for its figure.
        eventually("the blue ring says 41%") { app.buttons["context-ring-blue"].value as? String == "41% used" }
        _ = call("sim/state", body: ["state": "ready", "context": 816])
        XCTAssertTrue(app.buttons["context-ring-orange"].waitForExistence(timeout: 10))
        // The ring shows before the window is told: wait for its figure.
        eventually("the orange ring says 88%") { app.buttons["context-ring-orange"].value as? String == "88% used" }
        _ = call("sim/state", body: ["state": "ready", "context": 740])
        XCTAssertTrue(app.buttons["context-ring-red"].waitForExistence(timeout: 10))
        // The ring shows before the window is told: wait for its figure.
        eventually("the red ring says 97%") { app.buttons["context-ring-red"].value as? String == "97% used" }
        XCTAssertEqual(app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'context-ring-'")).count, 1)
    }

    func testTheSheetSaysWhatFillsTheContextAndAddsUp() throws {
        openWithChat(window: 1751)
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
        ring.tap()
        XCTAssertTrue(app.staticTexts["Context window"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Context"].exists, "the sheet's title")
        XCTAssertTrue(app.staticTexts["41% used"].exists)
        let used = Self.counted.system + Self.counted.messages
        XCTAssertTrue(app.staticTexts["\(ContextUsage.tokens(used)) of \(ContextUsage.tokens(1751)) tokens"].exists, "the total")
        // The rows are what the engine counted, and with Free they are the window.
        let expected: [(String, Int)] = [("messages", Self.counted.messages), ("files", 0), ("tools", 0), ("system", Self.counted.system), ("free", 1751 - used)]
        var sum = 0
        for (part, tokens) in expected {
            XCTAssertTrue(row(part).exists, "no row \(part)")
            XCTAssertEqual(row(part).value as? String, "\(ContextUsage.tokens(tokens)), \(ContextUsage.percent(Double(tokens) / 1751))", part)
            sum += tokens
        }
        XCTAssertEqual(sum, 1751)
        XCTAssertFalse(row("reasoning").exists, "no thoughts are sent")
        XCTAssertEqual(row("messages").label, "Messages")
        XCTAssertEqual(row("files").label, "Files and tool results")
        XCTAssertEqual(row("system").label, "System prompt")
        // As tall as what it holds: not the whole screen, and the chat is still above it.
        let sheetTop = app.staticTexts["Context"].frame.minY
        XCTAssertGreaterThan(sheetTop, app.frame.height * 0.3, "the sheet is taller than its content")
        XCTAssertLessThan(row("free").frame.maxY, app.frame.height - 10, "the content is cut off")
        // Closed with ×, and tapped again.
        app.buttons["Close"].tap()
        eventually("the sheet is closed") { !app.staticTexts["Context window"].exists }
        ring.tap()
        XCTAssertTrue(app.staticTexts["Context window"].waitForExistence(timeout: 5))
    }

    /// The approved restyle: the content sits on the sheet (no card), a 40 pt bar and rows at least 40 pt tall, the ring button 48 pt.
    func testTheSheetHasNoCardAndTheBarAndRowsHaveTheDesignsSizes() {
        openWithChat(window: 1751)
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
        XCTAssertEqual(ring.frame.width, 48, accuracy: 1)
        XCTAssertEqual(ring.frame.height, 48, accuracy: 1)
        ring.tap()
        let bar = app.descendants(matching: .any)["context-bar"]
        XCTAssertTrue(bar.waitForExistence(timeout: 5))
        // The sheet is drawn a little smaller than the screen allows (the system's own scale), all of it alike, so the sizes are
        // taken in proportion: the bar is 40 pt tall in a 400 pt track (the screen less the sheet's 20 pt margins).
        let scale = bar.frame.width / (app.frame.width - 40)
        XCTAssertEqual(bar.frame.height, 40 * scale, accuracy: 1)
        // The content sits on the sheet, not on a card inside it: its edges are the sheet's margins, and all its lines have one edge.
        XCTAssertEqual(app.staticTexts["Context window"].frame.minX, bar.frame.minX, accuracy: 1)
        XCTAssertEqual(row("free").frame.minX, bar.frame.minX, accuracy: 1)
        XCTAssertEqual(row("free").frame.width, bar.frame.width, accuracy: 1)
        // Rows are 40 pt apart (a row's own frame is its text's): messages, files, tools, system, free.
        XCTAssertEqual((row("free").frame.minY - row("messages").frame.minY) / 4, 40 * scale, accuracy: 1)
    }

    func testTheToolsOfAMessageThatCouldNeedThemAreCounted() {
        open(chats: [["title": "Files", "model": Self.qwen, "messages": [["user", "Please save my notes as a file"], ["assistant", "Done."]]]])
        _ = call("sim/state", body: ["state": "ready", "context": 4096])
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
        ring.tap()
        XCTAssertTrue(row("tools").waitForExistence(timeout: 5))
        let tools = Int((row("tools").value as? String)?.components(separatedBy: ",").first ?? "") ?? 0
        XCTAssertGreaterThan(tools, 20, "the definition of the files tool is sent")
        XCTAssertGreaterThan(requestsCounted, 0)
    }
    private var requestsCounted: Int { log.filter { $0["event"] as? String == "count" }.count }

    /// A reply that was stopped goes on with what it thought: those thoughts are sent, so they are counted, as a row of their own.
    func testThoughtsThatAreSentAgainAreCounted() throws {
        let folder = try chatsFolder()
        let reply: [String: Any] = ["id": UUID().uuidString, "role": "assistant", "content": "Partly.", "reasoning": String(repeating: "Think hard. ", count: 100),
                                    "toolEvents": [], "tokenCount": 10, "createdAt": 2, "cutOff": true]
        let chat: [String: Any] = ["id": "t", "title": "Thoughts", "updatedAt": 5, "modelId": Self.qwen, "messages": [
            ["id": UUID().uuidString, "role": "user", "content": "Tell me about tea", "reasoning": "", "toolEvents": [], "tokenCount": 0, "createdAt": 1], reply]]
        try JSONSerialization.data(withJSONObject: [chat]).write(to: folder.appendingPathComponent("tsunami_chats.json"))
        open(chats: nil, more: ["TSUNAMI_CHATS_FOLDER": folder.path])
        _ = call("sim/state", body: ["state": "ready", "context": 4096])
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
        ring.tap()
        XCTAssertTrue(row("reasoning").waitForExistence(timeout: 5), "the thoughts that are sent again have no row")
        XCTAssertEqual(row("reasoning").value as? String, "\(ContextUsage.tokens(300)), \(ContextUsage.percent(300.0 / 4096))", "1,200 characters")
    }

    /// While a reply is written the count follows it: its tokens grow, and after a tool its result is counted among the files.
    func testTheCountFollowsAReplyAndCountsAToolsResult() throws {
        open(chats: nil, speed: 40)
        _ = call("sim/state", body: ["state": "ready", "context": 65536])
        send("Compute at length")
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 30))
        app.buttons["Allow once"].tap()
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
        ring.tap()
        func tokens(_ part: String) -> Int { Int((row(part).value as? String)?.components(separatedBy: ",").first ?? "") ?? -1 }
        eventually("the tool's result is among the files", timeout: 40) { tokens("files") > 0 }
        let before = tokens("messages")
        sleep(3)
        XCTAssertGreaterThan(tokens("messages"), before, "the reply being written is not counted as it grows")
        // At the end the reply is a message, the tool turn is not sent again, and the count is of what the next message would carry.
        eventually("the reply ends", timeout: 90) { !app.buttons["Stop"].exists }
        eventually("the finished reply is counted as a message", timeout: 10) { tokens("files") == 0 }
        XCTAssertGreaterThan(tokens("messages"), before)
    }

    func testTheRingIsNotThereWhileNoModelIsLoaded() {
        openWithChat(window: 4096)
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
        // The engine loses its model, and takes its time to load it again.
        _ = call("sim/state", body: ["state": "idle", "load_seconds": 12])
        eventually("the ring goes", timeout: 15) { !ring.exists }
        // Back with it.
        eventually("the ring comes back", timeout: 60) { ring.exists }
    }

    func testTheRingIsNotThereBeforeAModelIsLoaded() {
        open(chats: [], load: 8)
        XCTAssertTrue(app.buttons["Chats"].waitForExistence(timeout: 10))
        XCTAssertFalse(ring.exists, "a ring while the model loads")
        eventually("the ring is there once it is loaded", timeout: 40) { ring.exists }
    }

    func testAnAttachedFileIsCountedAsFiles() throws {
        let folder = try chatsFolder()
        let text = String(repeating: "Tea is picked and dried. ", count: 32) // 800 characters
        let user: [String: Any] = ["id": UUID().uuidString, "role": "user", "content": "Tell me about tea", "reasoning": "", "toolEvents": [], "tokenCount": 0, "createdAt": 1,
                                   "attachments": [["id": UUID().uuidString, "name": "notes.md", "text": text]]]
        let reply: [String: Any] = ["id": UUID().uuidString, "role": "assistant", "content": "It is tea.", "reasoning": "", "toolEvents": [], "tokenCount": 4, "createdAt": 2]
        let chat: [String: Any] = ["id": "a", "title": "Attached", "updatedAt": 5, "modelId": Self.qwen, "messages": [user, reply]]
        try JSONSerialization.data(withJSONObject: [chat]).write(to: folder.appendingPathComponent("tsunami_chats.json"))
        open(chats: nil, more: ["TSUNAMI_CHATS_FOLDER": folder.path])
        _ = call("sim/state", body: ["state": "ready", "context": 4096])
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
        ring.tap()
        XCTAssertTrue(row("files").waitForExistence(timeout: 5))
        let files = Int((row("files").value as? String)?.components(separatedBy: ",").first ?? "") ?? 0
        // "[File notes.md]\n" + the text + a blank line: about 205 tokens.
        XCTAssertTrue((203...207).contains(files), "the attached text counted as \(files)")
    }

    /// The pictures for the design check: set TSUNAMI_SHOTS to a folder (the runner's TEST_RUNNER_TSUNAMI_SHOTS).
    func testPicturesOfTheRingAndTheSheet() throws {
        guard let folder = ProcessInfo.processInfo.environment["TSUNAMI_SHOTS"] else { throw XCTSkip("TSUNAMI_SHOTS names no folder") }
        func shot(_ name: String) {
            sleep(1)
            try? XCUIScreen.main.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: folder).appendingPathComponent(name + ".png"))
        }
        // The chat as the sketch has it: the long parts are early (the chat opens at its end), a notes file is attached to the first message.
        func openChat(filler: Int) throws -> Int {
            let dir = try chatsFolder()
            let notes = String(String(repeating: "Terrain from noise, steer by touch, distance is the score. ", count: 400).prefix(12_000))
            // Pairs of medium length, early: a few very long messages would be one tall block, and the chat would not open at its end.
            let pairs = 8
            let part = String(String(repeating: "Here is the plan for the game, step by step. ", count: 400).prefix(filler / pairs))
            var said: [[String]] = [["user", "Make me a three.js hang gliding game in one HTML file, as in the notes."], ["assistant", part]]
            for _ in 1..<pairs { said += [["user", "Keep going."], ["assistant", part]] }
            said += [
                ["user", "Good. Write it."], ["assistant", "Wrote hangglide.html: terrain from noise, touch to steer, distance as the score."],
                ["user", "Now add thermals and a mountain to land on, and save it to the file."],
                ["assistant", "Edited hangglide.html: thermals lift you over warm ground, and a mountain waits at the end."],
                ["user", "Make the thermals easier to see in the file."], ["assistant", "Done: the thermals now show as pale columns of light above warm ground."],
            ]
            let messages = said.enumerated().map { index, pair -> [String: Any] in
                var m: [String: Any] = ["id": UUID().uuidString, "role": pair[0], "content": pair[1], "reasoning": "", "toolEvents": [], "tokenCount": 20, "createdAt": index]
                if index == 0 { m["attachments"] = [["id": UUID().uuidString, "name": "notes.md", "text": notes]] }
                return m
            }
            let chat: [String: Any] = ["id": "g", "title": "Hang gliding", "updatedAt": 5, "modelId": Self.qwen, "messages": messages]
            try JSONSerialization.data(withJSONObject: [chat]).write(to: dir.appendingPathComponent("tsunami_chats.json"))
            open(chats: nil, more: ["TSUNAMI_CHATS_FOLDER": dir.path])
            _ = call("sim/state", body: ["state": "ready", "context": 32768])
            XCTAssertTrue(ring.waitForExistence(timeout: 20))
            // Until the counting is over: the requests stop coming.
            var seen = -1, quiet = 0
            for _ in 0..<30 where quiet < 3 {
                sleep(1)
                let now = log.filter { $0["event"] as? String == "count" }.count
                quiet = now == seen ? quiet + 1 : 0
                seen = now
            }
            return log.filter { $0["event"] as? String == "count" }.compactMap { $0["tokens"] as? Int }.max() ?? 0
        }
        // One pass to see what the chat costs, and a second with the long reply cut to make it 41% of 32K.
        let first = try openChat(filler: 20_000)
        let wanted = Int(0.41 * 32768)
        let filler = max(20_000 + (wanted - first) * 4, 200)
        app.terminate()
        let used = try openChat(filler: filler)
        print("SHOTS: \(first) tokens, then \(used) of \(wanted) wanted")
        shot("ring-blue-41")
        ring.tap()
        XCTAssertTrue(app.staticTexts["Context window"].waitForExistence(timeout: 5))
        shot("sheet-41")
        app.buttons["Close"].tap()
        eventually("the sheet is closed") { !app.staticTexts["Context window"].exists }
        _ = call("sim/state", body: ["state": "ready", "context": Int(Double(used) / 0.88)])
        XCTAssertTrue(app.buttons["context-ring-orange"].waitForExistence(timeout: 10))
        shot("ring-orange-88")
        _ = call("sim/state", body: ["state": "ready", "context": Int(Double(used) / 0.97)])
        XCTAssertTrue(app.buttons["context-ring-red"].waitForExistence(timeout: 10))
        shot("ring-red-97")
    }
}

/// "New chat with this file", under the sheet's card from 85%.
extension ChatModelTests {
    private var offer: XCUIElement { app.buttons["context-new-chat"] }
    private static let teaWords = String(repeating: "Tea is picked and dried. ", count: 64)

    private func fileCall(_ action: String, _ name: String) -> [String: Any] {
        let arguments = try! JSONSerialization.data(withJSONObject: ["action": action, "name": name, "text": "<html></html>"])
        return ["id": UUID().uuidString, "name": "files", "arguments": String(data: arguments, encoding: .utf8)!, "output": "Saved.", "isRunning": false]
    }

    /// A chat that wrote or edited the named files, in that order, and said what it did.
    private func openChatWith(files: [(String, String)], window: Int) throws {
        let folder = try chatsFolder()
        func message(_ role: String, _ text: String, _ events: [[String: Any]] = []) -> [String: Any] {
            ["id": UUID().uuidString, "role": role, "content": text, "reasoning": "", "toolEvents": events, "tokenCount": 20, "createdAt": 1]
        }
        var messages = [message("user", Self.teaWords), message("assistant", Self.teaWords)]
        for (action, name) in files {
            messages += [message("user", "Please \(action) \(name)"), message("assistant", "Done.", [fileCall(action, name)])]
        }
        let chat: [String: Any] = ["id": "f", "title": "Files", "updatedAt": 5, "modelId": Self.qwen, "messages": messages]
        try JSONSerialization.data(withJSONObject: [chat]).write(to: folder.appendingPathComponent("tsunami_chats.json"))
        open(chats: nil, more: ["TSUNAMI_CHATS_FOLDER": folder.path])
        _ = call("sim/state", body: ["state": "ready", "context": window])
        XCTAssertTrue(ring.waitForExistence(timeout: 20))
    }

    /// The tokens the sheet says are used, summed from its rows (small enough to be exact).
    private func usedTokens() -> Int {
        ["messages", "files", "tools", "system", "reasoning"].reduce(0) { sum, part in
            sum + (row(part).exists ? Int((row(part).value as? String)?.components(separatedBy: ",").first ?? "") ?? 0 : 0)
        }
    }

    func testNoNewChatButtonWhileTheRingIsBlue() {
        open(chats: [["title": "Tea", "model": Self.qwen, "messages": [["user", Self.teaWords], ["assistant", Self.teaWords]]]])
        _ = call("sim/state", body: ["state": "ready", "context": 1751])
        XCTAssertTrue(app.buttons["context-ring-blue"].waitForExistence(timeout: 20))
        ring.tap()
        XCTAssertTrue(app.staticTexts["Context window"].waitForExistence(timeout: 5))
        XCTAssertFalse(offer.exists, "a button at 41%")
        XCTAssertFalse(app.buttons["New chat"].exists)
    }

    func testNoNewChatButtonWithAFileEitherWhileTheRingIsBlue() throws {
        try openChatWith(files: [("write", "hangglide.html")], window: 100_000)
        XCTAssertTrue(app.buttons["context-ring-blue"].exists)
        ring.tap()
        XCTAssertTrue(app.staticTexts["Context window"].waitForExistence(timeout: 5))
        XCTAssertFalse(offer.exists)
    }

    func testNewChatWithoutAFileIsJustNewChatAndPrefillsNothing() {
        open(chats: [["title": "Tea", "model": Self.qwen, "messages": [["user", Self.teaWords], ["assistant", Self.teaWords]]]])
        _ = call("sim/state", body: ["state": "ready", "context": 904])
        XCTAssertTrue(app.buttons["context-ring-orange"].waitForExistence(timeout: 20))
        ring.tap()
        let before = requests.count
        XCTAssertTrue(offer.waitForExistence(timeout: 5), "no button at 88%")
        XCTAssertEqual(offer.label, "New chat")
        offer.tap()
        eventually("the sheet is closed") { !app.staticTexts["Context window"].exists }
        eventually("a new chat is open") { !self.app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Tea is picked'")).firstMatch.exists }
        XCTAssertTrue(((input.value as? String) ?? "").isEmpty || input.value as? String == "Chat with Tsunami", "the composer has text: \(String(describing: input.value))")
        XCTAssertEqual(requests.count, before, "something was sent")
    }

    func testNewChatWithThisFileOpensANewChatWithTheLatestFileInTheComposerAndSendsNothing() throws {
        // The file that was edited last, not the first that was written.
        try openChatWith(files: [("write", "notes.html"), ("write", "hangglide.html"), ("edit", "hangglide.html")], window: 4096)
        ring.tap()
        XCTAssertTrue(row("messages").waitForExistence(timeout: 5))
        let used = usedTokens()
        XCTAssertGreaterThan(used, 500)
        app.buttons["Close"].tap()
        eventually("the sheet is closed") { !app.staticTexts["Context window"].exists }
        // About 90%: orange.
        _ = call("sim/state", body: ["state": "ready", "context": Int(Double(used) / 0.9)])
        XCTAssertTrue(app.buttons["context-ring-orange"].waitForExistence(timeout: 10))
        ring.tap()
        XCTAssertTrue(offer.waitForExistence(timeout: 5), "no button at 90%")
        XCTAssertEqual(offer.label, "New chat with this file")
        let before = requests.count
        offer.tap()
        eventually("the sheet is closed") { !app.staticTexts["Context window"].exists }
        eventually("the composer has the reference") { (self.input.value as? String) == "Continue with hangglide.html" }
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Tea is picked'")).firstMatch.exists, "the old chat is still open")
        sleep(2)
        XCTAssertEqual(requests.count, before, "the new chat sent something by itself")
        XCTAssertTrue(app.buttons["Send"].exists, "a reference that can be sent as it is, or edited first")
        XCTAssertFalse(app.buttons["Stop"].exists)
        // The reference is only a start: it can be edited.
        input.tap()
        input.typeText(" and add clouds")
        // (The cursor starts at the front of the text; what matters is that both the reference and the typing are there.)
        let edited = (input.value as? String) ?? ""
        XCTAssertTrue(edited.contains("Continue with hangglide.html") && edited.contains("and add clouds"), "edited: \(edited)")
    }

    /// The pictures for the check: TSUNAMI_SHOTS names a folder.
    func testPictureOfTheSheetWithTheNewChatButton() throws {
        guard let folder = ProcessInfo.processInfo.environment["TSUNAMI_SHOTS"] else { throw XCTSkip("TSUNAMI_SHOTS names no folder") }
        try openChatWith(files: [("write", "hangglide.html")], window: 4096)
        ring.tap()
        XCTAssertTrue(row("messages").waitForExistence(timeout: 5))
        let used = usedTokens()
        app.buttons["Close"].tap()
        eventually("the sheet is closed") { !app.staticTexts["Context window"].exists }
        _ = call("sim/state", body: ["state": "ready", "context": Int(Double(used) / 0.9)])
        XCTAssertTrue(app.buttons["context-ring-orange"].waitForExistence(timeout: 10))
        ring.tap()
        XCTAssertTrue(offer.waitForExistence(timeout: 5))
        sleep(2)
        try XCUIScreen.main.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: folder).appendingPathComponent("context-sheet-90-new-chat.png"))
    }
}
