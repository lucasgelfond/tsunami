import XCTest

/// A reply that is stopped, lost or left stays: on the screen, on disk, and in what the model is
/// given next. Against dev/sim/engine.py, whose log shows each request's history.
extension ChatModelTests {
    /// The streaming requests, with the history each carried: [role, content start, reasoning start].
    var histories: [[[String]]] {
        asked.compactMap { ($0["history"] as? [[String]]) }
    }

    private func startAndWaitForThoughts(_ text: String = "Please ponder this") {
        send(text)
        XCTAssertTrue(app.staticTexts["Reasoning"].waitForExistence(timeout: 15))
        sleep(2)
    }

    func testStopDuringTheThoughtsKeepsThemAndTheNextMessageSeesThem() {
        open(chats: [])
        startAndWaitForThoughts()
        app.buttons["Stop"].tap()
        XCTAssertTrue(app.buttons["Send"].waitForExistence(timeout: 5))
        // What was thought stays on the screen.
        XCTAssertTrue(app.buttons["Reasoning"].waitForExistence(timeout: 5))
        send("Go on then")
        eventually("the second request", timeout: 40) { asked.count >= 2 }
        let history = histories.last ?? []
        // user, then the stopped reply with its thoughts so far, then the new message.
        XCTAssertEqual(history.map { $0[0] }, ["system", "user", "assistant", "user"], "\(history)")
        XCTAssertTrue(history.dropFirst(2).first?[2].hasPrefix("Let me think") == true, "the model must see what it had thought: \(history)")
        XCTAssertEqual(asked.last?["kwargs"] as? [String: Bool], ["preserve_thinking": true])
        assertNothingWentWrong()
    }

    func testStopMidReplyKeepsTheTextAndTheHistoryIsReadyAfterwards() {
        open(chats: [])
        send("A long reply")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch.waitForExistence(timeout: 20))
        sleep(1)
        app.buttons["Stop"].tap()
        XCTAssertTrue(app.buttons["Send"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch.exists)
        // The history is made ready after a stop too: a request that is not a reply, with the partial one in it.
        eventually("the history made ready", timeout: 15) {
            log.contains { $0["event"] as? String == "chat" && $0["stream"] as? Bool == false && (($0["history"] as? [[String]])?.contains { $0[0] == "assistant" } == true) }
        }
        send("Next")
        eventually("the next reply", timeout: 40) { asked.count >= 2 }
        let history = histories.last ?? []
        XCTAssertEqual(history.map { $0[0] }, ["system", "user", "assistant", "user"], "\(history)")
        XCTAssertTrue(history[2][1].contains("A line of a long reply"), "\(history)")
        assertNothingWentWrong()
    }

    func testStopThenKillingTheAppKeepsWhatWasWritten() {
        open(chats: nil, more: ["TSUNAMI_FRESH_CHATS": "1"])
        send("A long reply")
        let written = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch
        XCTAssertTrue(written.waitForExistence(timeout: 20))
        sleep(1)
        app.buttons["Stop"].tap()
        app.terminate()
        app.launchEnvironment["TSUNAMI_FRESH_CHATS"] = nil
        app.launchOnPort()
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch.waitForExistence(timeout: 15),
                      "the reply written before the stop is gone")
    }

    func testAReplyThatIsOnlyThoughtsSurvivesTheModelBeingLost() {
        open(chats: [])
        send("Please vanish")
        // Three tries, then the banner.
        XCTAssertTrue(app.staticTexts["The model stopped before it finished."].waitForExistence(timeout: 60))
        XCTAssertTrue(app.buttons["Reasoning"].exists, "the thoughts were thrown away with the reply")
    }
}

// MARK: a long reply in a long chat

extension ChatModelTests {
    /// 200 messages of a few lines each.
    static var longChat: [String: Any] {
        let filler = "The kettle was on and the light came in low across the table, which is how most of these mornings began, with nothing much to decide. "
        let messages: [[String]] = (1...100).flatMap { i in
            [["user", "Question \(i): " + String(repeating: filler, count: 1)],
             ["assistant", "Answer \(i): " + String(repeating: filler, count: 2) + "\n\n- first point of \(i)\n- second point of \(i)"]]
        }
        return ["title": "A long chat", "model": qwen, "messages": messages]
    }

    /// Streams a huge reply into the long chat for a while at `speed` tokens (pieces) a second, then stops it.
    /// The app's log (Documents/tsunami-stderr.log) holds what the views cost: lines "stats:".
    private func streamHugeReply(speed: Double, seconds: UInt32 = 15) {
        open(chats: [Self.longChat], speed: speed)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        send("A huge reply")
        let line = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a huge reply'")).firstMatch
        XCTAssertTrue(line.waitForExistence(timeout: 30))
        sleep(seconds)
        app.buttons["Stop"].tap()
    }

    func testStreamingCostAtFiveTokensASecond() { streamHugeReply(speed: 5) }
    func testStreamingCostAtFortyFiveTokensASecond() { streamHugeReply(speed: 45) }
    /// Fast, so that the reply gets long (hundreds of lines) within the time.
    func testStreamingCostOfAVeryLongReply() { streamHugeReply(speed: 700, seconds: 12) }
}

// MARK: only the reply being written redraws

extension ChatModelTests {
    func testWhileAReplyStreamsOnlyItsRowRedraws() {
        open(chats: [Self.longChat], speed: 45, more: ["TSUNAMI_STATS": "1"])
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        send("A huge reply")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a huge reply'")).firstMatch.waitForExistence(timeout: 30))
        sleep(8)
        app.buttons["Stop"].tap()
        // The seconds in which tokens came: at 45 a second, that is some 35 updates in each.
        let seconds = log.filter { $0["event"] as? String == "stats" && ($0["updates"] as? Int ?? 0) >= 20 }
        XCTAssertGreaterThanOrEqual(seconds.count, 4, "no stats: \(log.suffix(5))")
        for second in seconds {
            let bodies = second["bodies"] as? [String: Int] ?? [:]
            // Not one body of the chat or of the screen around it for each token; the row, at most 20 times a second.
            XCTAssertLessThanOrEqual(bodies["content"] ?? 0, 4, "\(second)")
            XCTAssertLessThanOrEqual(bodies["chat"] ?? 0, 4, "\(second)")
            XCTAssertLessThanOrEqual(bodies["row"] ?? 0, 24, "\(second)")
        }
    }
}

extension ChatModelTests {
    /// Once the person scrolls up, the text that arrives does not move what they are looking at.
    func testScrollingUpWhileTextArrivesStaysWhereTheFingerLeftIt() {
        open(chats: [Self.longChat], speed: 25)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        send("A huge reply")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a huge reply'")).firstMatch.waitForExistence(timeout: 30))
        sleep(2)
        for _ in 0..<3 { app.swipeDown(velocity: .fast) }
        sleep(1)
        let answers = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Answer '"))
        XCTAssertGreaterThan(answers.count, 0)
        let named = String(answers.firstMatch.label.prefix { $0 != ":" }) + ":"
        let probe = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", named)).firstMatch
        let before = probe.frame.minY
        sleep(5)
        // Text went on arriving all that time, and the view stayed.
        XCTAssertTrue(app.buttons["Stop"].exists)
        XCTAssertEqual(probe.frame.minY, before, accuracy: 2)
        app.buttons["Stop"].tap()
    }
}

extension ChatModelTests {
    /// Scrolled up and back to the end, the reply is followed again.
    func testFollowingTheTextResumesWhenTheEndIsReachedAgain() {
        open(chats: [Self.chats[0]], speed: 45)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        send("A huge reply")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a huge reply'")).firstMatch.waitForExistence(timeout: 30))
        sleep(6)
        app.swipeDown(velocity: .fast)
        sleep(1)
        for _ in 0..<10 { app.swipeUp(velocity: .fast) }
        // The numbers in front of the lines show how far down the screen is.
        func lastNumber() -> Int {
            app.staticTexts.matching(NSPredicate(format: "label MATCHES '^[0-9]+\\\\.$'")).allElementsBoundByIndex.compactMap { Int($0.label.dropLast()) }.max() ?? 0
        }
        let first = lastNumber()
        XCTAssertGreaterThan(first, 0)
        sleep(4)
        XCTAssertGreaterThan(lastNumber(), first, "the text is not followed again at the end")
        app.buttons["Stop"].tap()
    }
}

// MARK: the chats of the uncensored Qwen move to the original, in the personal build, when it is whole

extension ChatModelTests {
    static let originalParts = "unsloth--Qwen4-35B-A3B-GGUF--UD-IQ2_XS--Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf:12954108000,"
        + "unsloth--Qwen4-35B-A3B-GGUF--UD-IQ2_XS--Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf:11520258240"
    /// The names of those files, to take them off the phone again.
    static let originalFiles = originalParts.split(separator: ",").map { String($0.split(separator: ":")[0]) }.joined(separator: ",")
    static let uncensoredFile = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
    static let inklingFile = "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"

    func testTheChatsMoveWhenTheOriginalIsWholeAndTheUncensoredOneIsGone() {
        open(chats: [Self.chats[0], Self.chats[1]],
             more: ["TSUNAMI_ADD_FILES": Self.originalParts + "," + Self.inklingFile, "TSUNAMI_REMOVE_FILES": Self.uncensoredFile + "," + Self.missingFile])
        eventually("a model loaded for the Qwen chat") { !memory.isEmpty }
        XCTAssertTrue(memory.first?.contains("unsloth") == true, "the chat did not move to the original: \(memory)")
        XCTAssertTrue(pill("Qwen 4 35B A3B").waitForExistence(timeout: 10))
        XCTAssertFalse(app.staticTexts["Qwen 4 35B A3B isn’t on this iPhone"].exists)
    }

    func testTheChatsStayWhileTheUncensoredFileIsStillThereAndMoveAtTheNextStartWithoutIt() {
        open(chats: [Self.chats[0], Self.chats[1]],
             more: ["TSUNAMI_ADD_FILES": Self.originalParts + "," + Self.uncensoredFile + "," + Self.inklingFile, "TSUNAMI_REMOVE_FILES": Self.missingFile])
        eventually("a model loaded for the Qwen chat") { !memory.isEmpty }
        XCTAssertEqual(memory.first, "load \(Self.qwen)", "the chats moved while the uncensored file was there")
        app.terminate()
        // The uncensored file goes: the condition is met at the next start, and the move happens then.
        open(chats: [Self.chats[0], Self.chats[1]],
             more: ["TSUNAMI_ADD_FILES": Self.originalParts + "," + Self.inklingFile, "TSUNAMI_REMOVE_FILES": Self.uncensoredFile + "," + Self.missingFile])
        eventually("a model loaded for the Qwen chat") { !memory.isEmpty }
        XCTAssertTrue(memory.first?.contains("unsloth") == true, "the chat did not move at the later start: \(memory)")
    }
}

// MARK: a reply's task that ends late

extension ChatModelTests {
    /// Stop while the first reply waits for the old model to be let go (12 s), then send at once: the second
    /// reply must show Stop until its end, whatever the first reply's task does when it finally ends.
    func testAStoppedReplyThatEndsLateDoesNotEndTheNextOne() {
        open(chats: [], unload: 12)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        pick("Inkling 2 Mini")
        send("First question")
        XCTAssertTrue(app.buttons["Stop"].waitForExistence(timeout: 5))
        app.buttons["Stop"].tap()
        send("A long reply")
        // The first task ends when the unload does; the second reply streams after that, for a good while.
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch.waitForExistence(timeout: 60))
        sleep(2)
        XCTAssertTrue(app.buttons["Stop"].exists, "the second reply looks finished")
        XCTAssertFalse(app.buttons["Send"].exists)
        app.buttons["Stop"].tap()
    }
}

extension ChatModelTests {
    /// A start that saves no chats (TSUNAMI_PRIVATE) must not use up the one-time move.
    func testAStartThatSavesNothingDoesNotUseUpTheMove() {
        // 1. A chat with the uncensored Qwen, saved to disk.
        open(chats: nil, maskMove: false, more: ["TSUNAMI_FRESH_CHATS": "1"])
        send("Hello there")
        eventually("the reply") { !asked.isEmpty }
        XCTAssertEqual(asked.last?["model"] as? String, Self.qwen)
        sleep(1)
        app.terminate()
        // 2. The original is whole and the uncensored file gone: a private start moves the chat in memory only.
        let moved = ["TSUNAMI_ADD_FILES": Self.originalParts + "," + Self.inklingFile, "TSUNAMI_REMOVE_FILES": Self.uncensoredFile + "," + Self.missingFile]
        open(chats: nil, maskMove: false, more: moved.merging(["TSUNAMI_PRIVATE": "1"]) { $1 })
        eventually("a model loaded") { !memory.isEmpty }
        app.terminate()
        // 3. The next, normal start still moves it, and saves it.
        open(chats: nil, maskMove: false, more: moved)
        eventually("a model loaded") { !memory.isEmpty }
        XCTAssertTrue(memory.first?.contains("unsloth") == true, "the private start used the move up: \(memory)")
        // The chat belongs to the original from now on: it opens on it at the start after that, too.
        app.terminate()
        open(chats: nil, maskMove: false, more: moved)
        eventually("a model loaded") { !memory.isEmpty }
        XCTAssertTrue(memory.first?.contains("unsloth") == true, "\(memory)")
    }
}
