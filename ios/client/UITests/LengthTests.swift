import XCTest

/// A reply may use what is left of the context; one cut by the length limit goes on; a call that was cut is never sent back as it
/// was; and a stopped or failed reply shows what was measured of it. Against dev/sim/engine.py, which refuses (400) a history with
/// a tool call whose arguments are not a JSON object, as the real engine does.
extension ChatModelTests {
    private var rejected: [[String: Any]] { log.filter { $0["event"] as? String == "rejected" } }
    private func tapAllowIfAsked() {
        if app.buttons["Allow once"].waitForExistence(timeout: 30) { app.buttons["Allow once"].tap() }
    }
    private var failedMessage: String { "The model stopped before it finished." }

    /// The engine's own limit ends the reply in the middle of a files write: it goes on from there, the file is saved whole, and
    /// the request is not capped at a number of tokens of the app's.
    func testAReplyCutByTheLengthLimitInsideAFilesWriteGoesOn() {
        open(chats: [])
        send("Write limit.md at the cap")
        tapAllowIfAsked()
        XCTAssertTrue(app.buttons["Wrote limit.md"].waitForExistence(timeout: 90), "the call was not completed by going on")
        XCTAssertFalse(app.staticTexts["Not saved"].exists)
        XCTAssertFalse(app.staticTexts[failedMessage].exists)
        XCTAssertTrue(log.contains { $0["event"] as? String == "chat" && ($0["continued"] as? Int ?? 0) > 0 }, "it did not go on after the cut")
        XCTAssertTrue(rejected.isEmpty, "a broken call was sent back: \(rejected)")
        for request in asked { XCTAssertGreaterThan(request["max_tokens"] as? Int ?? 0, 4096, "a cap of the app's: \(request["max_tokens"] ?? "none")") }
    }

    /// The same with no call in the reply: the cut ends in the middle of the text, which has to go on to its end.
    func testAPlainReplyCutByTheLengthLimitGoesOnToItsEnd() {
        open(chats: [])
        send("plaincap, answer at the cap")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'Sentence 59 of a long answer.'")).firstMatch.waitForExistence(timeout: 90), "the text stopped at the cut")
        XCTAssertTrue(log.contains { $0["event"] as? String == "chat" && ($0["continued"] as? Int ?? 0) > 0 }, "it did not go on after the cut")
        XCTAssertFalse(app.staticTexts[failedMessage].exists)
    }

    /// With the context really full, it stops, with a short message that is not "try again", and the call is not saved.
    func testAReplyThatFillsTheContextStopsWithAClearMessage() {
        open(chats: [])
        // 1,164 tokens of context, 1,000 of them the prompt (the stand-in counts what the question says), 64 kept free: 100 for the reply.
        _ = call("sim/state", body: ["state": "idle", "context": 1164])
        send("Write limit.md at the limit [prompt=1000]")
        tapAllowIfAsked()
        XCTAssertTrue(app.staticTexts["The context is full, so the reply stops here. Start a new chat to go on."].waitForExistence(timeout: 60))
        XCTAssertTrue(app.staticTexts["Not saved"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts[failedMessage].exists)
        XCTAssertFalse(app.buttons["Try again"].exists)
        XCTAssertEqual(asked.compactMap { $0["max_tokens"] as? Int }.first, 100, "max_tokens is what is left of the context")
        XCTAssertTrue(rejected.isEmpty, "a broken call was sent back: \(rejected)")
        XCTAssertFalse(app.buttons["Wrote limit.md"].exists)
    }

    /// A call that ended cut off (as `halfcall` does) is not run, stays on the screen as not saved, and is not sent back as half a
    /// JSON object, which the engine refuses with a 400.
    func testACutCallIsNotSentBackBroken() {
        open(chats: [])
        send("halfcall")
        tapAllowIfAsked()
        XCTAssertTrue(app.staticTexts["Not saved"].waitForExistence(timeout: 40))
        eventually("the request after the call", timeout: 40) { asked.count >= 2 }
        XCTAssertTrue(rejected.isEmpty, "a broken call was sent back: \(rejected)")
        XCTAssertFalse(app.staticTexts[failedMessage].exists)
        XCTAssertTrue(app.staticTexts["Not saved"].exists, "the row has to stay")
        let calls = asked.last.flatMap { $0["calls"] as? [[String: String]] } ?? []
        XCTAssertFalse(calls.isEmpty, "the stand-in did not log the calls")
        for call in calls {
            let object = (try? JSONSerialization.jsonObject(with: Data((call["arguments"] ?? "").utf8))) as? [String: Any]
            XCTAssertNotNil(object, "arguments sent: \(call["arguments"] ?? "")")
        }
    }

    /// A stopped reply has its figures, in the line of a finished one.
    func testAStoppedReplyShowsItsTimeToFirstTokenAndSpeed() {
        open(chats: [])
        send("A long reply")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch.waitForExistence(timeout: 20))
        sleep(2)
        app.buttons["Stop"].tap()
        XCTAssertTrue(app.staticTexts["Stopped"].waitForExistence(timeout: 5))
        let figures = app.staticTexts.containing(NSPredicate(format: "label BEGINSWITH ', TTFT ' AND label CONTAINS ' tok/s decode'")).firstMatch
        XCTAssertTrue(figures.waitForExistence(timeout: 5), "no figures next to Stopped")
    }

    /// A reply that failed keeps what was measured of it too.
    func testAFailedReplyShowsItsFigures() {
        open(chats: [])
        send("Please vanish")
        XCTAssertTrue(app.staticTexts[failedMessage].waitForExistence(timeout: 60))
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label BEGINSWITH ', TTFT '")).firstMatch.waitForExistence(timeout: 5), "no TTFT on the failed reply")
    }
}
