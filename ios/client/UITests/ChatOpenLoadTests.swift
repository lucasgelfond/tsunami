import XCTest

/// The model loads when its chat is on screen, not when the first message is sent, and the chat says how the load goes
/// (the line a waiting message shows) above the message box until the model is ready.
extension ChatModelTests {
    private var openStage: XCUIElement { app.staticTexts["load-wait-stage"] }
    private var loads: Int { memory.filter { $0.hasPrefix("load ") }.count }

    func testTheChatSaysWhatTheLoadIsDoingBeforeAnyMessageIsSent() throws {
        open(chats: [Self.chats[0]], load: 24, speed: 60, firstLoad: true)
        XCTAssertTrue(openStage.waitForExistence(timeout: 15), "the model loads and the chat says nothing")
        XCTAssertTrue(app.staticTexts["Loading. The first time takes a few minutes."].waitForExistence(timeout: 20))
        XCTAssertTrue(input.exists)
        eventually("the line goes when the model is ready", timeout: 60) { !self.openStage.exists }
        XCTAssertEqual(memory, ["load \(Self.qwen)"])
    }

    func testAMessageSentWhileTheOpenChatLoadsWaitsForThatLoad() throws {
        open(chats: [Self.chats[0]], load: 20, speed: 60, firstLoad: true)
        XCTAssertTrue(openStage.waitForExistence(timeout: 15))
        send("And coffee?")
        eventually("the reply", timeout: 60) { !self.requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(loads, 1, "a second load: \(memory)")
        assertNothingWentWrong()
    }

    /// The engine lost the model more often than the app brings it back by itself (three times in five minutes): the open
    /// chat has its model on the phone and none in memory, and asks for it.
    func testAnOpenChatWithNothingInMemoryLoadsItsModel() throws {
        open(chats: [Self.chats[0]])
        for round in 1...4 {
            eventually("load \(round)", timeout: 30) { self.loads == round }
            Thread.sleep(forTimeInterval: 2.5)  // the app has seen it ready
            _ = call("sim/state", body: ["state": "idle"])  // as if the engine had lost the model
            if round < 4 { eventually("the recovery's load \(round + 1)", timeout: 30) { self.loads == round + 1 } }
        }
        // The app's own recovery gives up at the fourth loss: the fifth load is the open chat's.
        eventually("the open chat loads its model", timeout: 30) { self.loads == 5 }
        Thread.sleep(forTimeInterval: 3)
        XCTAssertEqual(loads, 5, "more than one load: \(memory)")
    }

    /// The thin bar under the load line: there while the model loads, its value rises (the engine's measuring phase sends no
    /// fraction, so it creeps; then the kernel count, then the weights), and it goes with the line when the model is ready.
    func testTheLoadHasABarThatRisesAndGoesWhenTheModelIsReady() throws {
        open(chats: [Self.chats[0]], load: 30, speed: 60, firstLoad: true, phases: true)
        let bar = app.descendants(matching: .any)["load-progress"]
        XCTAssertTrue(bar.waitForExistence(timeout: 15), "no bar during the load")
        func percent() -> Int? {
            guard let value = bar.value as? String, let m = value.range(of: #"\d+(?= percent)"#, options: .regularExpression) else { return nil }
            return Int(value[m])
        }
        var seen: [Int] = []
        let end = Date().addingTimeInterval(40)
        while bar.exists, Date() < end {
            if let p = percent() { seen.append(p) }
            Thread.sleep(forTimeInterval: 1)
        }
        XCTAssertGreaterThanOrEqual(seen.count, 8, "the bar was there for \(seen.count) s only")
        XCTAssertEqual(seen, seen.sorted(), "the bar went back: \(seen)")
        XCTAssertGreaterThan(seen.last ?? 0, (seen.first ?? 0) + 30, "the bar hardly moved: \(seen)")
        XCTAssertLessThan(seen.max() ?? 100, 100, "full before ready: \(seen)")
        eventually("the bar goes when the model is ready", timeout: 30) { !bar.exists }
        XCTAssertFalse(openStage.exists)
        assertNothingWentWrong()
    }
}
