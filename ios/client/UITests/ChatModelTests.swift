import XCTest

/// One model per chat, against dev/sim/engine.py with two models on the phone. The stand-in
/// logs every load, unload and chat request with the model named in it (GET /sim/log); the
/// tests read that, so what is asserted is what the engine was told.
final class ChatModelTests: XCTestCase {
    static let qwen = "qwen4-35b-a3b-uncensored-iq2_xs"
    static let inkling = "inkling-2-mini-q2_k_xl"
    static let missing = "inkling-2-mini-iq3_s"
    static let missingFile = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    let engine = URL(string: "http://127.0.0.1:\(Engine.port)")!
    var app: XCUIApplication!

    /// An app left from the test before must not ask the engine for anything in this one.
    override func tearDown() {
        app?.terminate()
        super.tearDown()
    }

    // MARK: the stand-in

    func call(_ path: String, body: [String: Any]? = nil) -> Any? {
        var request = URLRequest(url: engine.appendingPathComponent(path))
        if let body {
            request.httpMethod = "POST"
            request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        var result: Any?
        let done = expectation(description: path)
        URLSession.shared.dataTask(with: request) { data, _, _ in
            result = data.flatMap { try? JSONSerialization.jsonObject(with: $0) }
            done.fulfill()
        }.resume()
        wait(for: [done], timeout: 10)
        return result
    }
    var log: [[String: Any]] { (call("sim/log") as? [[String: Any]]) ?? [] }
    /// The asks that change what is in memory, as "load <id>" and "unload".
    var memory: [String] {
        log.compactMap { item in
            switch item["event"] as? String {
            case "load": return "load \(item["model"] as? String ?? "?")"
            case "unload": return "unload"
            default: return nil
            }
        }
    }
    var requests: [[String: Any]] { log.filter { $0["event"] as? String == "chat" } }

    func eventually(_ what: String, timeout: TimeInterval = 20, file: StaticString = #filePath, line: UInt = #line, _ check: () -> Bool) {
        let end = Date().addingTimeInterval(timeout)
        while !check() {
            if Date() > end { return XCTFail("never: \(what). Memory: \(memory)", file: file, line: line) }
            Thread.sleep(forTimeInterval: 0.2)
        }
    }

    /// No model was loaded over another, and no request named a model other than the loaded one.
    func assertNothingWentWrong(file: StaticString = #filePath, line: UInt = #line) {
        for item in log {
            switch item["event"] as? String {
            case "load": XCTAssertTrue(item["loaded"] is NSNull || item["loaded"] == nil, "loaded over \(item["loaded"] ?? "")", file: file, line: line)
            case "chat": XCTAssertEqual(item["model"] as? String, item["loaded"] as? String, "answered by the wrong model", file: file, line: line)
            default: break
            }
        }
    }

    // MARK: the app

    static func chat(_ title: String, _ model: String, _ about: String) -> [String: Any] {
        ["title": title, "model": model, "messages": [["user", "Tell me about \(about)"], ["assistant", "It is \(about)."]]]
    }
    static let chats: [[String: Any]] = [
        chat("Qwen chat", qwen, "tea"),
        chat("Inkling chat", inkling, "bread"),
        chat("Inkling second", inkling, "salt"),
        chat("Gone chat", missing, "rain"),
    ]

    func open(chats: [[String: Any]]? = ChatModelTests.chats, load: Double = 0.3, unload: Double = 0, settle: Int = 500, speed: Double = 25, firstLoad: Bool = false, phases: Bool = false, maskMove: Bool = true, more: [String: String] = [:]) {
        continueAfterFailure = false
        _ = call("sim/reset", body: ["load_seconds": load, "unload_seconds": unload, "speed": speed, "first_load": firstLoad, "phases": phases])
        app = XCUIApplication()
        // The test before may have ended the app in the middle of a load, which counts as a crash.
        app.launchArguments = ["-tsunami_selected_model", Self.qwen, "-tsunami_load_deaths", "0"]
        // Without this, whether the chats of the uncensored Qwen were moved earlier would decide a test.
        if maskMove { app.launchArguments += ["-tsunami_chats_moved_to_original_qwen", "0"] }
        if let chats { app.launchEnvironment["TSUNAMI_CHATS"] = String(data: try! JSONSerialization.data(withJSONObject: chats), encoding: .utf8) }
        app.launchEnvironment["TSUNAMI_SETTLE_MS"] = String(settle)
        app.launchEnvironment["TSUNAMI_DOWNLOADS"] = engine.appendingPathComponent("models").absoluteString
        app.launchEnvironment["TSUNAMI_ADD_FILES"] = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf,Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
        // A test that downloaded it must not leave it on the phone for the next.
        // (Nor the original Qwen, which the tests of the move put there.)
        app.launchEnvironment["TSUNAMI_REMOVE_FILES"] = Self.missingFile + "," + Self.originalFiles
        for (key, value) in more { app.launchEnvironment[key] = value }
        app.launchOnPort()
    }

    var input: XCUIElement {
        app.textViews.firstMatch.exists ? app.textViews.firstMatch : app.textFields.firstMatch
    }
    func send(_ text: String) {
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        input.tap()
        input.typeText(text)
        app.buttons["Send"].tap()
    }
    func pill(_ name: String) -> XCUIElement { app.descendants(matching: .any)["Model: \(name)"] }
    func openFromSidebar(_ title: String) {
        app.buttons["Chats"].tap()
        let row = app.descendants(matching: .any)[title].firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 5), "no chat “\(title)”")
        row.tap()
    }

    // MARK: tests

    func testPillIsAButtonUntilTheFirstMessage() {
        open(chats: [])
        XCTAssertTrue(app.buttons["Model: Qwen 4 35B A3B"].waitForExistence(timeout: 10))
        send("What is tea?")
        XCTAssertTrue(pill("Qwen 4 35B A3B").waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["Model: Qwen 4 35B A3B"].exists)
        eventually("the request") { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(requests.last?["model"] as? String, Self.qwen)
        assertNothingWentWrong()
    }

    func testNewSessionPicksItsModelAndKeepsIt() {
        open(chats: [])
        app.buttons["Model: Qwen 4 35B A3B"].tap()
        XCTAssertTrue(app.staticTexts["Select model"].waitForExistence(timeout: 5))
        // The sheet's row is the last of the matches: the pill behind it is the first.
        let inkling = app.staticTexts.matching(identifier: "Inkling 2 Mini").allElementsBoundByIndex.last!
        inkling.tap()
        XCTAssertTrue(app.buttons["Model: Inkling 2 Mini"].waitForExistence(timeout: 5))
        eventually("Inkling loaded") { memory.last == "load \(Self.inkling)" }
        send("What is bread?")
        eventually("the request") { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(requests.last?["model"] as? String, Self.inkling)
        XCTAssertTrue(pill("Inkling 2 Mini").waitForExistence(timeout: 5))
        assertNothingWentWrong()
    }

    func testOpeningAChatOfAnotherModelUnloadsThenLoads() {
        open()
        eventually("Qwen loaded for the first chat") { memory == ["load \(Self.qwen)"] }
        openFromSidebar("Inkling chat")
        XCTAssertTrue(pill("Inkling 2 Mini").waitForExistence(timeout: 5))
        eventually("the switch") { memory == ["load \(Self.qwen)", "unload", "load \(Self.inkling)"] }
        // The same model again: nothing reloads.
        openFromSidebar("Inkling second")
        sleep(2)
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload", "load \(Self.inkling)"])
        send("And salt?")
        eventually("the request") { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(requests.last?["model"] as? String, Self.inkling)
        assertNothingWentWrong()
    }

    func testQuickSwitchingOnlyTheLastChatCounts() {
        // A wide window, so that taps can fit in it: Qwen, Inkling, Qwen again, with no load at all.
        open(settle: 5000)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        openFromSidebar("Inkling chat")
        openFromSidebar("Qwen chat")
        sleep(7)
        XCTAssertEqual(memory, ["load \(Self.qwen)"])
        // Through three chats, ending on Inkling: one switch, to it.
        openFromSidebar("Inkling chat")
        openFromSidebar("Qwen chat")
        openFromSidebar("Inkling second")
        eventually("one switch, to Inkling", timeout: 20) { memory == ["load \(Self.qwen)", "unload", "load \(Self.inkling)"] }
        assertNothingWentWrong()
    }

    func testAMessageSentDuringALoadGoesToTheRightModel() {
        open(load: 5)
        // Qwen is loading for the first chat; the second chat's model is Inkling.
        openFromSidebar("Inkling chat")
        send("Quick question")
        eventually("the request", timeout: 40) { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        let asked = requests.filter { $0["stream"] as? Bool == true }
        XCTAssertEqual(asked.count, 1)
        XCTAssertEqual(asked.first?["model"] as? String, Self.inkling)
        XCTAssertEqual(asked.first?["loaded"] as? String, Self.inkling)
        XCTAssertEqual(memory.last, "load \(Self.inkling)")
        assertNothingWentWrong()
    }

    func testSendingWhileTheUnloadIsSlow() {
        open(load: 2, unload: 4)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        openFromSidebar("Inkling chat")
        send("Quick question")
        // The dots stand where the reply will be, while the old model goes and the new one comes.
        let waiting = app.descendants(matching: .any)["Waiting for the reply"]
        XCTAssertTrue(waiting.waitForExistence(timeout: 3))
        eventually("the old model goes") { memory.last == "unload" }
        XCTAssertTrue(waiting.exists, "no dots during the unload")
        eventually("the new one comes") { memory.last == "load \(Self.inkling)" }
        // While the new one loads, the dots give way to the load's own line (LoadWaitLine).
        XCTAssertTrue(waiting.exists || app.staticTexts["load-wait-stage"].exists, "nothing during the load")
        eventually("the request", timeout: 60) { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(requests.last?["model"] as? String, Self.inkling)
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload", "load \(Self.inkling)"])
        assertNothingWentWrong()
    }

    func testSearchOpensTheModelOfTheChat() {
        open()
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        app.buttons["Chats"].tap()
        app.buttons["Search chats"].tap()
        let field = app.textFields.matching(NSPredicate(format: "placeholderValue == 'Search chats'")).firstMatch
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        field.typeText("bread")
        // The row's title, in the page over the sidebar (the sidebar's own row is under it).
        XCTAssertTrue(app.staticTexts["Inkling chat"].firstMatch.waitForExistence(timeout: 5))
        app.staticTexts.matching(identifier: "Inkling chat").allElementsBoundByIndex.last!.tap()
        XCTAssertTrue(pill("Inkling 2 Mini").waitForExistence(timeout: 5))
        eventually("the switch") { memory == ["load \(Self.qwen)", "unload", "load \(Self.inkling)"] }
        assertNothingWentWrong()
    }

    func testAReplyIsStoppedByOpeningAnotherChat() {
        open()
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        send("A long reply")
        eventually("the reply began", timeout: 30) { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        openFromSidebar("Inkling chat")
        eventually("the switch", timeout: 30) { memory == ["load \(Self.qwen)", "unload", "load \(Self.inkling)"] }
        XCTAssertEqual(requests.filter { $0["stream"] as? Bool == true }.count, 1)
        assertNothingWentWrong()
    }

    func testLeavingTheAppDuringAChatSwitch() {
        open(load: 4)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        openFromSidebar("Inkling chat")
        eventually("the unload was asked") { memory.contains("unload") }
        XCUIDevice.shared.press(.home)
        sleep(3)
        app.activate()
        XCTAssertTrue(pill("Inkling 2 Mini").waitForExistence(timeout: 10))
        eventually("Inkling is the model in memory", timeout: 30) { memory.last == "load \(Self.inkling)" }
        send("Still there?")
        eventually("the request", timeout: 40) { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(requests.last?["model"] as? String, Self.inkling)
        // Never two loads of the same model without an unload between them.
        XCTAssertEqual(memory.filter { $0 == "load \(Self.inkling)" }.count, 1, "\(memory)")
        assertNothingWentWrong()
    }

    func testAChatWhoseModelIsGoneCanDownloadItAndGoOn() {
        open(chats: [Self.chats[3], Self.chats[0]], more: ["TSUNAMI_REMOVE_FILES": Self.missingFile])
        XCTAssertTrue(app.staticTexts["Inkling 2 Mini isn’t on this iPhone"].waitForExistence(timeout: 10))
        XCTAssertFalse(input.exists)
        XCTAssertFalse(app.buttons["Send"].exists)
        // The chat is still there to read.
        XCTAssertTrue(app.staticTexts["It is rain."].exists)
        let download = app.buttons.containing(NSPredicate(format: "label BEGINSWITH 'Download '")).firstMatch
        XCTAssertTrue(download.exists)
        download.tap()
        XCTAssertTrue(app.buttons.containing(NSPredicate(format: "label BEGINSWITH 'Downloading'")).firstMatch.waitForExistence(timeout: 5))
        // Done: the message box is back, and the chat's model is the one loaded.
        XCTAssertTrue(input.waitForExistence(timeout: 30))
        XCTAssertFalse(app.staticTexts["Inkling 2 Mini isn’t on this iPhone"].exists)
        eventually("its model loaded", timeout: 30) { memory.last == "load \(Self.missing)" }
        send("Back again")
        eventually("the request", timeout: 30) { !requests.filter { $0["stream"] as? Bool == true }.isEmpty }
        XCTAssertEqual(requests.last?["model"] as? String, Self.missing)
        assertNothingWentWrong()
    }

    func testDeletingTheModelOfAChatLeavesItReadableAsMissing() {
        // The Inkling chat is open and its model loaded; Models is reached from a new session.
        open(chats: [Self.chats[1], Self.chats[0]])
        eventually("Inkling loaded") { memory == ["load \(Self.inkling)"] }
        app.buttons["Chats"].tap()
        app.buttons["New session"].tap()
        let models = pill("Inkling 2 Mini")
        XCTAssertTrue(models.waitForExistence(timeout: 5))
        models.tap()
        XCTAssertTrue(app.staticTexts["More models"].waitForExistence(timeout: 5))
        app.staticTexts["More models"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5))
        let row = app.staticTexts.matching(identifier: "Inkling 2 Mini").allElementsBoundByIndex.last!
        row.press(forDuration: 1.0)
        let delete = app.buttons.containing(NSPredicate(format: "label BEGINSWITH 'Delete '")).firstMatch
        XCTAssertTrue(delete.waitForExistence(timeout: 5))
        delete.tap()
        eventually("the model was unloaded") { memory.last == "unload" }
        app.buttons["Back"].tap()
        if app.buttons["Close"].waitForExistence(timeout: 3) { app.buttons["Close"].tap() }
        XCTAssertTrue(app.staticTexts["Select model"].waitForNonExistence(timeout: 5))
        sleep(1)
        openFromSidebar("Inkling chat")
        XCTAssertTrue(app.staticTexts["Inkling 2 Mini isn’t on this iPhone"].waitForExistence(timeout: 10))
        XCTAssertFalse(app.buttons["Send"].exists)
        XCTAssertTrue(app.staticTexts["It is bread."].exists)
        // Nothing was loaded back for it (the deleted model); the new session's own model, Qwen, loads as the chat is on screen.
        XCTAssertFalse(memory.dropFirst().contains("load \(Self.inkling)"), "the deleted model was loaded back: \(memory)")
        XCTAssertEqual(memory.prefix(2), ["load \(Self.inkling)", "unload"])
    }

    // MARK: a chat whose model is gone

    var newSession: XCUIElement {
        app.buttons.matching(identifier: "New session").allElementsBoundByIndex.first { $0.isHittable } ?? app.buttons["New session"]
    }

    func testNewSessionBesideTheDownloadOpensSelectModel() {
        open(chats: [Self.chats[3], Self.chats[0]])
        XCTAssertTrue(app.staticTexts["Inkling 2 Mini isn’t on this iPhone"].waitForExistence(timeout: 10))
        XCTAssertTrue(app.buttons["Download 10.6 GiB"].exists)
        XCTAssertTrue(newSession.exists)
        XCTAssertEqual(app.buttons["Download 10.6 GiB"].frame.width, newSession.frame.width, accuracy: 2)
        XCTAssertEqual(newSession.frame.height, 50, accuracy: 1)
        eventually("what is on the phone loaded at launch") { memory == ["load \(Self.qwen)"] }
        newSession.tap()
        XCTAssertTrue(app.staticTexts["Select model"].waitForExistence(timeout: 5))
        // Only models on the phone; nothing loads or unloads by itself.
        XCTAssertFalse(app.staticTexts["Download 10.6 GiB"].exists)
        sleep(2)
        XCTAssertEqual(memory, ["load \(Self.qwen)"])
        app.buttons["Close"].tap()
        XCTAssertTrue(app.buttons["Model: Qwen 4 35B A3B"].waitForExistence(timeout: 5))
        XCTAssertTrue(input.exists)
        // The old chat is still in the sidebar.
        app.buttons["Chats"].tap()
        XCTAssertTrue(app.descendants(matching: .any)["Gone chat"].firstMatch.waitForExistence(timeout: 5))
        assertNothingWentWrong()
    }

    func testDownloadKeepsShowingItsProgressBesideNewSession() {
        open(chats: [Self.chats[3], Self.chats[0]])
        XCTAssertTrue(app.buttons["Download 10.6 GiB"].waitForExistence(timeout: 10))
        app.buttons["Download 10.6 GiB"].tap()
        XCTAssertTrue(app.buttons.containing(NSPredicate(format: "label BEGINSWITH 'Downloading'")).firstMatch.waitForExistence(timeout: 5))
        XCTAssertTrue(newSession.exists)
    }

    func testNewSessionWithNoModelOnThePhoneOpensModels() {
        // Qwen is the only model; it is deleted from Models, then the Gone chat asks for a new session.
        open(chats: [Self.chats[3]], more: ["TSUNAMI_ADD_FILES": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf",
                                           "TSUNAMI_REMOVE_FILES": "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf," + Self.missingFile + "," + Self.originalFiles])
        XCTAssertTrue(app.staticTexts["Inkling 2 Mini isn’t on this iPhone"].waitForExistence(timeout: 10))
        newSession.tap()
        XCTAssertTrue(app.staticTexts["More models"].waitForExistence(timeout: 5))
        app.staticTexts["More models"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5))
        app.staticTexts.matching(identifier: "Qwen 4 35B A3B").allElementsBoundByIndex.last!.press(forDuration: 1.0)
        let delete = app.buttons.containing(NSPredicate(format: "label BEGINSWITH 'Delete '")).firstMatch
        XCTAssertTrue(delete.waitForExistence(timeout: 5))
        delete.tap()
        app.buttons["Back"].tap()
        if app.buttons["Close"].waitForExistence(timeout: 3) { app.buttons["Close"].tap() }
        XCTAssertTrue(app.staticTexts["Select model"].waitForNonExistence(timeout: 5))
        sleep(1)
        openFromSidebar("Gone chat")
        XCTAssertTrue(app.staticTexts["Inkling 2 Mini isn’t on this iPhone"].waitForExistence(timeout: 10))
        newSession.tap()
        // No model to choose from: Models, not an empty sheet.
        XCTAssertTrue(app.staticTexts["Recommended"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["Your models"].exists)
    }

    func testChatsOfTheUncensoredQwenMoveToTheOriginalOnce() {
        open(chats: [Self.chats[0], Self.chats[1]], more: ["TSUNAMI_MOVE_QWEN": "1"])
        // The Qwen chat belongs to the original now, which is not on this phone; the Inkling chat is as it was.
        XCTAssertTrue(app.staticTexts["Qwen 4 35B A3B isn’t on this iPhone"].waitForExistence(timeout: 10))
        openFromSidebar("Inkling chat")
        XCTAssertTrue(pill("Inkling 2 Mini").waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["Inkling 2 Mini isn’t on this iPhone"].exists)
    }

    // MARK: a model picked for a new session, while the old one is still being let go

    func pick(_ name: String) {
        let button = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Model: '")).firstMatch
        XCTAssertTrue(button.waitForExistence(timeout: 5))
        button.tap()
        XCTAssertTrue(app.staticTexts["Select model"].waitForExistence(timeout: 5))
        app.staticTexts.matching(identifier: name).allElementsBoundByIndex.last!.tap()
    }
    func startSlowSwitch() {
        open(chats: [], unload: 4)
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        pick("Inkling 2 Mini")
    }
    var asked: [[String: Any]] { requests.filter { $0["stream"] as? Bool == true } }

    // MARK: a tap always does something

    func openPicker() {
        app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Model: '")).firstMatch.tap()
        XCTAssertTrue(app.staticTexts["Select model"].waitForExistence(timeout: 5))
    }
    var loadingRow: XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'Inkling 2 Mini' AND value BEGINSWITH 'Loading'")).firstMatch
    }

    /// The sheet, opened again during a switch, shows that the picked model is on its way.
    func testTheSheetShowsTheSwitch() {
        startSlowSwitch()
        XCTAssertTrue(app.staticTexts["Select model"].waitForNonExistence(timeout: 3), "the tap leaves the sheet open")
        openPicker()
        XCTAssertTrue(loadingRow.waitForExistence(timeout: 2), "nothing shows the switch")
        eventually("Inkling is loaded", timeout: 30) { memory.last == "load \(Self.inkling)" }
        XCTAssertTrue(loadingRow.waitForNonExistence(timeout: 10), "it goes on showing after the load")
    }

    /// The engine lost its model and says it is stuck, while the app still counts the model as its own.
    func testATapOnAModelThatIsStuckBringsItBack() {
        open(chats: [])
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        sleep(3)
        _ = call("sim/state", body: ["state": "stuck"])
        sleep(2)
        pick("Qwen 4 35B A3B")
        eventually("Qwen is loaded again") { memory == ["load \(Self.qwen)", "unload", "load \(Self.qwen)"] }
    }

    /// An engine out of reach is said to be that, in the chat, and the next tap switches.
    func testASwitchWithTheEngineOutOfReachSaysSoAndCanBeRepeated() {
        open(chats: [])
        eventually("Qwen loaded") { memory == ["load \(Self.qwen)"] }
        sleep(3)
        _ = call("sim/leave", body: ["seconds": 30])
        let left = Date()
        usleep(400_000)
        pick("Inkling 2 Mini")
        let said = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'reach its engine'")).firstMatch
        XCTAssertTrue(said.waitForExistence(timeout: 22), "nothing is said")
        sleep(UInt32(max(34 - Date().timeIntervalSince(left), 0)))
        pick("Inkling 2 Mini")
        eventually("Inkling is loaded", timeout: 30) { memory.last == "load \(Self.inkling)" }
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload", "load \(Self.inkling)"])
    }

    func testThePickedModelShowsAtOnceAndKeepsShowing() {
        startSlowSwitch()
        // The old model is still being unloaded (4 s): the button already names the new one.
        XCTAssertTrue(app.buttons["Model: Inkling 2 Mini"].waitForExistence(timeout: 2))
        sleep(2)
        XCTAssertTrue(app.buttons["Model: Inkling 2 Mini"].exists)
        eventually("Inkling loaded", timeout: 30) { memory == ["load \(Self.qwen)", "unload", "load \(Self.inkling)"] }
        sleep(1)
        XCTAssertTrue(app.buttons["Model: Inkling 2 Mini"].exists)
        XCTAssertFalse(app.buttons["Model: Qwen 4 35B A3B"].exists)
        assertNothingWentWrong()
    }

    func testAFirstMessageDuringTheUnloadFixesTheChatToThePickedModel() {
        startSlowSwitch()
        send("Quick question")
        eventually("the request", timeout: 40) { !asked.isEmpty }
        XCTAssertEqual(asked.first?["model"] as? String, Self.inkling)
        XCTAssertEqual(asked.first?["loaded"] as? String, Self.inkling)
        XCTAssertTrue(pill("Inkling 2 Mini").waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["Model: Qwen 4 35B A3B"].exists)
        // Qwen was let go once and never asked for again.
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload", "load \(Self.inkling)"])
        assertNothingWentWrong()
    }

    func testLeavingAndReturningDuringTheUnloadStillEndsOnThePickedModel() {
        startSlowSwitch()
        XCUIDevice.shared.press(.home)
        sleep(6)
        app.activate()
        XCTAssertTrue(pill("Inkling 2 Mini").waitForExistence(timeout: 10), "buttons: \(app.buttons.allElementsBoundByIndex.map(\.label)) memory: \(memory)")
        eventually("Inkling is the model in memory", timeout: 40) { memory.last == "load \(Self.inkling)" }
        send("Still mine?")
        eventually("the request", timeout: 40) { !asked.isEmpty }
        XCTAssertEqual(asked.last?["model"] as? String, Self.inkling)
        XCTAssertFalse(memory.dropFirst().contains("load \(Self.qwen)"), "\(memory)")
        assertNothingWentWrong()
    }

    func testPickingAThenBThenAQuicklyEndsOnA() {
        startSlowSwitch()
        pick("Qwen 4 35B A3B")
        XCTAssertTrue(app.buttons["Model: Qwen 4 35B A3B"].waitForExistence(timeout: 3))
        eventually("Qwen is the model in memory again", timeout: 40) { memory.last == "load \(Self.qwen)" && memory.count >= 3 }
        sleep(2)
        XCTAssertFalse(memory.contains("load \(Self.inkling)"), "\(memory)")
        XCTAssertTrue(app.buttons["Model: Qwen 4 35B A3B"].exists)
        send("Back on A")
        eventually("the request", timeout: 40) { !asked.isEmpty }
        XCTAssertEqual(asked.last?["model"] as? String, Self.qwen)
        assertNothingWentWrong()
    }

    func testAnOldChatOpenedWhileThePickedModelLoadsWinsThenNewSessionKeepsWhatIsInMemory() {
        // A new session picks Inkling (a slow load); the old Qwen chat is opened before it is done and
        // stays open. The chat's model wins, as the spec says; a new session then keeps the model in
        // memory, which is Qwen. The button names it at once and does not change by itself.
        open(chats: [Self.chats[0]], load: 4)
        eventually("Qwen loaded for the open chat") { memory == ["load \(Self.qwen)"] }
        app.buttons["Chats"].tap()
        newSession.tap()
        pick("Inkling 2 Mini")
        XCTAssertTrue(app.buttons["Model: Inkling 2 Mini"].waitForExistence(timeout: 3))
        eventually("Inkling was asked for") { memory.contains("load \(Self.inkling)") }
        openFromSidebar("Qwen chat")
        eventually("Qwen came back for its chat", timeout: 40) { memory.last == "load \(Self.qwen)" && memory.count >= 5 }
        app.buttons["Chats"].tap()
        newSession.tap()
        XCTAssertTrue(app.buttons["Model: Qwen 4 35B A3B"].waitForExistence(timeout: 5))
        sleep(2)
        XCTAssertTrue(app.buttons["Model: Qwen 4 35B A3B"].exists)
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload", "load \(Self.inkling)", "unload", "load \(Self.qwen)"])
        send("Which one answers?")
        eventually("the request", timeout: 40) { !asked.isEmpty }
        XCTAssertEqual(asked.last?["model"] as? String, Self.qwen)
        assertNothingWentWrong()
    }
}
