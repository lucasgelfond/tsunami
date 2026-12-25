import XCTest

/// Opening a page and closing it again does nothing to the engine and nothing to the chat:
/// the launch happens once per start of the app, however many pages are shown and closed over it.
/// (A full-screen page takes the view under it away, which runs its onAppear again.)
final class PageLaunchTests: XCTestCase {
    private static let qwen = "qwen4-35b-a3b-uncensored-iq2_xs"
    private let engine = URL(string: "http://127.0.0.1:\(Engine.port)")!
    private var app: XCUIApplication!

    override func tearDown() {
        app?.terminate()
        super.tearDown()
    }

    private func call(_ path: String, body: [String: Any]? = nil) -> Any? {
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

    /// What the engine was told to load or unload, in order.
    private var memory: [String] {
        ((call("sim/log") as? [[String: Any]]) ?? []).compactMap { item in
            switch item["event"] as? String {
            case "load": return "load \(item["model"] as? String ?? "?")"
            case "unload": return "unload"
            default: return nil
            }
        }
    }

    private func open(send: String? = nil) {
        continueAfterFailure = false
        _ = call("sim/reset", body: ["load_seconds": 1.0, "unload_seconds": 0])
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", Self.qwen, "-tsunami_load_deaths", "0"]
        app.launchEnvironment["TSUNAMI_ADD_FILES"] = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
        if let send { app.launchEnvironment["TSUNAMI_SEND"] = send }
        app.launchOnPort()
    }

    private func eventually(_ what: String, timeout: TimeInterval = 25, _ check: () -> Bool) {
        let end = Date().addingTimeInterval(timeout)
        while !check() {
            if Date() > end { return XCTFail("never: \(what). Memory: \(memory)") }
            Thread.sleep(forTimeInterval: 0.2)
        }
    }

    /// The model pill, then More models, by taps: no launch switches.
    private func openModelsByTapping() {
        // The model's name is a button only in a chat with no messages yet: a new session.
        app.buttons["Chats"].tap()
        let new = app.buttons["New session"]
        XCTAssertTrue(new.waitForExistence(timeout: 5))
        new.tap()
        let pill = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Model: '")).firstMatch
        XCTAssertTrue(pill.waitForExistence(timeout: 10))
        pill.tap()
        XCTAssertTrue(app.staticTexts["Model settings"].waitForExistence(timeout: 5))
        app.staticTexts["Model settings"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5))
        sleep(1)
    }

    private func closeModelsAndTheSheet() {
        app.buttons["Back"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForNonExistence(timeout: 5), "Models is closed")
        if app.buttons["Close"].waitForExistence(timeout: 3) { app.buttons["Close"].tap() }
        XCTAssertTrue(app.staticTexts["Select model"].waitForNonExistence(timeout: 5), "the sheet is closed too, and stays closed")
        sleep(2)
    }

    func testOpeningAndClosingModelsTellsTheEngineNothing() {
        open()
        eventually("the launch load") { memory == ["load \(Self.qwen)"] }
        let before = memory
        openModelsByTapping()
        closeModelsAndTheSheet()
        XCTAssertEqual(memory, before, "no load and no unload by opening and closing a page")
        // Again: still nothing.
        openModelsByTapping()
        closeModelsAndTheSheet()
        XCTAssertEqual(memory, before)
        XCTAssertFalse(app.staticTexts["Your models"].exists)
    }

    /// A reply is being written: Tools opens as a page over the attach sheet and closes again. The
    /// model's name is no longer a button once there are messages, so this is the page to open then.
    func testAReplyBeingWrittenGoesOnWhileAPageIsOpenedAndClosed() {
        open(send: "A long reply")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).firstMatch.waitForExistence(timeout: 30))
        let before = memory
        let plus = app.buttons["Add camera, photos or files"]
        XCTAssertTrue(plus.waitForExistence(timeout: 10))
        plus.tap()
        let tools = app.staticTexts["Tools"]
        XCTAssertTrue(tools.waitForExistence(timeout: 5))
        tools.tap()
        XCTAssertTrue(app.buttons["Back"].waitForExistence(timeout: 5), "the Tools page is open")
        sleep(1)
        app.buttons["Back"].tap()
        XCTAssertTrue(app.buttons["Back"].waitForNonExistence(timeout: 5), "the Tools page is closed")
        sleep(1)
        XCTAssertEqual(memory, before, "the engine was not asked to change what is in memory")
        XCTAssertTrue(app.buttons["Stop"].waitForNonExistence(timeout: 90), "the reply went on to its end: the send button is back")
        XCTAssertGreaterThan(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).count, 10, "and what it wrote is there")
    }
}
