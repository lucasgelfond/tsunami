import XCTest

/// The small controls inside rows that can be tapped: they act, and the row does not.
final class ModelRowTests: XCTestCase {
    private var app: XCUIApplication!
    private static let builtIn = ["qwen4-35b-a3b-uncensored-iq2_xs", "qwen4-35b-a3b-uncensored-iq3_s", "inkling-2-mini-iq2_s", "inkling-2-mini-q2_k_xl",
                          "inkling-2-mini-iq3_s"]

    private static let hubModels = [
        "hf:jimbothigpen/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-GGUF/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-Q2_K_XL-attnQ8_0.gguf",
        "hf:jimbothigpen/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-GGUF/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-IQ2_S-attnQ8_0.gguf",
        "hf:SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf",
        "hf:Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF/LFM3-1.7B-Heretic-Abliterated-Q4_K_M.gguf",
        "hf:Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF/LFM3-1.7B-Heretic-Abliterated-Q4_0.gguf",
    ]

    /// Opens the app with no speeds known and none worked out by itself.
    private func open(_ environment: [String: String]) {
        continueAfterFailure = false
        // Each plan takes long enough for its dots to be seen: a wait first looks after a second.
        var reset = URLRequest(url: URL(string: "http://127.0.0.1:\(Engine.port)/sim/reset")!)
        reset.httpMethod = "POST"
        reset.httpBody = Data(#"{"plan_seconds": 2}"#.utf8)
        let done = expectation(description: "reset")
        URLSession.shared.dataTask(with: reset) { _, _, _ in done.fulfill() }.resume()
        wait(for: [done], timeout: 10)
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_speed_estimates", "none", "-tsunami_estimates_planner", "1", "-tsunami_chat_speeds", "none", "-tsunami_planned_speeds", "none",
                               "-tsunami_failed_estimates", "(" + (Self.builtIn + Self.hubModels).map { "\"\($0)\"" }.joined(separator: ",") + ")"]
        app.launchEnvironment = environment
        app.launchOnPort()
    }
    private var clocks: XCUIElementQuery { app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Work out the speed of'")) }

    /// Taps `clock`: dots, then the number, with `title` still on screen.
    private func workOut(_ clock: XCUIElement, on title: String) {
        let name = clock.label.replacingOccurrences(of: "Work out the speed of ", with: "")
        XCTAssertGreaterThanOrEqual(clock.frame.width, 44)
        XCTAssertGreaterThanOrEqual(clock.frame.height, 44)
        let before = clocks.count
        clock.tap()
        XCTAssertTrue(app.descendants(matching: .any)["Working out the speed of \(name)"].waitForExistence(timeout: 2), "no dots")
        XCTAssertTrue(app.staticTexts[title].exists)
        let row = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS %@ AND value CONTAINS 'tokens per second'", name)).firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 10), "no number")
        XCTAssertEqual(clocks.count, before - 1)
        XCTAssertTrue(app.staticTexts[title].exists)
    }

    func testClockInSelectModel() {
        open(["TSUNAMI_SCREEN": "picker"])
        XCTAssertTrue(clocks.firstMatch.waitForExistence(timeout: 10))
        workOut(clocks.firstMatch, on: "Select model")
    }

    /// The edge between the two cards.
    private func openModels() -> CGFloat {
        open(["TSUNAMI_SCREEN": "more"])
        XCTAssertTrue(app.staticTexts["Recommended"].waitForExistence(timeout: 10))
        sleep(1)
        return app.staticTexts["Recommended"].frame.minY
    }

    func testClocksInModels() {
        let edge = openModels()
        let all = clocks.allElementsBoundByIndex.map { (label: $0.label, y: $0.frame.midY) }
        let mine = all.first { $0.y < edge }, recommended = all.first { $0.y > edge }
        XCTAssertNotNil(mine)
        XCTAssertNotNil(recommended)
        workOut(clocks[mine!.label].firstMatch, on: "Your models")
        workOut(clocks[recommended!.label].firstMatch, on: "Your models")
    }

    func testOpeningModelsStartsNothing() {
        _ = openModels()
        let before = clocks.count
        XCTAssertGreaterThan(before, 1)
        sleep(6)
        XCTAssertEqual(clocks.count, before)
        XCTAssertFalse(app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Working out'")).firstMatch.exists)
    }

    func testClockAndDownloadDoNotOverlap() {
        let edge = openModels()
        guard let clockButton = clocks.allElementsBoundByIndex.first(where: { $0.frame.minY > edge }) else {
            return XCTFail("no clock under the Recommended heading (at \(edge)); clocks at \(clocks.allElementsBoundByIndex.map { $0.frame.minY })")
        }
        let clock = clockButton.frame
        guard let downloadButton = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Download '")).allElementsBoundByIndex.first(where: { abs($0.frame.midY - clock.midY) < 10 }) else {
            return XCTFail("no download button level with the clock at \(clock.midY)")
        }
        let download = downloadButton.frame
        XCTAssertGreaterThanOrEqual(download.width, 44)
        XCTAssertLessThanOrEqual(clock.maxX, download.minX)
    }

    func testAProfileOpensItsPage() {
        let edge = openModels()
        XCTAssertFalse(app.staticTexts["GPU tuning"].exists)
        app.coordinate(withNormalizedOffset: .zero).withOffset(CGVector(dx: 120, dy: edge - 60)).tap()
        XCTAssertTrue(app.staticTexts["GPU tuning"].waitForExistence(timeout: 5))
    }

    func testDownloadAndStopInARow() {
        _ = openModels()
        let download = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Download '")).allElementsBoundByIndex.last!
        let name = download.label
        download.tap()
        let stop = app.buttons.matching(NSPredicate(format: "label ENDSWITH 'Stop'")).firstMatch
        XCTAssertTrue(stop.waitForExistence(timeout: 10))
        stop.tap()
        XCTAssertTrue(app.buttons[name].waitForExistence(timeout: 10))
        XCTAssertTrue(app.staticTexts["Your models"].exists)
    }

    /// With only mobile data, a download says it waits for Wi-Fi: no stuck bar, no error.
    func testADownloadWaitsForWiFiInsteadOfFailing() {
        open(["TSUNAMI_SCREEN": "more", "TSUNAMI_DOWNLOADS": "http://127.0.0.1:9", "TSUNAMI_NO_WIFI": "1"])
        XCTAssertTrue(app.staticTexts["Recommended"].waitForExistence(timeout: 10))
        let download = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Download '")).allElementsBoundByIndex.last!
        download.tap()
        let waiting = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'Waiting for Wi-Fi'")).firstMatch
        XCTAssertTrue(waiting.waitForExistence(timeout: 10), "no waiting text")
        sleep(2)
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'HTTP' OR label CONTAINS 'could not' OR label CONTAINS 'offline' OR label CONTAINS 'Needs'")).firstMatch.exists)
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Downloading'")).firstMatch.exists, "a bar stuck at 0")
    }

    /// In a new session, where the model can be chosen, the one in memory is only gone back to.
    func testTheModelInUseOnlyClosesTheSheet() {
        func log() -> [String] {
            let done = expectation(description: "log")
            var events: [[String: Any]] = []
            URLSession.shared.dataTask(with: URL(string: "http://127.0.0.1:\(Engine.port)/sim/log")!) { data, _, _ in
                events = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [[String: Any]] } ?? []
                done.fulfill()
            }.resume()
            wait(for: [done], timeout: 5)
            return events.compactMap { $0["event"] as? String }.filter { $0 == "load" || $0 == "unload" }
        }
        open(["TSUNAMI_CHATS": "[]"])
        sleep(5)
        let before = log()
        app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Model: '")).firstMatch.tap()
        let chosen = app.buttons.matching(NSPredicate(format: "selected == true")).firstMatch
        XCTAssertTrue(chosen.waitForExistence(timeout: 5))
        chosen.coordinate(withNormalizedOffset: CGVector(dx: 0.3, dy: 0.5)).tap()
        XCTAssertTrue(app.staticTexts["Select model"].waitForNonExistence(timeout: 3), "the sheet stays")
        sleep(2)
        XCTAssertFalse(before.isEmpty)
        XCTAssertEqual(log(), before, "the model in use was loaded again")
    }

}
