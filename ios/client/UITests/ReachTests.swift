import XCTest

/// The engine out of reach, as after a suspension, where iOS takes its listening socket away
/// and tells no one. The stand-in (dev/sim/engine.py) goes away the same way and comes back
/// only when the app asks it to listen again.
final class ReachTests: XCTestCase {
    private let engine = URL(string: "http://127.0.0.1:\(Engine.port)")!
    private var app: XCUIApplication!

    private func call(_ path: String, body: [String: Any]? = nil) -> Any? {
        var request = URLRequest(url: engine.appendingPathComponent(path), timeoutInterval: 3)
        if let body {
            request.httpMethod = "POST"
            request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        var result: Any?
        let done = expectation(description: path)
        URLSession(configuration: .ephemeral).dataTask(with: request) { data, _, _ in
            result = data.flatMap { try? JSONSerialization.jsonObject(with: $0) }
            done.fulfill()
        }.resume()
        wait(for: [done], timeout: 5)
        return result
    }
    private func count(_ event: String) -> Int {
        ((call("sim/log") as? [[String: Any]]) ?? []).filter { $0["event"] as? String == event && $0["stream"] as? Bool != false }.count
    }
    private func texts(_ part: String) -> XCUIElementQuery {
        app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", part))
    }

    private func open(loadSeconds: Double = 0.3, before: () -> Void = {}) {
        continueAfterFailure = false
        _ = call("sim/reset", body: ["load_seconds": loadSeconds])
        before()
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", "qwen4-35b-a3b-uncensored-iq2_xs", "-tsunami_load_deaths", "0"]
        app.launchEnvironment["TSUNAMI_CHATS"] = "[]"
        app.launchOnPort()
    }
    override func tearDown() { app?.terminate() }

    private func send(_ text: String) {
        let input = app.textViews.firstMatch.exists ? app.textViews.firstMatch : app.textFields.firstMatch
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        input.tap()
        input.typeText(text)
        app.buttons["Send"].tap()
    }
    /// `replies` whole ones are there: each ends with its speed.
    private func wholeReplies(_ replies: Int, file: StaticString = #filePath, line: UInt = #line) {
        let end = Date().addingTimeInterval(40)
        while texts("tok/s decode").count < replies {
            if Date() > end { return XCTFail("\(texts("tok/s decode").count) of \(replies) replies", file: file, line: line) }
            usleep(200_000)
        }
        XCTAssertFalse(app.buttons["Try again"].exists, file: file, line: line)
    }

    func testAMessageAfterTheSocketsWentIsAnsweredWithoutALoad() {
        open()
        send("What is tea?")
        wholeReplies(1)
        XCUIDevice.shared.press(.home)
        _ = call("sim/leave", body: [:])
        sleep(2)
        app.activate()
        send("What is salt?")
        wholeReplies(2)
        XCTAssertGreaterThan(count("listen again"), 0)
        XCTAssertEqual(count("load"), 1, "the model was loaded again")
    }

    /// The engine refuses a load while another is under way. The model in use here must be the
    /// one that then answers, not the one that happened to be loading.
    func testALoadUnderWayGivesWayToTheModelInUse() {
        open(loadSeconds: 8) { _ = call("api/model/load", body: ["model_id": "another"]) }
        send("What is tea?")
        wholeReplies(1)
        XCTAssertGreaterThan(count("load refused"), 0, "no load was refused, so this tested nothing")
        let chats = ((call("sim/log") as? [[String: Any]]) ?? []).filter { $0["event"] as? String == "chat" && $0["stream"] as? Bool != false }
        XCTAssertEqual(chats.last?["loaded"] as? String, "qwen4-35b-a3b-uncensored-iq2_xs", "another model answered")
    }

    func testOutOfReachForLongerOffersToTryAgain() {
        open()
        send("What is tea?")
        wholeReplies(1)
        _ = call("sim/leave", body: ["seconds": 25])
        let left = Date()
        usleep(400_000)
        send("What is salt?")
        XCTAssertTrue(app.buttons["Try again"].waitForExistence(timeout: 20))
        XCTAssertEqual(texts("What is salt?").count, 1)
        sleep(UInt32(max(27 - Date().timeIntervalSince(left), 0)))
        app.buttons["Try again"].tap()
        wholeReplies(2)
        XCTAssertEqual(texts("What is salt?").count, 1, "the message is there twice")
        XCTAssertEqual(count("load"), 1, "the model was loaded again")
    }

    /// A model whose load ended the app twice in a row is not loaded at the next launch, which
    /// might end a third time: the chats stay readable, and a message loads it.
    func testAModelThatEndedTheAppTwiceWaitsForAMessage() {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", "qwen4-35b-a3b-uncensored-iq2_xs"]
        app.launchEnvironment["TSUNAMI_CHATS"] = "[]"
        // One that ends well first, so that the count begins at none.
        _ = call("sim/reset", body: ["load_seconds": 0.5])
        app.launchOnPort()
        if count("load") == 0 { send("Hello") }
        sleep(5)
        app.terminate()
        _ = call("sim/reset", body: ["load_seconds": 30])
        for launch in 1...2 {
            app.launchOnPort()
            sleep(4)
            XCTAssertEqual(count("load"), launch)
            app.terminate()
        }
        _ = call("sim/reset", body: ["load_seconds": 0.3])
        app.launchOnPort()
        sleep(5)
        XCTAssertEqual(count("load"), 0, "loaded again though it ended the app twice")
        send("What is tea?")
        wholeReplies(1)
        XCTAssertEqual(count("load"), 1)
    }

    /// Closing the app in the app switcher is no crash, also in the middle of a load.
    func testClosingTheAppDuringALoadIsNoCrash() {
        continueAfterFailure = false
        _ = call("sim/reset", body: ["load_seconds": 30])
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", "qwen4-35b-a3b-uncensored-iq2_xs"]
        app.launchEnvironment["TSUNAMI_CHATS"] = "[]"
        app.launchOnPort()
        if count("load") == 0 { send("Hello") } // marks of the tests before
        for _ in 0..<2 {
            sleep(3)
            closeInTheSwitcher()
            app.launchOnPort()
        }
        sleep(4)
        XCTAssertEqual(count("load"), 3, "the third launch does not load")
    }
    private func closeInTheSwitcher() {
        let home = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let at = { (y: CGFloat) in home.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: y)) }
        let card = home.otherElements.matching(NSPredicate(format: "identifier BEGINSWITH 'card:online.lucasgelfond.tsunami'")).firstMatch
        // The card is listed at all times, so the switcher is opened without looking for it.
        at(0.998).press(forDuration: 0.1, thenDragTo: at(0.6), withVelocity: 400, thenHoldForDuration: 1.2)
        sleep(1)
        XCTAssertTrue(card.exists, "no app switcher")
        // The app's card lies right of the middle beside another's, and in the middle alone.
        let on = { (y: CGFloat) in home.coordinate(withNormalizedOffset: CGVector(dx: 0.75, dy: y)) }
        on(0.5).press(forDuration: 0.05, thenDragTo: on(0.02), withVelocity: 3000, thenHoldForDuration: 0)
        XCTAssertTrue(app.wait(for: .notRunning, timeout: 5), "not closed")
    }

    func testLeavingBeforeTheFirstWordGoesOnOnReturn() {
        open()
        send("What is tea?")
        wholeReplies(1)
        send("What is salt, slowly?") // the engine says nothing for six seconds
        XCUIDevice.shared.press(.home)
        sleep(3)
        app.activate()
        wholeReplies(2)
        XCTAssertEqual(texts("What is salt, slowly?").count, 1)
    }
}
