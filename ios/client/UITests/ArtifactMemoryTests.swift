import XCTest

/// A page that runs full screen next to a large model gets the app ended by iOS: while it is open the model is let
/// go of, and it is loaded again when the page is closed. A reply being written ends in order first, and goes on after.
/// What the engine was asked is read from the stand-in's log.
extension ChatModelTests {
    private func openWithFiles(_ send: String, unload: Double = 0, stop: Double = 0) {
        // As `open`, with the tool that writes files switched on.
        continueAfterFailure = false
        _ = call("sim/reset", body: ["load_seconds": 0.3, "unload_seconds": unload, "stop_seconds": stop, "speed": 25.0])
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", Self.qwen, "-tsunami_load_deaths", "0", "-tsunami_chats_moved_to_original_qwen", "0", "-tsunami_tool_files", "always"]
        app.launchEnvironment["TSUNAMI_SETTLE_MS"] = "500"
        app.launchEnvironment["TSUNAMI_DOWNLOADS"] = engine.appendingPathComponent("models").absoluteString
        app.launchEnvironment["TSUNAMI_ADD_FILES"] = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf,Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
        app.launchEnvironment["TSUNAMI_REMOVE_FILES"] = Self.missingFile + "," + Self.originalFiles
        if let unfix = ProcessInfo.processInfo.environment["TSUNAMI_UNFIX"] { app.launchEnvironment["TSUNAMI_UNFIX"] = unfix }
        app.launchEnvironment["TSUNAMI_SEND"] = send
        app.launchOnPort()
    }

    private var play: XCUIElement { app.buttons["Play"] }
    private var closeButton: XCUIElement { app.buttons["Close"] }

    func testAnOpenPageHasTheMemoryAndTheModelComesBackWhenItIsClosed() {
        openWithFiles("Make a pagegame")
        XCTAssertTrue(play.waitForExistence(timeout: 60))
        eventually("the model was loaded and the reply is over") { self.memory == ["load \(Self.qwen)"] && !self.app.buttons["Stop"].exists }
        play.tap()
        XCTAssertTrue(app.descendants(matching: .any).matching(identifier: "artifact-full").firstMatch.waitForExistence(timeout: 15))
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload"], "while the page is open the model is not in memory")
        sleep(1)   // an absence is watched for a moment, not for long: a load comes at once or from a reason that these tests name
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload"], "and stays away while the page is open")
        closeButton.tap()
        eventually("the model is loaded again") { self.memory == ["load \(Self.qwen)", "unload", "load \(Self.qwen)"] }
        assertNothingWentWrong()
    }

    /// The reply that is running when Play is pressed ends in order (the engine is told to stop), the model goes, and at the
    /// close the model comes back and the reply goes on to its end.
    func testAReplyThatIsRunningWhenPlayIsPressedEndsInOrderAndGoesOnAfterwards() {
        openWithFiles("Make a pagegame at length")
        XCTAssertTrue(play.waitForExistence(timeout: 60))
        XCTAssertTrue(app.buttons["Stop"].exists, "the reply is still being written after the file")
        let before = requests.count
        play.tap()
        XCTAssertTrue(app.descendants(matching: .any).matching(identifier: "artifact-full").firstMatch.waitForExistence(timeout: 20))
        XCTAssertEqual(memory.last, "unload")
        XCTAssertFalse(log.filter { $0["event"] as? String == "stop" }.isEmpty, "the engine was asked to end the reply in order")
        let during = requests.count
        sleep(1)
        XCTAssertEqual(requests.count, during, "nothing is written while the page is open")
        closeButton.tap()
        eventually("the reply goes on to its end", timeout: 60) { self.app.staticTexts.containing(NSPredicate(format: "label == '39.'")).firstMatch.exists }
        XCTAssertGreaterThan(requests.count, during)
        XCTAssertGreaterThanOrEqual(requests.count, before)
    }

    /// Play shows the page at once, even where the engine is slow to stop the reply and to let go of the model (a memory-starved
    /// phone takes seconds to do each): they go on in the background, and the model is let go of all the same.
    func testPlayShowsThePageAtOnceWhileTheEngineIsSlowToStopAndUnload() {
        openWithFiles("Make a pagegame at length", unload: 6, stop: 4)
        XCTAssertTrue(play.waitForExistence(timeout: 60))
        XCTAssertTrue(app.buttons["Stop"].exists, "the reply is still being written after the file")
        play.tap()
        XCTAssertTrue(app.descendants(matching: .any).matching(identifier: "artifact-full").firstMatch.waitForExistence(timeout: 1.5),
                      "the page is there within a second of the tap, not after the stop (4 s) and the unload (6 s)")
        XCTAssertTrue(closeButton.exists, "and can be closed at once")
        eventually("the model is let go of in the background", timeout: 30) { self.memory.last == "unload" }
        closeButton.tap()
        eventually("the model comes back and the reply goes on to its end", timeout: 90) {
            self.memory.filter { $0.hasPrefix("load") }.count == 2 && self.app.staticTexts.containing(NSPredicate(format: "label == '39.'")).firstMatch.exists
        }
    }

    /// While a page is open nothing asks the engine to load the model, even with a reply that was left waiting to go on and the
    /// app coming back to the front (which loads the model and goes on with the reply as a rule). At the close it does both.
    func testNothingLoadsTheModelWhileAPageIsOpenAndTheLeftReplyGoesOnAfterTheClose() {
        openWithFiles("Make a pagegame at length", unload: 2, stop: 1)
        XCTAssertTrue(play.waitForExistence(timeout: 60))
        play.tap()
        XCTAssertTrue(app.descendants(matching: .any).matching(identifier: "artifact-full").firstMatch.waitForExistence(timeout: 5))
        eventually("the model is let go of", timeout: 30) { self.memory.last == "unload" }
        // The app leaves the front and returns: as a rule the model is loaded and the left reply goes on.
        XCUIDevice.shared.press(.home)
        sleep(1)
        app.activate()
        sleep(3)   // a load that the open page should have stopped would reach the engine within this
        XCTAssertEqual(memory, ["load \(Self.qwen)", "unload"], "no load reached the engine while the page was open")
        XCTAssertTrue(closeButton.exists, "the page is still open")
        let during = requests.count
        closeButton.tap()
        eventually("it reloads", timeout: 30) { self.memory == ["load \(Self.qwen)", "unload", "load \(Self.qwen)"] }
        eventually("the left reply goes on to its end", timeout: 90) { self.app.staticTexts.containing(NSPredicate(format: "label == '39.'")).firstMatch.exists }
        XCTAssertGreaterThan(requests.count, during)
    }
}
