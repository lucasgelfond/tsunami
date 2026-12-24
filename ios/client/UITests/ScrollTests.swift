import XCTest

/// How smoothly the chat scrolls while a model writes, by Apple's own count of late frames
/// (hitches), which also sees those the system draws late. Only an iPhone has the numbers:
///
///   TEST_RUNNER_MODEL=<id or empty> TEST_RUNNER_SWITCHES="TSUNAMI_QOS=below TSUNAMI_LOAD=65536:affine-k8v4" \
///   xcodebuild test -only-testing:TsunamiUITests/ScrollTests -destination id=<iPhone> …
///
/// With MODEL empty no reply is written: the list alone, to compare with.
final class ScrollTests: XCTestCase {
    /// In the simulator: a swipe and the scripted scroll are both noticed and counted (the log
    /// says so: dev/sim/run.sh log).
    func testAFingerAndTheScriptAreNoticed() {
        let app = XCUIApplication()
        app.launchArguments = ["-tsunami_load_deaths", "0"]
        app.launchEnvironment["TSUNAMI_SEND"] = "A long reply please"
        app.launchEnvironment["TSUNAMI_SCROLL"] = "4"
        app.launchOnPort()
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'A line of a long reply'")).element(boundBy: 8).waitForExistence(timeout: 40))
        for _ in 0..<3 { app.swipeDown(); app.swipeUp() }
        sleep(16)
        XCTAssertEqual(app.state, .runningForeground)
    }

    func testScrollingWhileAModelWrites() throws {
        #if targetEnvironment(simulator)
        throw XCTSkip("measured on an iPhone")
        #else
        let given = ProcessInfo.processInfo.environment
        let model = given["MODEL"] ?? ""
        let app = XCUIApplication()
        for pair in (given["SWITCHES"] ?? "").split(separator: " ") {
            let parts = pair.split(separator: "=", maxSplits: 1).map(String.init)
            if parts.count == 2 { app.launchEnvironment[parts[0]] = parts[1] }
        }
        if !model.isEmpty {
            app.launchArguments = ["-tsunami_selected_model", model, "-tsunami_load_deaths", "0"]
            app.launchEnvironment["TSUNAMI_SEND"] = "Count from one to three hundred, one number a line, in words."
        }
        app.launchOnPort()
        if !model.isEmpty {
            XCTAssertTrue(app.buttons["Stop"].waitForExistence(timeout: 60))
            sleep(45) // the load, the first word, and enough lines to scroll
            XCTAssertTrue(app.buttons["Stop"].exists, "nothing is being written")
        }
        let options = XCTMeasureOptions()
        options.iterationCount = 3
        options.invocationOptions = [.manuallyStop]
        measure(metrics: [XCTOSSignpostMetric.scrollingAndDecelerationMetric], options: options) {
            app.swipeDown(velocity: .fast)
            stopMeasuring()
            app.swipeUp(velocity: .fast)
        }
        if !model.isEmpty { XCTAssertTrue(app.buttons["Stop"].exists, "the reply ended before the measurement did") }
        #endif
    }
}
