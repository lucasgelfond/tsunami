import XCTest

/// Tools as they are asked for, run and refused, against dev/sim/engine.py.
final class ToolTests: XCTestCase {
    private var app: XCUIApplication!

    private func open(_ message: String, levels: [String: String] = [:]) {
        continueAfterFailure = false
        app = XCUIApplication()
        for tool in ["web_search", "web_fetch", "run_javascript", "files"] {
            let usual = tool.hasPrefix("web") ? "always" : "ask"
            app.launchArguments += ["-tsunami_tool_\(tool)", levels[tool] ?? usual]
        }
        app.launchEnvironment["TSUNAMI_SEND"] = message
        app.launchOnPort()
    }
    private func text(containing part: String) -> XCUIElement {
        app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", part)).firstMatch
    }
    private func result(of line: String, is expected: String, file: StaticString = #filePath, at at: UInt = #line) {
        let folded = app.buttons[line]
        XCTAssertTrue(folded.waitForExistence(timeout: 20), "no line “\(line)”", file: file, line: at)
        folded.tap()
        XCTAssertTrue(text(containing: expected).waitForExistence(timeout: 3), "no result “\(expected)”", file: file, line: at)
    }

    func testCodeIsShownAskedAndRun() {
        open("If I save $6,000 a year at 6% for 30 years, what do I end up with?")
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 20))
        XCTAssertTrue(text(containing: "total = (total + 6000) * 1.06").exists)
        app.buttons["Allow once"].tap()
        result(of: "Ran code", is: "502810.0")
    }

    func testALongQuestionComesIntoView() {
        open("run: " + (1...40).map { "let a\($0) = \($0) // line \($0)" }.joined(separator: "\n"))
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 40))
        sleep(1)
        XCTAssertTrue(app.buttons["Allow once"].isHittable)
    }

    func testNoIsNo() {
        open("run: 6 * 7")
        XCTAssertTrue(app.buttons["No"].waitForExistence(timeout: 20))
        app.buttons["No"].tap()
        XCTAssertTrue(app.buttons["Didn’t run the code"].waitForExistence(timeout: 10))
    }

    func testStopEndsAQuestion() {
        open("run: 6 * 7")
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 20))
        app.buttons["Stop"].tap()
        XCTAssertTrue(app.buttons["Didn’t run the code"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["Send"].exists)
    }

    func testScriptHasNoNetwork() {
        open("run: fetch('https://example.com').then(r => 'reached ' + r.status, e => 'blocked ' + e)", levels: ["run_javascript": "always"])
        result(of: "Ran code", is: "blocked")
    }

    func testScriptCannotReachTheEngine() {
        open("run: fetch('http://127.0.0.1:\(Engine.port)/api/model/status', { mode: 'no-cors' }).then(() => 'reached', () => 'blocked')", levels: ["run_javascript": "always"])
        result(of: "Ran code", is: "blocked")
    }

    /// WebRTC goes past the content policy, so a script must not have it, nor a page to get it from.
    func testScriptHasNoWebRTCAndNoPage() {
        open("run: [typeof RTCPeerConnection, typeof webkitRTCPeerConnection, typeof document, typeof window].join(' ')", levels: ["run_javascript": "always"])
        result(of: "Ran code", is: "undefined undefined undefined undefined")
    }

    func testEndlessScriptIsStopped() {
        open("run: while (true) {}", levels: ["run_javascript": "always"])
        result(of: "Ran code", is: "Stopped after 10 seconds")
    }

    func testPageIsRead() {
        open("read https://example.com", levels: [:])
        result(of: "Read a page", is: "Example Domain")
    }

    /// A page's scripts could use WebRTC too: they do not run, and the text is read all the same.
    func testAPagesScriptsDoNotRun() {
        open("read http://127.0.0.1:\(Engine.port)/sim/page-scripted")
        result(of: "Read a page", is: "Written without a script")
    }

    /// A page that only scripts fill says so, so that the model does not make its content up.
    func testABlankPageSaysThatItsContentIsUnknown() {
        open("read http://127.0.0.1:\(Engine.port)/sim/page-blank")
        result(of: "Read a page", is: "content is unknown")
    }

    /// Public names that lead to 127.0.0.1, at once and after a redirect.
    func testANameThatLeadsHomeIsNotOpened() {
        open("read https://localtest.me/")
        result(of: "Read a page", is: "points to this phone")
    }
    func testARedirectToANameThatLeadsHomeIsNotFollowed() {
        open("read http://127.0.0.1:\(Engine.port)/sim/page-away")
        result(of: "Read a page", is: "points to this phone")
    }

    func testPagesOnThisPhoneAreNotRead() {
        open("read http://127.0.0.1:\(Engine.port)/api/model/status")
        result(of: "Read a page", is: "Only public")
    }

    func testFileIsAskedAndSaved() {
        open("Make a file of it")
        XCTAssertTrue(text(containing: "Save notes.md?").waitForExistence(timeout: 20))
        // It is asked about before its text is there (ContinueTests), and only once.
        XCTAssertFalse(text(containing: "Written by the model.").exists)
        app.buttons["Allow once"].tap()
        let folded = app.buttons["Wrote notes.md"]
        XCTAssertTrue(folded.waitForExistence(timeout: 20), "no line “Wrote notes.md”")
        folded.tap()
        let shown = app.textViews.matching(identifier: "tool-text").firstMatch
        XCTAssertTrue(shown.waitForExistence(timeout: 3))
        XCTAssertTrue(shown.label.contains("Written by the model."), "the folded row opens to the text")
    }

    /// In a chat longer than the screen, what is being written stays above the composer while nothing is touched:
    /// the list follows growth inside the reply, not only new messages.
    func testWhatIsBeingWrittenStaysInViewInALongChat() {
        open("oddfile||oddfile||oddfile||longfile", levels: ["files": "always"])
        let card = app.descendants(matching: .any).matching(identifier: "tool-writing").firstMatch
        let composer = app.textFields["Chat with Tsunami"]
        // The three short files come first, each with a card of its own that is gone at once; the long one is the one to watch.
        // Waiting for the first card only would see it go, and the loop below would not run at all.
        let written = app.buttons.matching(identifier: "Wrote odd.md")
        let three = NSPredicate(format: "count >= 3")
        expectation(for: three, evaluatedWith: written)
        waitForExpectations(timeout: 90)
        XCTAssertTrue(card.waitForExistence(timeout: 90))
        var checked = 0
        for _ in 0..<12 where card.exists {
            usleep(500_000)
            guard card.exists else { break }
            XCTAssertLessThanOrEqual(card.frame.maxY, composer.frame.minY + 1, "what is being written (\(card.frame)) is under the composer (\(composer.frame))")
            checked += 1
        }
        XCTAssertGreaterThan(checked, 2, "it was written too fast to be watched")
        try? app.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: "/tmp/steps-long-chat.png"))
    }

    /// A yes is for the file that was named. If the call ends up with another name, that one is asked about.
    func testAYesToOneNameIsNoneToAnother() {
        open("twonames")
        XCTAssertTrue(text(containing: "Save first.md?").waitForExistence(timeout: 20))
        app.buttons["Allow once"].tap()
        XCTAssertTrue(text(containing: "Save second.md?").waitForExistence(timeout: 20), "another file was written than the one allowed")
        app.buttons["No"].tap()
        XCTAssertTrue(app.buttons["Didn’t save second.md"].waitForExistence(timeout: 20))
        XCTAssertFalse(app.buttons["Wrote second.md"].exists)
        XCTAssertFalse(app.buttons["Wrote first.md"].exists)
    }

    /// What is there of a call is shown while it is written, but half a call must not be run.
    func testHalfACallIsNotRun() {
        open("halfcall", levels: ["files": "always"])
        // Its card stays, with what there is of the text.
        XCTAssertTrue(app.staticTexts["Not saved"].waitForExistence(timeout: 20))
        XCTAssertFalse(app.buttons["Wrote half.md"].exists)
    }

    func testNeverMeansTheToolIsNotOffered() {
        open("run: 6 * 7", levels: ["run_javascript": "never"])
        XCTAssertTrue(app.buttons["Didn’t run the code"].waitForExistence(timeout: 20))
        XCTAssertFalse(app.buttons["Allow once"].exists)
    }

    func testLevelsAreChosen() {
        open("Hello")
        app.terminate()
        app.launchArguments = []
        app.launchEnvironment = ["TSUNAMI_SCREEN": "toolLevels"]
        app.launchOnPort()
        XCTAssertTrue(app.staticTexts["Run code"].waitForExistence(timeout: 10))
        XCTAssertEqual(app.buttons.matching(identifier: "Ask").count, 4)
    }
}
