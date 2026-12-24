import XCTest

/// The text or code of a tool's call as the model writes it: a row like Reasoning, the text streaming in under it in an area that
/// wraps, scrolls and follows the end; then the folded row that opens to the whole text, with the file under it. Against
/// dev/sim/engine.py, which sends a call in pieces of a few characters.
final class WritingCardTests: XCTestCase {
    private var app: XCUIApplication!

    private func open(_ message: String, levels: [String: String] = ["files": "always", "run_javascript": "always"]) {
        continueAfterFailure = false
        app = XCUIApplication()
        for tool in ["web_search", "web_fetch", "run_javascript", "files"] {
            let usual = tool.hasPrefix("web") ? "always" : "ask"
            app.launchArguments += ["-tsunami_tool_\(tool)", levels[tool] ?? usual]
        }
        app.launchEnvironment["TSUNAMI_SEND"] = message
        // The fixes to leave out, to see these tests fail (the runner's own variable, passed on).
        if let unfix = ProcessInfo.processInfo.environment["TSUNAMI_UNFIX"] { app.launchEnvironment["TSUNAMI_UNFIX"] = unfix }
        app.launchOnPort()
    }

    /// The row of the call being written ("Writing long-notes.md").
    private var row: XCUIElement { app.descendants(matching: .any).matching(identifier: "tool-writing").firstMatch }
    /// The area with its text.
    private var area: XCUIElement { app.descendants(matching: .any).matching(identifier: "tool-text").firstMatch }
    private var text: String { area.exists ? area.label : "" }

    /// What the area says of itself: follow, atEnd, top, logical, visual, width, height.
    private func state(_ key: String) -> Int? {
        guard area.exists, let value = area.value as? String else { return nil }
        for part in value.split(separator: " ") where part.hasPrefix(key + "=") {
            let raw = part.dropFirst(key.count + 1)
            if raw == "true" { return 1 }
            if raw == "false" { return 0 }
            return Int(raw.split(separator: "/").first ?? "")
        }
        return nil
    }

    private func lastLineNumber(_ text: String) -> Int? {
        text.components(separatedBy: "\n").compactMap { line -> Int? in
            guard line.hasPrefix("Line "), let colon = line.firstIndex(of: ":") else { return nil }
            return Int(line[line.index(line.startIndex, offsetBy: 5)..<colon])
        }.last
    }

    func testTextStreamsInBeforeTheCallIsWhole() {
        open("Please longfile now")
        XCTAssertTrue(area.waitForExistence(timeout: 30), "the text of the file being written")
        var samples: [Int] = []
        var texts: [String] = []
        for _ in 0..<12 {
            usleep(500_000)
            guard area.exists else { break }
            texts.append(text)
            if let n = lastLineNumber(text) { samples.append(n) }
        }
        XCTAssertGreaterThanOrEqual(samples.count, 4, "read while it was written: \(texts)")
        XCTAssertEqual(samples, samples.sorted(), "the text only grows")
        XCTAssertGreaterThan((samples.last ?? 0) - (samples.first ?? 0), 3, "it grew while the call was written: \(samples)")
        XCTAssertFalse(app.buttons["Wrote long-notes.md"].exists, "the call is not over yet")
        // A cut escape is never shown as text.
        for t in texts { XCTAssertFalse(t.contains("\\u") || t.contains("\\\""), t) }
        XCTAssertTrue(row.label.contains("Writing"), "the row says what it is doing: \(row.label)")
    }

    func testALongLineIsWrappedAndWholeOnScreen() {
        open("Please wrapfile now")
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        // Until the long line is in (line 3 begins).
        let predicate = NSPredicate { _, _ in (self.state("logical") ?? 0) >= 4 }
        wait(for: [expectation(for: predicate, evaluatedWith: nil)], timeout: 40)
        let logical = state("logical") ?? 0, visual = state("visual") ?? 0
        XCTAssertGreaterThan(visual, logical + 2, "the long line is wrapped over several lines (visual \(visual), logical \(logical))")
        // Nothing is cut at the right edge: the text is as wide as the area, never wider.
        let value = (area.value as? String) ?? ""
        let width = value.components(separatedBy: "width=").last?.components(separatedBy: " ").first ?? ""
        let parts = width.split(separator: "/").compactMap { Int($0) }
        XCTAssertEqual(parts.count, 2, value)
        if parts.count == 2 { XCTAssertLessThanOrEqual(parts[0], parts[1] + 1, "the text is not wider than its area: \(value)") }
    }

    func testTheAreaFollowsTheEnd() {
        open("Please longfile now")
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        // Once the text is longer than the area, the area shows its end.
        let tall = NSPredicate { _, _ in (self.state("logical") ?? 0) >= 18 }
        wait(for: [expectation(for: tall, evaluatedWith: nil)], timeout: 40)
        var seen: [Int] = []
        for _ in 0..<6 {
            usleep(700_000)
            XCTAssertEqual(state("follow"), 1, "following")
            XCTAssertEqual(state("atEnd"), 1, "at the end of what is written")
            if let n = lastLineNumber(text) { seen.append(n) }
        }
        XCTAssertGreaterThan((seen.last ?? 0), (seen.first ?? 0), "and the end moves on: \(seen)")
    }

    func testScrollingUpStaysAndBackAtTheEndFollowsAgain() {
        open("Please longfile now")
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        let tall = NSPredicate { _, _ in (self.state("logical") ?? 0) >= 20 }
        wait(for: [expectation(for: tall, evaluatedWith: nil)], timeout: 40)
        let rowY = row.frame.minY
        area.swipeDown()
        usleep(600_000)
        XCTAssertEqual(state("follow"), 0, "scrolled up: it does not follow")
        let top = state("top") ?? -1
        XCTAssertEqual(row.frame.minY, rowY, accuracy: 2, "the chat did not move while the area scrolled")
        sleep(3)
        XCTAssertEqual(state("top"), top, "it stays where the person left it while the text comes")
        XCTAssertEqual(state("atEnd"), 0)
        // Back at the end: it follows again.
        for _ in 0..<14 where state("atEnd") != 1 { area.swipeUp(velocity: .fast); usleep(300_000) }
        XCTAssertEqual(state("atEnd"), 1, "back at the end")
        XCTAssertEqual(state("follow"), 1, "and following again")
        let before = lastLineNumber(text) ?? 0
        sleep(2)
        XCTAssertGreaterThan(lastLineNumber(text) ?? 0, before, "the end moves on again")
    }

    func testTheBeginningCanBeReachedWhileItStreams() {
        open("Please longfile now")
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        let tall = NSPredicate { _, _ in (self.state("logical") ?? 0) >= 20 }
        wait(for: [expectation(for: tall, evaluatedWith: nil)], timeout: 40)
        for _ in 0..<14 where state("top") != 0 { area.swipeDown(velocity: .fast); usleep(300_000) }
        XCTAssertEqual(state("top"), 0, "the first line of the file can be reached while it is written")
        XCTAssertFalse(app.buttons["Wrote long-notes.md"].exists, "and the call was still being written")
    }

    /// Nothing touched, in a chat that is longer than the screen: what is being written is in view, above the composer.
    func testTheAreaIsInViewAboveTheComposerWhileItIsWritten() {
        open("Please seedfile now||Please seedfile now||Please seedfile now||Please longfile now")
        let tall = NSPredicate { _, _ in (self.state("logical") ?? 0) >= 15 }
        wait(for: [expectation(for: tall, evaluatedWith: nil)], timeout: 90)
        let composer = app.textFields["Chat with Tsunami"]
        XCTAssertTrue(composer.exists)
        try? app.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: "/tmp/area-above-composer.png"))
        for _ in 0..<4 {
            sleep(2)
            XCTAssertLessThanOrEqual(area.frame.maxY, composer.frame.minY + 1, "the area (\(area.frame)) is above the composer (\(composer.frame))")
        }
        XCTAssertTrue(row.frame.minY >= 0 && row.frame.maxY < composer.frame.minY, "and so is its row (\(row.frame))")
    }

    func testADragBeyondTheTopOfTheAreaScrollsTheChat() {
        // A chat with more in it than fits, or there is nothing for it to scroll.
        open("Please seedfile now||Please seedfile now||Please seedfile now||Please slowfile now")
        // (The seeds' own areas come and go in a second: nothing is read of the area until the last message is there.)
        XCTAssertTrue(app.staticTexts["Please slowfile now"].waitForExistence(timeout: 120))
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        let tall = NSPredicate { _, _ in (self.state("logical") ?? 0) >= 20 }
        wait(for: [expectation(for: tall, evaluatedWith: nil)], timeout: 120)
        // The area has to be in view, above the composer, for a finger to be on it: bring it up with a drag on the chat above it.
        for _ in 0..<8 where area.frame.maxY > 800 { app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.3)).press(forDuration: 0.05, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.1))); usleep(400_000) }
        XCTAssertLessThan(area.frame.maxY, 800, "the area is above the composer (area \(area.frame))")
        var trail = ""
        let started = Date()
        for i in 0..<14 where state("top") != 0 {
            guard area.exists else { trail += "the area is gone at swipe \(i) after \(Int(Date().timeIntervalSince(started))) s; "; break }
            let before = (area.frame.minY, row.frame.minY, state("top") ?? -1)
            area.swipeDown(velocity: .fast); usleep(300_000)
            trail += "area y \(Int(before.0)) row y \(Int(before.1)) top \(before.2) -> area y \(Int(area.frame.minY)) row y \(Int(row.frame.minY)) top \(state("top") ?? -1); "
        }
        XCTAssertEqual(state("top"), 0, "at the first line: \(trail)")
        let rowY = row.frame.minY
        // A drag further up is no use to the area: the chat takes it.
        area.swipeDown(velocity: .fast)
        usleep(800_000)
        XCTAssertNotEqual(row.frame.minY, rowY, "the chat scrolled")
        XCTAssertEqual(state("top"), 0, "and the area stayed at its first line")
    }

    func testAnEditShowsWhatIsRemovedAndWhatIsNew() {
        // The file is there first (an edit is made to a file that exists).
        open("Please seedfile now||Please editfile now")
        let both = NSPredicate { _, _ in self.text.contains("− old line 1") && self.text.contains("+ new line") }
        wait(for: [expectation(for: both, evaluatedWith: nil)], timeout: 60)
        XCTAssertTrue(row.label.contains("Editing"), "the row says: \(row.label)")
        // What is removed ends without a line break, and what is new begins a line of its own (never "− old line 5+ new").
        XCTAssertTrue(text.contains("old line 5\n+ new line 1"), text)
        XCTAssertFalse(text.contains("old line 5+"), text)
        XCTAssertTrue(app.buttons["Edited long-notes.md"].waitForExistence(timeout: 60), "the buttons say: \(app.buttons.allElementsBoundByIndex.map(\.label))")
        XCTAssertEqual(app.descendants(matching: .any).matching(identifier: "file-card").count, 1, "no second file")
    }

    /// The same with the new text before the old.
    func testAnEditWithTheNewTextFirstStillKeepsTheLinesApart() {
        open("Please seedfile now||Please editfile2 now")
        let both = NSPredicate { _, _ in self.text.contains("+ new line 30") && self.text.contains("− old line 1") }
        wait(for: [expectation(for: both, evaluatedWith: nil)], timeout: 60)
        XCTAssertTrue(text.contains("\n− old line 1"), "the removed text begins a line of its own: \(text)")
        XCTAssertFalse(text.contains("caf\u{e9}− "), text)
    }

    func testCodeIsShownAsItIsWritten() {
        open("run: " + (1...40).map { "let total\($0) = \($0) // a line of code" }.joined(separator: "\n"))
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        XCTAssertTrue(row.label.contains("Writing code"))
        let predicate = NSPredicate { _, _ in self.text.contains("let total") }
        wait(for: [expectation(for: predicate, evaluatedWith: nil)], timeout: 20)
    }

    func testFinishedTheRowFoldsAndOpensToTheWholeTextWithTheFileUnderIt() {
        open("Please longfile now")
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        let done = app.buttons["Wrote long-notes.md"]
        XCTAssertTrue(done.waitForExistence(timeout: 60))
        XCTAssertFalse(row.exists, "the writing row gives way to the finished one")
        let file = app.descendants(matching: .any).matching(identifier: "file-card").firstMatch
        XCTAssertTrue(file.waitForExistence(timeout: 10), "the file under it")
        XCTAssertTrue(file.staticTexts["long-notes.md"].exists)
        XCTAssertTrue(file.staticTexts.containing(NSPredicate(format: "label MATCHES '70 lines, .*KB'")).firstMatch.waitForExistence(timeout: 5), "with its lines and its size")
        done.tap()
        XCTAssertTrue(area.waitForExistence(timeout: 5), "the folded row opens to the text")
        XCTAssertEqual(state("top"), 0, "from its start")
        XCTAssertEqual(state("logical"), 70, "all of it")
    }

    func testTheFileOpensInAPageWithCopyAndShare() {
        open("Please longfile now")
        let file = app.descendants(matching: .any).matching(identifier: "file-card").firstMatch
        XCTAssertTrue(file.waitForExistence(timeout: 90))
        file.tap()
        let page = app.descendants(matching: .any).matching(identifier: "file-page").firstMatch
        XCTAssertTrue(page.waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["Copy"].exists)
        XCTAssertTrue(app.buttons["Share"].waitForExistence(timeout: 5), "the system's share sheet")
        // (The page's own identifier covers what is in it; its text is the text views.)
        let body = app.textViews.matching(NSPredicate(format: "label BEGINSWITH 'Line 1:'")).firstMatch
        XCTAssertTrue(body.waitForExistence(timeout: 5))
        app.buttons["Back"].tap()
        XCTAssertTrue(file.waitForExistence(timeout: 5))
    }

    func testWhatFollowsTheFileIsBelowItInTheOrderThingsHappened() {
        open("Please longfile now")
        let file = app.descendants(matching: .any).matching(identifier: "file-card").firstMatch
        XCTAssertTrue(file.waitForExistence(timeout: 90))
        let reasoning = app.buttons.matching(identifier: "Reasoning").allElementsBoundByIndex
        let answer = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'About $502,800'")).firstMatch
        XCTAssertTrue(answer.waitForExistence(timeout: 30))
        // The second "Reasoning" is below the file; the answer is below that.
        let below = app.buttons.matching(NSPredicate(format: "label == 'Reasoning'")).allElementsBoundByIndex.filter { $0.frame.minY > file.frame.maxY }
        XCTAssertEqual(below.count, 1, "the thinking after the file is below it (\(reasoning.count) in all)")
        XCTAssertGreaterThan(answer.frame.minY, file.frame.maxY)
    }

    /// With the question asked first, as for a file: the row is there for the name, and the text after Allow once.
    func testAFileIsAskedAboutBeforeItsTextComes() {
        open("Please longfile now", levels: [:])
        let allow = app.buttons["Allow once"]
        XCTAssertTrue(allow.waitForExistence(timeout: 60), "the question")
        XCTAssertFalse(area.exists, "the text is not there while the question stands")
        allow.tap()
        XCTAssertTrue(area.waitForExistence(timeout: 30), "and it comes after Allow once")
        XCTAssertTrue(app.buttons["Wrote long-notes.md"].waitForExistence(timeout: 60))
    }

    /// Code asks when it is whole: the row, then the question in its place.
    func testCodeIsAskedAboutWhenItIsWhole() {
        open("run: let a = 1\nlet b = 2\na + b", levels: [:])
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 30))
        XCTAssertFalse(row.exists, "the question is where the row was")
    }

    /// With the very pieces the real parser sent, and four seconds between the name and the text: the row is there as soon
    /// as the call is a write, with its name, before any text.
    func testTheRowIsThereAsSoonAsTheCallIsAWriteBeforeAnyText() {
        open("Please save a realfile now")
        XCTAssertTrue(row.waitForExistence(timeout: 30), "the row of the file being written")
        XCTAssertTrue(row.label.hasPrefix("Writing"), row.label)
        XCTAssertTrue(area.exists)
        XCTAssertTrue(text.isEmpty || !text.contains("Line "), "no text yet: \(text)")
        XCTAssertFalse(app.buttons["Saving a file"].exists)
        let grown = NSPredicate { _, _ in self.text.contains("Line ") }
        wait(for: [expectation(for: grown, evaluatedWith: nil)], timeout: 30)
    }

    /// A call with the names a model may use instead of the tool's own, and no action, is saved as it was shown.
    func testACallWithOtherNamesAndNoActionIsSaved() {
        open("Please oddfile now")
        let row = app.buttons["Wrote odd.md"]
        XCTAssertTrue(row.waitForExistence(timeout: 30))
        row.tap()
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'Saved odd.md.'")).firstMatch.waitForExistence(timeout: 5), "the tool saved it, and did not answer that there is no such action")
        XCTAssertFalse(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'no such action'")).firstMatch.exists)
    }

    /// Stopped inside the call: the text written so far stays under its row, with a quiet line that nothing was saved, also after a relaunch.
    func testACutCallKeepsItsTextAndSaysItWasNotSaved() {
        open("Please longfile now")
        XCTAssertTrue(area.waitForExistence(timeout: 30))
        let some = NSPredicate { _, _ in (self.lastLineNumber(self.text) ?? 0) >= 4 }
        wait(for: [expectation(for: some, evaluatedWith: nil)], timeout: 30)
        app.buttons["Stop"].tap()
        XCTAssertTrue(app.staticTexts["Not saved"].waitForExistence(timeout: 10), "a quiet line says that the file was not saved")
        // A call that is no longer running is not "Writing": its row says that it did not finish, and its area is folded.
        XCTAssertTrue(app.buttons["Didn’t finish long-notes.md"].waitForExistence(timeout: 5), "the row says that it did not finish")
        XCTAssertFalse(app.buttons["Writing long-notes.md"].exists, "and no longer says Writing")
        XCTAssertFalse(area.exists, "the area is folded, as on any finished row")
        app.buttons["Didn’t finish long-notes.md"].tap()
        XCTAssertTrue(area.waitForExistence(timeout: 5), "a tap on the row opens the text that was written")
        app.terminate()
        app.launchEnvironment["TSUNAMI_SEND"] = nil
        app.launchArguments += ["-tsunami_load_deaths", "0"]
        app.launchOnPort()
        if !app.buttons["Didn’t finish long-notes.md"].waitForExistence(timeout: 6) {
            app.buttons["Chats"].tap()
            let chat = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'longfile'")).firstMatch
            XCTAssertTrue(chat.waitForExistence(timeout: 5), "the chat is in the sidebar")
            chat.tap()
        }
        XCTAssertTrue(app.buttons["Didn’t finish long-notes.md"].waitForExistence(timeout: 10), "the row is there after a relaunch, folded")
        app.buttons["Didn’t finish long-notes.md"].tap()
        XCTAssertTrue(area.waitForExistence(timeout: 10), "the text is there after a relaunch")
        XCTAssertTrue(app.staticTexts["Not saved"].exists)
    }

    /// What one update of the area costs the main thread (measured in the app: debug builds only), at 1K, 10K and 40K characters.
    func testAnUpdateOfTheAreaCostsLittleAtFortyThousandCharacters() throws {
        try? FileManager.default.removeItem(atPath: "/tmp/tsunami-area-bench.txt")
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_MEASURE_AREA"] = "1"
        app.launchOnPort()
        var result = ""
        for _ in 0..<60 {
            sleep(1)
            if let text = try? String(contentsOfFile: "/tmp/tsunami-area-bench.txt", encoding: .utf8) { result = text; break }
        }
        print("AREA-BENCH\n" + result)
        XCTAssertFalse(result.isEmpty, "the measurement ran")
        // At 120 frames a second a frame is 8 ms: an update must be a small part of that, at any length.
        for line in result.components(separatedBy: "\n") where line.contains("K characters") {
            let apply = line.components(separatedBy: "apply avg ").last?.components(separatedBy: ",").first.flatMap(Double.init) ?? 99
            XCTAssertLessThan(apply, 3.0, line)
        }
    }
}
