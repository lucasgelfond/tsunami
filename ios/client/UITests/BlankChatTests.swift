import XCTest

/// With the software keyboard up, the area above the message box has its end in view: not black, whatever its height
/// (a message box of three lines) and whatever is written in it (a long reasoning, then a tool's question).
extension ChatModelTests {
    private static let twice: [[String: Any]] = [[
        "title": "Two exchanges", "model": ChatModelTests.qwen,
        "messages": [["user", "Tell me about tea"], ["assistant", ChatModelTests.long("tea") + "It is tea."], ["user", "Tell me about salt"], ["assistant", ChatModelTests.long("salt") + "It is salt."]],
    ]]

    /// An answer of many lines, as the real ones are: the two together are taller than the screen.
    fileprivate static func long(_ about: String) -> String {
        (1...14).map { "Line \($0) of what there is to say about \(about), which goes on for a while." }.joined(separator: "\n\n") + "\n\n"
    }

    private func onScreen(_ element: XCUIElement) -> Bool {
        element.exists && element.isHittable && app.windows.firstMatch.frame.contains(element.frame)
            && element.frame.maxY <= input.frame.minY + 1
    }

    private func softKeyboard() {
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        input.tap()
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 5), "no software keyboard (is the hardware keyboard connected?)")
    }

    func testTheLastAnswerStaysInViewWhileAThreeLineMessageIsTyped() throws {
        open(chats: Self.twice)
        let answer = app.staticTexts["It is salt."].firstMatch
        XCTAssertTrue(answer.waitForExistence(timeout: 10))
        softKeyboard()
        Thread.sleep(forTimeInterval: 1)
        XCTAssertTrue(onScreen(answer), "the last answer is not in view with the keyboard up \(answer.frame) \(input.frame) exists \(answer.exists) hit \(answer.isHittable) \(app.windows.firstMatch.frame)")
        input.typeText("This message is typed over several lines so that the message box grows, and it goes on and on with more words until it is three lines tall at least, for sure.")
        XCTAssertGreaterThan(input.frame.height, 80, "the message box did not grow")
        Thread.sleep(forTimeInterval: 1)
        XCTAssertTrue(app.keyboards.firstMatch.exists)
        XCTAssertTrue(onScreen(answer), "the last answer left the screen while a long message was typed")
    }

    func testAnAskCardAfterALongReasoningIsInViewWithTheKeyboardUp() throws {
        open(chats: Self.twice, speed: 60)
        softKeyboard()
        input.typeText("longthought please")
        app.buttons["Send"].tap()
        XCTAssertTrue(app.keyboards.firstMatch.exists)
        let allow = app.buttons["Allow once"]
        XCTAssertTrue(allow.waitForExistence(timeout: 60), "no Ask card in the chat")
        Thread.sleep(forTimeInterval: 1)
        XCTAssertTrue(onScreen(allow), "the Ask card is not in view with the keyboard up")
    }

    /// A finger pulls the chat down to put the keyboard away while a reply is written: the visible height changes with
    /// every frame of it. The list was scrolled back to its end each time, against the finger, and the app hung for good.
    func testPuttingTheKeyboardAwayByHandDuringAReplyDoesNotHangTheApp() throws {
        open(chats: Self.twice, speed: 60)
        softKeyboard()
        input.typeText("longthought please")
        app.buttons["Send"].tap()
        let window = app.windows.firstMatch
        func pull(_ from: CGFloat, _ to: CGFloat) {
            window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: from))
                .press(forDuration: 0.05, thenDragTo: window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: to)), withVelocity: .slow, thenHoldForDuration: 0.2)
        }
        for _ in 0..<3 {
            pull(0.3, 0.97)
            let began = Date()
            XCTAssertTrue(app.keyboards.firstMatch.waitForNonExistence(timeout: 10), "the keyboard did not go")
            input.tap()
            XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 10), "the app does not answer a tap")
            XCTAssertLessThan(Date().timeIntervalSince(began), 20, "the app hung")
        }
        pull(0.3, 0.97)
        // Pulled away from the end, the list stays there; the person goes back down, and the question is there.
        for _ in 0..<12 where !app.buttons["Allow once"].exists { pull(0.7, 0.25) }
        XCTAssertTrue(app.buttons["Allow once"].waitForExistence(timeout: 60), "no Ask card in the chat")
    }

    /// The list measures every row it has, so it must not have all of a very long chat: 100 questions with long answers.
    func testAVeryLongChatOpensAndAnswersQuickly() throws {
        let messages = (1...100).flatMap { [["user", "Question \($0)"], ["assistant", Self.long("part \($0)") + "End of answer \($0)."]] }
        open(chats: [["title": "Very long", "model": ChatModelTests.qwen, "messages": messages]])
        var began = Date()
        let last = app.staticTexts["End of answer 100."].firstMatch
        XCTAssertTrue(last.waitForExistence(timeout: 60))
        let opened = Date().timeIntervalSince(began)
        softKeyboard()
        began = Date()
        input.typeText("hello")
        let typed = Date().timeIntervalSince(began)
        began = Date()
        app.buttons["Send"].tap()
        XCTAssertTrue(app.buttons["Stop"].waitForExistence(timeout: 20))
        let sent = Date().timeIntervalSince(began)
        print(String(format: "LONGCHAT opened %.1f s after launch, 5 letters typed in %.1f s, reply running %.1f s after Send", opened, typed, sent))
        XCTAssertLessThan(opened, 8); XCTAssertLessThan(typed, 4); XCTAssertLessThan(sent, 6)
    }

    /// Scrolling up in a long chat goes on past the messages it opened with, to the very first, and what is read stays in place.
    func testScrollingUpInALongChatReachesItsFirstMessage() throws {
        let messages = (1...40).flatMap { [["user", "Question \($0)"], ["assistant", "Answer \($0) begins.\n\nIt has a second paragraph.\n\nAnswer \($0) ends."]] }
        open(chats: [["title": "Long", "model": ChatModelTests.qwen, "messages": messages]])
        XCTAssertTrue(app.staticTexts["Answer 40 ends."].firstMatch.waitForExistence(timeout: 20))
        XCTAssertFalse(app.staticTexts["Question 1"].exists, "the whole chat is laid out")
        func seen() -> [Int] {
            (1...40).filter { let row = app.staticTexts["Question \($0)"].firstMatch; return row.exists && app.windows.firstMatch.frame.intersects(row.frame) }
        }
        var lowest = 40
        for _ in 0..<40 where lowest > 1 {
            app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.25))
                .press(forDuration: 0.05, thenDragTo: app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.7)), withVelocity: .default, thenHoldForDuration: 0.1)
            Thread.sleep(forTimeInterval: 0.4)
            guard let top = seen().min() else { XCTFail("no message on the screen, after \(lowest)"); return }
            XCTAssertLessThanOrEqual(top, lowest, "the list jumped back down")
            XCTAssertGreaterThanOrEqual(top, lowest - 6, "the list jumped from \(lowest) to \(top)")
            lowest = top
        }
        XCTAssertEqual(lowest, 1, "the first message was not reached")
    }
}
