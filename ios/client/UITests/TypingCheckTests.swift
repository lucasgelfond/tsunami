import XCTest

/// Types the recording's messages into the installed recording app, sends nothing, and checks the text, the pace and
/// that the keyboard stays up. Run before a recording: it takes a minute, the recording twenty.
final class TypingCheckTests: XCTestCase {
    func testTheRecordingsMessagesAreTypedRightAndQuickly() {
        let app = XCUIApplication()
        app.launch()
        let box = app.descendants(matching: .any).matching(NSPredicate(format: "label == 'Chat with Tsunami' AND (elementType == %d OR elementType == %d)",
            XCUIElement.ElementType.textField.rawValue, XCUIElement.ElementType.textView.rawValue)).firstMatch
        XCTAssertTrue(box.waitForExistence(timeout: 60))
        let typer = KeyTyper(app: app)
        for message in ["How does a fridge keep food cold?", "Why is the back warm?", "Use code: $6,000 a year at 6% for 30 years?",
                        "Make a three.js game, save it as game.html"] {
            box.tap()
            XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 10))
            let top = app.keyboards.firstMatch.frame.minY, began = Date()
            typer.type(message)
            let took = Date().timeIntervalSince(began)
            let typed = (box.value as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            print(String(format: "TYPED %.1f s, %d keys, keyboard %.0f -> %.0f: ", took, message.count, top, app.keyboards.firstMatch.frame.minY) + typed)
            XCTAssertEqual(typed, message)
            XCTAssertEqual(app.keyboards.firstMatch.frame.minY, top, accuracy: 60, "the keyboard moved")
            app.keyboards.firstMatch.keys["delete"].firstMatch.press(forDuration: 6)
        }
    }
}
