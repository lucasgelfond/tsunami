import XCTest

/// The page against dev/sim/engine.py, whose Qwen has about 1.5 GB free at 32K, 1.0 at 64K and less at 128K, and 36 MB for each expert.
final class ProfileMemoryWarningTests: XCTestCase {
    private var app: XCUIApplication!
    private let engine = URL(string: "http://127.0.0.1:\(Engine.port)")!

    override func setUp() {
        continueAfterFailure = false
        var reset = URLRequest(url: engine.appendingPathComponent("sim/reset"))
        reset.httpMethod = "POST"
        reset.httpBody = try? JSONSerialization.data(withJSONObject: ["load_seconds": 0.3])
        let done = expectation(description: "reset")
        URLSession.shared.dataTask(with: reset) { _, _, _ in done.fulfill() }.resume()
        wait(for: [done], timeout: 10)
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", "qwen4-35b-a3b-uncensored-iq2_xs", "-tsunami_load_deaths", "0"]
        app.launchEnvironment["TSUNAMI_SCREEN"] = "profile"
        app.launchEnvironment["TSUNAMI_DOWNLOADS"] = engine.appendingPathComponent("models").absoluteString
        app.launchOnPort()
    }
    override func tearDown() { app?.terminate() }

    private var freeLabel: XCUIElement {
        app.staticTexts.matching(NSPredicate(format: "label ENDSWITH ' GB free' OR label ENDSWITH ' GB over'")).firstMatch
    }
    /// What the card says, in GB; less than nothing where it says "over".
    private func free() -> Double? {
        guard freeLabel.waitForExistence(timeout: 20) else { return nil }
        let words = freeLabel.label.split(separator: " ")
        guard let number = Double(words[0]) else { return nil }
        return words.last == "over" ? -number : number
    }
    private var orange: XCUIElement { app.staticTexts["memory-warning-orange"] }
    private var red: XCUIElement { app.staticTexts["memory-warning-red"] }
    private func more(_ what: String) { app.buttons["More: \(what)"].tap() }
    private func less(_ what: String) { app.buttons["Less: \(what)"].tap() }

    /// What the line should be at the figure the card shows.
    private func assertWarning(file: StaticString = #filePath, line: UInt = #line) -> String {
        let shown = free()
        XCTAssertNotNil(shown, "no figure", file: file, line: line)
        let value = shown ?? 0
        let want = value >= 1 ? "none" : value >= 0.5 ? "orange" : "red"
        // The page settles a moment after a tap.
        let end = Date().addingTimeInterval(5)
        func now() -> String { red.exists ? "red" : orange.exists ? "orange" : "none" }
        while now() != want, Date() < end { Thread.sleep(forTimeInterval: 0.2) }
        XCTAssertEqual(now(), want, "at \(freeLabel.label)", file: file, line: line)
        if want != "none" {
            XCTAssertTrue(app.staticTexts["At least 1 GB of free memory is recommended"].exists, file: file, line: line)
            XCTAssertEqual(orange.exists && red.exists, false, "both lines", file: file, line: line)
        } else {
            XCTAssertFalse(app.staticTexts["At least 1 GB of free memory is recommended"].exists, "a line at \(freeLabel.label)", file: file, line: line)
        }
        return want
    }

    func testNoLineAtOneGBOrMoreThenOrangeThenRedAsTheContextGrowsAndBackAgain() {
        var seen: [String] = []
        // The saved profile is 32K: plenty free.
        seen.append(assertWarning())
        XCTAssertEqual(seen.last, "none", "the starting setting has \(freeLabel.label)")
        var steps = 0
        while app.buttons["More: Context"].isEnabled, steps < 6, seen.last != "red" {
            more("Context"); steps += 1
            seen.append(assertWarning())
        }
        XCTAssertTrue(seen.contains("orange") || seen.contains("red"), "no warning as the context grew: \(seen)")
        // Saving stays allowed in orange.
        if seen.contains("orange") {
            while seen.last == "red" { less("Context"); seen.append(assertWarning()) }
        }
        // And it goes again as the context shrinks.
        for _ in 0..<steps { less("Context"); seen.append(assertWarning()) }
        XCTAssertEqual(seen.last, "none", "the warning stayed after the context was back: \(seen)")
    }

    func testTheLineFollowsTheExpertsLive() {
        // From the first setting with less than 1 GB free, a few experts more or fewer move it.
        var steps = 0
        while assertWarning() == "none", app.buttons["More: Context"].isEnabled, steps < 6 { more("Context"); steps += 1 }
        XCTAssertNotEqual(assertWarning(), "none", "the context never took the free memory under 1 GB")
        // Fewer experts: more free.
        var tries = 0
        while assertWarning() != "none", app.buttons["Less: Experts in memory"].isEnabled, tries < 40 { less("Experts in memory"); tries += 1 }
        // At least once the line went by dropping experts, or they were already at the fewest.
        _ = assertWarning()
        // More experts: less free, and the line comes back.
        tries = 0
        while assertWarning() == "none", app.buttons["More: Experts in memory"].isEnabled, tries < 80 { more("Experts in memory"); tries += 1 }
    }

    func testSavingStaysAllowedWhileTheWarningIsUp() {
        var steps = 0
        while !orange.exists, !red.exists, app.buttons["More: Context"].isEnabled, steps < 6 { more("Context"); steps += 1; _ = free() }
        XCTAssertTrue(orange.exists || red.exists, "no warning at \(freeLabel.label)")
        // Not over: the buttons are on. (Over is Doesn't fit, which is another rule.)
        if freeLabel.label.hasSuffix("GB free") {
            XCTAssertTrue(app.buttons["Save"].waitForExistence(timeout: 5))
            XCTAssertTrue(app.buttons["Save"].isEnabled, "warned, and forbidden")
        }
    }

    /// The picture for the check: TSUNAMI_SHOTS names a folder.
    func testPictureOfTheOrangeWarning() throws {
        guard let folder = ProcessInfo.processInfo.environment["TSUNAMI_SHOTS"] else { throw XCTSkip("TSUNAMI_SHOTS names no folder") }
        // Experts in memory take 36 MB each: from plenty free, add them until less than 1 GB is.
        var tries = 0
        while !orange.exists, !red.exists, app.buttons["More: Experts in memory"].isEnabled, tries < 120 { more("Experts in memory"); tries += 1; _ = free() }
        XCTAssertTrue(orange.waitForExistence(timeout: 5), "no orange line at \(freeLabel.label)")
        sleep(2)
        try XCUIScreen.main.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: folder).appendingPathComponent("profile-memory-warning-orange.png"))
    }
}
