import XCTest

/// Turns Low Power Mode off in Settings before a recording, as the phone's owner asked for, and touches nothing else there.
/// (It makes loads and replies two to three times slower, and the battery in the video yellow.)
final class LowPowerModeTests: XCTestCase {
    func testTurnLowPowerModeOff() throws {
        continueAfterFailure = false
        guard ProcessInfo.processInfo.isLowPowerModeEnabled else { print("LOWPOWER already off"); return }
        let settings = XCUIApplication(bundleIdentifier: "com.apple.Preferences")
        // (iOS refuses links into Settings' pages from a test. Settings can take long to answer while a model holds the memory.)
        XCUIApplication().terminate()
        settings.terminate()
        settings.launch()
        XCTAssertTrue(settings.wait(for: .runningForeground, timeout: 60), "Settings did not open")
        Thread.sleep(forTimeInterval: 4)
        func row(_ name: String) -> XCUIElement {
            settings.descendants(matching: .any).matching(NSPredicate(format: "label == %@ OR identifier ENDSWITH[c] %@", name,
                ".settings." + name.lowercased())).firstMatch
        }
        func open(_ name: String) -> Bool {
            for _ in 0..<10 {
                if row(name).exists, row(name).isHittable { row(name).tap(); return true }
                // Half a screen at a time, so that no row is passed by.
                settings.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.75)).press(forDuration: 0.05,
                    thenDragTo: settings.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35)), withVelocity: .slow, thenHoldForDuration: 0.2)
            }
            return false
        }
        let toggle = settings.switches["Low Power Mode"].firstMatch
        if !toggle.waitForExistence(timeout: 5), !row("Power Mode").exists {
            // Settings opens where it was left: back to its first page.
            for _ in 0..<6 where !row("General").exists {
                let back = settings.navigationBars.buttons.firstMatch
                guard back.exists, back.isHittable else { break }
                back.tap()
                Thread.sleep(forTimeInterval: 1)
            }
            print("LOWPOWER first page: \(row("General").exists), page \"\(settings.navigationBars.firstMatch.identifier)\"")
            XCTAssertTrue(open("Battery"), "no Battery row in Settings")
        }
        if !toggle.waitForExistence(timeout: 5) { XCTAssertTrue(open("Power Mode"), "neither the switch nor a Power Mode row") }
        XCTAssertTrue(toggle.waitForExistence(timeout: 5), "no Low Power Mode switch")
        if toggle.value as? String == "1" {
            // The row is one element; its switch is at the right end.
            toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.93, dy: 0.5)).tap()
        }
        let off = expectation(for: NSPredicate { _, _ in !ProcessInfo.processInfo.isLowPowerModeEnabled }, evaluatedWith: nil)
        wait(for: [off], timeout: 10)
        print("LOWPOWER turned off")
        settings.terminate()
    }
}
