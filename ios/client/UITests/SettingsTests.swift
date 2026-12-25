import XCTest

/// Tsunami's page in the iOS Settings app, which names the libraries inside and their licenses.
final class SettingsTests: XCTestCase {
    func testAcknowledgmentsOpenAndScroll() {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchOnPort() // Settings lists an app once it has run.
        let name = app.label // Tsunami, or Tsunami Dev for the personal build.
        let settings = XCUIApplication(bundleIdentifier: "com.apple.Preferences")
        settings.terminate()
        settings.launch()
        let text = { (label: String) in settings.staticTexts[label].firstMatch }
        // iOS 18 and later keep the apps on a page of their own.
        find(text("Apps"), in: settings)
        text("Apps").tap()
        find(text(name), in: settings)
        text(name).tap()
        XCTAssertTrue(text("Acknowledgments").waitForExistence(timeout: 5))
        text("Acknowledgments").tap()
        // One row a library, Magnitude's among them, and each opens its license.
        let magnitude = settings.staticTexts.containing(NSPredicate(format: "label BEGINSWITH 'Magnitude'")).firstMatch
        XCTAssertTrue(magnitude.waitForExistence(timeout: 5))
        settings.swipeUp(velocity: .fast)
        settings.swipeDown(velocity: .fast)
        XCTAssertTrue(magnitude.waitForExistence(timeout: 3))
        magnitude.tap()
        let license = settings.staticTexts.containing(NSPredicate(format: "label CONTAINS 'Apache License'")).firstMatch
        XCTAssertTrue(license.waitForExistence(timeout: 5))
        settings.swipeUp()
    }

    func testMobileDataSwitchIsOffAndFlips() {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchOnPort()
        let name = app.label
        let settings = XCUIApplication(bundleIdentifier: "com.apple.Preferences")
        settings.terminate()
        settings.launch()
        find(settings.staticTexts["Apps"].firstMatch, in: settings)
        settings.staticTexts["Apps"].firstMatch.tap()
        find(settings.staticTexts[name].firstMatch, in: settings)
        settings.staticTexts[name].firstMatch.tap()
        let mobile = settings.switches["Download over mobile data"]
        XCTAssertTrue(mobile.waitForExistence(timeout: 5), "no switch")
        XCTAssertEqual(mobile.value as? String, "0", "on by default")
        // The knob is at the right of the row.
        let knob = { mobile.coordinate(withNormalizedOffset: CGVector(dx: 0.93, dy: 0.5)) }
        func becomes(_ value: String) -> Bool {
            let done = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value == %@", value), object: mobile)
            return XCTWaiter().wait(for: [done], timeout: 3) == .completed
        }
        knob().tap()
        XCTAssertTrue(becomes("1"), "did not turn on")
        knob().tap()
        XCTAssertTrue(becomes("0"), "did not turn off")
    }

    private func find(_ row: XCUIElement, in settings: XCUIApplication) {
        for _ in 0..<12 where !(row.exists && row.isHittable) { settings.swipeUp() }
        XCTAssertTrue(row.waitForExistence(timeout: 3), "not in Settings")
    }
}
