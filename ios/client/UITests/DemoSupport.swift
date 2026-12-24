import UIKit
import XCTest

/// What the demo clips and App Store pictures share. The tests print lines that dev/demo.sh reads:
///   DEMO-PLAN <clip> <step>,<step>,...   the steps the clip must go through, in order
///   DEMO-STEP <clip> <act|wait> <step>   a step begins; `act` is played at 1x, `wait` (model work) sped up
///   DEMO-DONE <clip>                     every step ran
/// Nothing here sleeps for model work: waits end on what the screen shows.
class DemoCase: XCTestCase {
    enum Kind: String { case act, type, wait }

    var app: XCUIApplication!
    private(set) var clip = ""
    private var plan: [String] = []
    private var next = 0
    /// Set by `dev/demo.sh --sim`: the stand-in engine, whose speeds and replies are not real.
    var practice: Bool { env("DEMO_PRACTICE") == "1" }
    private func env(_ key: String) -> String? { ProcessInfo.processInfo.environment[key].flatMap { $0.isEmpty ? nil : $0 } }

    override func setUp() {
        continueAfterFailure = false
        // If iOS asks for something during a run, it is declined, and never accepted: no permission is given and no
        // screen of another app is taken. (Untested on a phone.)
        addUIInterruptionMonitor(withDescription: "system alert") { alert in
            for name in ["Don\u{2019}t Allow", "Don't Allow", "Not Now", "Cancel", "Dismiss", "Close", "OK"] where alert.buttons[name].exists {
                alert.buttons[name].tap()
                return true
            }
            return false
        }
    }

    // MARK: structure

    func launch(_ flavor: String = "1", skipping skip: String? = nil) {
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_DEMO"] = flavor
        // Tool levels, so the Ask card comes for code and files and web search runs without a card.
        for (tool, level) in [("web_search", "always"), ("web_fetch", "always"), ("run_javascript", "ask"), ("files", "ask")] {
            app.launchArguments += ["-tsunami_tool_\(tool)", level]
        }
        if let skip { app.launchEnvironment["TSUNAMI_DEMO_SKIP"] = skip }
        if let port = env("DEMO_PORT") { app.launchEnvironment["TSUNAMI_PORT"] = port }
        if let model = env("DEMO_MODEL") { app.launchEnvironment["TSUNAMI_DEMO_MODEL"] = model }
        app.launch()
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 30), "The app did not come to the front.")
        pause(2)
        baselineBanners = countBanners()
    }

    func begin(_ name: String, plan steps: [String]) {
        clip = name
        plan = steps
        next = 0
        print("DEMO-PLAN \(name) \(steps.joined(separator: ","))")
        fflush(stdout)
    }

    /// Every step has a deadline so a run always ends: a minute and a half for tapping and typing, 50 minutes for
    /// model work (a download), unless the step says otherwise.
    private var stepDeadline = Date.distantFuture

    func step(_ name: String, _ kind: Kind = .act, deadline: TimeInterval? = nil) {
        stepDeadline = Date().addingTimeInterval(deadline ?? (kind == .wait ? 3000 : 90))
        XCTAssertTrue(next < plan.count && plan[next] == name,
                      "Step \"\(name)\" ran out of order: expected \"\(next < plan.count ? plan[next] : "nothing more")\".")
        next += 1
        // On the phone a clip is recorded: nothing but Tsunami may be on screen (a banner or alert fails the run, and
        // record.py then deletes the recording).
        if let problem = batteryProblem { fail("The recording is refused: \(problem).") }
        if !practice, next > 1, foreignOnScreen { fail("Something other than Tsunami is on screen (banner, alert or another app) at step \"\(name)\".") }
        print("DEMO-STEP \(clip) \(kind.rawValue) \(name)")
        fflush(stdout)
    }

    func finish() {
        stepDeadline = .distantFuture
        XCTAssertEqual(next, plan.count, "The clip stopped before \"\(next < plan.count ? plan[next] : "")\".")
        print("DEMO-DONE \(clip)")
        fflush(stdout)
    }

    func pause(_ seconds: Double) { Thread.sleep(forTimeInterval: seconds) }

    // MARK: finding

    func button(_ label: String) -> XCUIElement { app.buttons[label].firstMatch }
    func button(startingWith label: String) -> XCUIElement {
        app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", label)).firstMatch
    }
    func text(_ label: String) -> XCUIElement { app.staticTexts[label].firstMatch }
    func text(startingWith label: String) -> XCUIElement {
        app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", label)).firstMatch
    }
    func any(containing label: String) -> XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS %@", label)).firstMatch
    }
    var composer: XCUIElement {
        let view = app.textViews[Label.composer]
        return view.exists ? view : app.textFields[Label.composer]
    }
    var replies: Int { app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@ OR label == 'Stopped'", Label.replyFigures)).count }

    // MARK: waiting and acting

    /// Wait for `condition`; fail with `message` (and what the screen showed) when it does not hold in time.
    /// An error banner or a dead app stops the wait at once.
    func wait(_ message: String, timeout: TimeInterval, file: StaticString = #filePath, line: UInt = #line, until condition: () -> Bool) {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if Date() > stepDeadline { return fail("The step ran past its deadline while waiting for \(message).", file, line) }
            if condition() { return }
            if app.state != .runningForeground { return fail("The app left the foreground while waiting for \(message).", file, line) }
            if app.buttons[Label.errorDismiss].exists {
                return fail("The app showed an error banner while waiting for \(message).", file, line)
            }
            Thread.sleep(forTimeInterval: 0.5)
        }
        fail("Timed out after \(Int(timeout)) s waiting for \(message).", file, line)
    }

    func waitFor(_ element: XCUIElement, _ message: String, timeout: TimeInterval = 15, file: StaticString = #filePath, line: UInt = #line) {
        wait(message, timeout: timeout, file: file, line: line) { element.exists }
    }

    func fail(_ message: String, _ file: StaticString = #filePath, _ line: UInt = #line) {
        // A failure picture is kept only when practising: on the phone the screen may show something that is
        // not Tsunami, and nothing but the ten pictures is ever saved.
        if practice {
            let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
            shot.name = "failure"
            shot.lifetime = .keepAlways
            add(shot)
        }
        XCTFail("[\(clip)] \(message)", file: file, line: line)
    }

    /// Tap something that must be on screen.
    func tap(_ element: XCUIElement, _ what: String, timeout: TimeInterval = 15, file: StaticString = #filePath, line: UInt = #line) {
        waitFor(element, "\(what) to appear", timeout: timeout, file: file, line: line)
        wait("\(what) to be tappable", timeout: 10, file: file, line: line) { element.isHittable }
        element.tap()
    }

    /// Steady typing, one key at a time.
    func type(_ text: String, file: StaticString = #filePath, line: UInt = #line) {
        tap(composer, "the message box", file: file, line: line)
        wait("the keyboard", timeout: 10, file: file, line: line) { app.keyboards.firstMatch.exists }
        for character in text {
            app.typeText(String(character))
            Thread.sleep(forTimeInterval: 0.045)
        }
    }

    /// Send what is typed, then wait for the reply to finish (its "TTFT ..." line appears).
    func send(then reply: Bool = true, timeout: TimeInterval = 900, file: StaticString = #filePath, line: UInt = #line) {
        let before = replies
        tap(button(Label.send), "Send", file: file, line: line)
        guard reply else { return }
        wait("the reply to finish", timeout: timeout, file: file, line: line) { replies > before }
    }

    /// PENDING screens (tools, artifacts) are skipped until their env variable is 1.
    func requireBuilt(_ what: String, env key: String) throws {
        if ProcessInfo.processInfo.environment[key] != "1" {
            throw XCTSkip("Not yet runnable: the \(what) screens are still being built. Set \(key)=1 (TEST_RUNNER_\(key)=1 for xcodebuild) once they are, and check the PENDING labels in DemoLabels.swift.")
        }
    }

    /// From the Profile sheet to a new profile in the editor, in either design: a "New profile" row, or the
    /// "Advanced" row and then the editor's plus.
    func openNewProfile() {
        wait("the Profile sheet's rows", timeout: 15) { self.button(startingWith: Label.newProfile).exists || self.button(startingWith: Label.advanced).exists }
        if button(startingWith: Label.advanced).exists {
            button(startingWith: Label.advanced).tap()
            waitFor(button(Label.save), "the profile page (Save)", timeout: 60)
            wait("the plus to be enabled", timeout: 60) { self.button(Label.newProfile).isEnabled }
            button(Label.newProfile).tap()
        } else {
            button(startingWith: Label.newProfile).tap()
        }
    }

    // MARK: pictures

    /// On the phone, a picture or a clip shows the phone's real battery: so it is not taken while the phone charges (the green
    /// bolt), below 90 %, or in Low Power Mode (the yellow battery). The test runner lives on the phone and reads its own battery.
    /// nil: fine, or practising in the simulator, whose bar is set by hand.
    var batteryProblem: String? {
        if practice { return nil }
        let device = UIDevice.current
        device.isBatteryMonitoringEnabled = true
        if device.batteryState == .charging || device.batteryState == .full { return "the phone is plugged in or charging (the bar would show the charging battery): unplug it and use Wi-Fi" }
        if device.batteryState == .unknown { return "the battery state is unknown" }
        if device.batteryLevel >= 0 && device.batteryLevel < 0.9 { return "the battery is at \(Int(device.batteryLevel * 100)) %, under 90 %" }
        if ProcessInfo.processInfo.isLowPowerModeEnabled { return "Low Power Mode is on" }
        return nil
    }

    /// Words that must not be in view of a store picture.
    static let bannedWords = ["uncensored", "abliterated", "heretic", "jailbreak", "nsfw"]

    /// What is on screen that is not Tsunami, as a short reason (nil: nothing else). Never a label of what is shown.
    /// How many "banners" the springboard shows when nothing is: some exist all the time. Taken at launch.
    private var baselineBanners = 0
    private func countBanners() -> Int {
        XCUIApplication(bundleIdentifier: "com.apple.springboard").descendants(matching: .any)
            .matching(NSPredicate(format: "identifier CONTAINS[c] 'NotificationShortLook' OR identifier CONTAINS[c] 'BannerView' OR identifier CONTAINS[c] 'FocusStatus'")).count
    }

    private var foreignReason: String? {
        if app.state != .runningForeground { return "the app is not in front" }
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let banners = countBanners()
        if banners > baselineBanners { return "a new banner or Focus mark (\(banners) against \(baselineBanners) at launch)" }
        if springboard.alerts.count > 0 { return "a system alert" }
        // Our own sheets (Select model, Add to chat) are listed as alerts of the app, probably for their modal trait: the
        // one the picture is meant to show is accepted; any other alert, and every system alert above, still stops it.
        // What the alert really is, from its own element tree (the dump below): the sheet shows up as an Alert with no label,
        // no identifier and no children (a 21 pt sliver), so its title cannot be inside it. It is accepted only while the
        // expected sheet's title is on screen outside any alert. A real alert has a title and buttons, so it is still refused.
        let sheetTitleOnScreen: Bool = {
            guard let title = expectedSheet else { return false }
            return app.descendants(matching: .any)
                .matching(NSPredicate(format: "label CONTAINS %@ OR identifier CONTAINS %@ OR title CONTAINS %@", title, title, title)).count > 0
        }()
        let strange = app.alerts.allElementsBoundByIndex.filter { alert in
            let bare = alert.label.isEmpty && alert.identifier.isEmpty && alert.title.isEmpty
                && alert.descendants(matching: .any).count == 0
            return !(sheetTitleOnScreen && bare)
        }
        if !strange.isEmpty {
            if !alertShown {
                alertShown = true
                print("DEMO-ALERT expected \(expectedSheet ?? "none"): " + app.alerts.firstMatch.debugDescription.prefix(4000))
            }
            return "an alert of the app that is not the expected sheet (\(strange.count))"
        }
        return nil
    }
    private var foreignOnScreen: Bool { foreignReason != nil }
    /// The title of the one sheet a picture is meant to show, so that it is not taken for a stray alert.
    private var expectedSheet: String?
    private var alertShown = false

    /// Puts the keyboard away: a tap on the chat above, else a drag down on the chat.
    func hideKeyboard() {
        guard app.keyboards.firstMatch.exists else { return }
        let window = app.windows.firstMatch
        // The chat puts the keyboard away when a finger drags down into it (scrollDismissesKeyboard .interactively); a tap
        // does not. A slow drag from the chat to the bottom of the screen.
        window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.3))
            .press(forDuration: 0.05, thenDragTo: window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.97)), withVelocity: .slow, thenHoldForDuration: 0.2)
        if app.keyboards.firstMatch.waitForNonExistence(timeout: 3) { return }
        // Else the sidebar hides it for sure: open it and close it again.
        button(Label.chats).tap()
        pause(0.8)
        window.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
        wait("the keyboard to go", timeout: 8) { !self.app.keyboards.firstMatch.exists }
    }

    /// A picture at the device's own resolution, kept in the result bundle for dev/screenshots.sh and dev/pictures.sh.
    /// Taken only when nothing but Tsunami is on screen and none of the banned words is in view; otherwise the test
    /// fails and nothing is saved.
    func shot(_ name: String, sheet: String? = nil) {
        expectedSheet = sheet
        defer { expectedSheet = nil }
        if let problem = batteryProblem { return fail("No picture: \(problem).") }
        var reason = foreignReason
        let until = Date().addingTimeInterval(30)
        while reason != nil && Date() < until { Thread.sleep(forTimeInterval: 1); reason = foreignReason }
        if let reason { return fail("Something other than Tsunami stayed on screen for 30 s: \(reason). The picture \(name) is not taken.") }
        let labels = (app.staticTexts.allElementsBoundByIndex + app.buttons.allElementsBoundByIndex).map { $0.label.lowercased() }
        if let word = Self.bannedWords.first(where: { w in labels.contains { $0.contains(w) } }) {
            return fail("The word \"\(word)\" is in view, so the picture \(name) is not taken (the store pictures show none of them).")
        }
        let picture = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        picture.name = "SHOT-\(name)"
        picture.lifetime = .keepAlways
        add(picture)
        print("DEMO-SHOT \(name)")
        fflush(stdout)
    }
}
