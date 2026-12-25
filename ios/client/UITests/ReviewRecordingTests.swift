import Network
import XCTest

/// The App Review recording (SPEC.md, "App Review recording"): the typical flow on a real iPhone, from the first
/// launch of a fresh install, played by the test while dev/review.sh records the screen. Only run on demand:
/// it needs the phone, the network and a real download, and takes the better part of an hour.
///
/// It runs against the App Store build with the bundle id online.lucasgelfond.ristretto.review, with the real engine.
/// Every wait ends on what the screen shows (nothing sleeps for a download or a reply); a wait that takes longer than
/// its deadline fails the test with what it was waiting for. The lines it prints (REVIEW-...) are read by dev/review.sh.
final class ReviewRecordingTests: XCTestCase {
    private var app: XCUIApplication!
    private var step = ""
    private var stepDeadline = Date.distantFuture

    override func setUp() {
        continueAfterFailure = false
        // iOS alerts are declined, never accepted: no permission is given.
        addUIInterruptionMonitor(withDescription: "system alert") { alert in
            for name in ["Don\u{2019}t Allow", "Don't Allow", "Not Now", "Cancel", "Dismiss", "Close", "OK"] where alert.buttons[name].exists {
                alert.buttons[name].tap()
                return true
            }
            return false
        }
    }

    // MARK: helpers

    private func say(_ line: String) { print("REVIEW-\(line)"); fflush(stdout) }
    private func pause(_ seconds: Double) { Thread.sleep(forTimeInterval: seconds) }

    private func begin(_ name: String, minutes: Double = 3) {
        step = name
        stepDeadline = Date().addingTimeInterval(minutes * 60)
        checkScreen()
        say("STEP \(name)")
    }

    private func button(_ label: String) -> XCUIElement { app.buttons[label].firstMatch }
    private func button(startingWith label: String) -> XCUIElement {
        app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", label)).firstMatch
    }
    private func text(_ label: String) -> XCUIElement { app.staticTexts[label].firstMatch }
    private func any(containing label: String) -> XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS %@", label)).firstMatch
    }
    private func element(_ id: String) -> XCUIElement { app.descendants(matching: .any).matching(identifier: id).firstMatch }
    private func labelled(_ label: String) -> XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label == %@", label)).firstMatch
    }
    private var composer: XCUIElement {
        let view = app.textViews["Chat with Tsunami"]
        return view.exists ? view : app.textFields["Chat with Tsunami"]
    }
    /// The finished replies in view: each ends with its "TTFT 6.2s, 2.3 tok/s decode" line.
    private var replies: Int { app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'TTFT' OR label == 'Stopped'")).count }
    /// A reply's TTFT line can be below the screen, where the list doesn't show it, so a reply is also over
    /// once the composer's button, "Stop" while a reply runs, has been seen and is "Send" again.
    private var sawStop = false
    private func replyDone(_ before: Int) -> Bool {
        if button("Stop").exists { sawStop = true; return false }
        return replies > before || sawStop
    }

    private let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
    private var baselineBanners = 0
    /// From the home screen, iOS puts no "back to the app before" link in the status bar.
    private func leaveOtherApps() { XCUIDevice.shared.press(.home); Thread.sleep(forTimeInterval: 1.5) }

    /// What the recording needs from the phone: Wi-Fi (the app downloads models only there) and no Low Power Mode.
    private func sayConditions() {
        let monitor = NWPathMonitor(), seen = expectation(description: "network path")
        seen.assertForOverFulfill = false
        monitor.pathUpdateHandler = { path in
            print("REVIEW-NETWORK \(path.status == .satisfied && path.usesInterfaceType(.wifi) && !path.isExpensive ? "wifi" : "no-wifi")")
            seen.fulfill()
        }
        monitor.start(queue: .global())
        _ = XCTWaiter.wait(for: [seen], timeout: 10)
        monitor.cancel()
        say("LOWPOWER \(ProcessInfo.processInfo.isLowPowerModeEnabled)")
    }
    func testConditions() { sayConditions() }

    private func banners() -> Int {
        springboard.descendants(matching: .any)
            .matching(NSPredicate(format: "identifier CONTAINS[c] 'NotificationShortLook' OR identifier CONTAINS[c] 'BannerView' OR identifier CONTAINS[c] 'FocusStatus'")).count
    }
    /// A notification, an alert or another app on screen spoils the recording: the run stops, and is made again.
    private func checkScreen() {
        guard app != nil else { return }
        if app.state != .runningForeground { return stop("the app is not in front") }
        if banners() > baselineBanners { return stop("a notification or Focus mark appeared") }
        if springboard.alerts.count > 0 { return stop("a system alert appeared") }
    }
    private func stop(_ why: String) {
        say("SPOILED \(why)")
        XCTFail("[\(step)] The recording is spoiled: \(why). Run it again.")
    }

    /// Wait until `condition` holds (a card that needs a tap on the way can be tapped inside it).
    private func wait(_ what: String, timeout: TimeInterval, line: UInt = #line, until condition: () -> Bool) {
        let end = min(Date().addingTimeInterval(timeout), stepDeadline)
        var last = Date()
        while Date() < end {
            if condition() { return }
            if app.state != .runningForeground { return stop("the app left the front while waiting for \(what)") }
            if Date().timeIntervalSince(last) > 5 { last = Date(); checkScreen() }
            Thread.sleep(forTimeInterval: 0.5)
        }
        XCTFail("[\(step)] Timed out waiting for \(what).", line: line)
    }

    private func waitFor(_ el: XCUIElement, _ what: String, timeout: TimeInterval = 30, line: UInt = #line) {
        wait(what, timeout: timeout, line: line) { el.exists }
    }

    private func tap(_ el: XCUIElement, _ what: String, timeout: TimeInterval = 30, line: UInt = #line) {
        waitFor(el, what, timeout: timeout, line: line)
        wait("\(what) to be tappable", timeout: 40, line: line) {
            if el.isHittable { return true }
            self.scrollTowards(el)
            return el.isHittable
        }
        el.tap()
    }
    /// Scroll as a person would to something in the chat that is below or above what the screen shows.
    private func scrollTowards(_ el: XCUIElement) {
        guard el.exists else { return }
        let window = app.windows.firstMatch, frame = el.frame
        let bottom = composer.exists ? composer.frame.minY - 20 : window.frame.maxY
        let down = frame.midY > bottom, up = frame.midY < 110
        guard down || up else { return }
        window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: down ? 0.6 : 0.3))
            .press(forDuration: 0.05, thenDragTo: window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: down ? 0.3 : 0.6)), withVelocity: .default, thenHoldForDuration: 0.1)
        pause(0.5)
    }

    private lazy var typer = KeyTyper(app: app)
    private func type(_ message: String) {
        tap(composer, "the message box")
        // Another maker's keyboard is not in the app's tree (a dictation one typed what it heard): only Apple's will do.
        if !app.keyboards.firstMatch.waitForExistence(timeout: 10) {
            say("KEYBOARD is not Apple's, or did not come up")
            return XCTFail("[\(step)] Apple's keyboard did not come up: choose it with the globe key, and close dictation apps.")
        }
        pause(0.8)   // the first keys were lost while the keyboard was still coming up
        typer.type(message)
        pause(0.4)
        let typed = composer.value as? String ?? ""
        if typed.trimmingCharacters(in: .whitespacesAndNewlines) != message { say("TYPED \"\(typed)\" instead of \"\(message)\"") }
    }

    private func send() { tap(button("Send"), "Send") }

    /// A tap beside the messages: the keyboard goes and the chat stays at its end. (Pulled away, the chat is scrolled up too.)
    private func closeKeyboardIfOpen() {
        guard app.keyboards.firstMatch.exists else { return }
        app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.015, dy: 0.3)).tap()
        _ = app.keyboards.firstMatch.waitForNonExistence(timeout: 5)
    }

    /// The KV precision buttons ("2" "4" "8" "16" of both rows), in reading order.
    private func bitButtons() -> [XCUIElement] {
        var all: [XCUIElement] = []
        for width in ["2", "4", "8", "16"] {
            let matches: [XCUIElement] = app.buttons.matching(NSPredicate(format: "label == %@", width)).allElementsBoundByIndex
            all += matches.filter { $0.exists }
        }
        return all.sorted { (a: XCUIElement, b: XCUIElement) -> Bool in
            let (fa, fb) = (a.frame, b.frame)
            if fa.minY != fb.minY { return fa.minY < fb.minY }
            return fa.minX < fb.minX
        }
    }

    private var planned: Bool { labelled("Planned").exists || labelled("Doesn\u{2019}t fit").exists }

    // MARK: the flow

    func testTheTypicalFlowFromTheFirstLaunch() {
        // The recorder starts when it reads this line, and the app is launched a few seconds later (dev/review.sh
        // trims the start of the recording to the launch; nothing after it is cut).
        say("READY")
        pause(8)
        app = XCUIApplication()
        app.launchArguments += ["-tsunami_show_taps"]
        leaveOtherApps()
        say("LAUNCH")
        app.launch()
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 30), "The app did not come to the front.")
        pause(2)
        baselineBanners = banners()

        // 1. First launch: the hardware profile, pick LFM 3 1.7B, download it, load it.
        begin("first launch: hardware profile", minutes: 20)
        waitFor(any(containing: "hardware profile"), "the hardware profile screen", timeout: 60)
        pause(3)
        wait("the hardware profile to finish", timeout: 15 * 60) { self.button("Pick a model").exists }
        pause(2)
        begin("first launch: pick a model")
        tap(button("Pick a model"), "Pick a model")
        waitFor(text("Pick your first model"), "the model list")
        pause(2)
        let rows = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'LFM'"))
        wait("the LFM 3 row", timeout: 60) { rows.count > 0 }
        let lfm = rows.allElementsBoundByIndex.first { $0.label.contains("1.7") } ?? rows.firstMatch
        lfm.tap()
        pause(2)
        begin("first launch: download", minutes: 60)
        tap(button(startingWith: "Download "), "the download button")
        // The button shows the progress, then "Optimizing", then "Chat".
        wait("the download and the optimizing to finish", timeout: 55 * 60) { self.button("Chat").exists }
        pause(2)
        begin("first launch: chat")
        tap(button("Chat"), "Chat")
        waitFor(composer, "the chat", timeout: 60)
        pause(2)

        // 2. Chat: a question and a follow-up. The model may still be loading the first time: the reply waits for it.
        begin("chat: question", minutes: 45)
        type("How does a fridge keep food cold?")
        var before = replies; sawStop = false
        send()
        wait("the first reply (the model loads the first time)", timeout: 40 * 60) { self.replyDone(before) }
        pause(3)
        begin("chat: follow-up", minutes: 20)
        type("Why is the back warm?")
        before = replies; sawStop = false
        send()
        wait("the follow-up reply", timeout: 15 * 60) { self.replyDone(before) }
        pause(3)

        // 3. A tool: a question that needs code, the Ask card, Allow once, the answer.
        begin("tool: question", minutes: 30)
        type("Use code: $6,000 a year at 6% for 30 years?")
        before = replies; sawStop = false
        send()
        closeKeyboardIfOpen()   // a person puts the keyboard away to read the answer
        begin("tool: Ask card", minutes: 15)
        var lastLook = Date()
        wait("the Ask card (Allow once)", timeout: 10 * 60) {
            if self.button("Allow once").exists { return true }
            // The card can sit below what the screen shows: scroll down to it, as a person would.
            if Date().timeIntervalSince(lastLook) > 10, !self.button("Stop").exists || Date().timeIntervalSince(lastLook) > 20 {
                lastLook = Date()
                let window = self.app.windows.firstMatch
                window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.7))
                    .press(forDuration: 0.05, thenDragTo: window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35)), withVelocity: .slow, thenHoldForDuration: 0.1)
            }
            return false
        }
        pause(3)
        begin("tool: allow once")
        tap(button("Allow once"), "Allow once")
        wait("\"Ran code\"", timeout: 5 * 60) { self.any(containing: "Ran code").exists }
        begin("tool: answer", minutes: 15)
        wait("the answer to finish", timeout: 10 * 60) {
            // A small model may run code a second time to check itself; that is allowed too.
            if self.button("Allow once").exists { if self.button("Allow once").isHittable { self.button("Allow once").tap() } else { self.scrollTowards(self.button("Allow once")) } }
            return self.replyDone(before)
        }
        pause(3)

        // 4. An artifact: a small page, the file streaming, the test run, Play, play a little, close.
        begin("artifact: ask", minutes: 40)
        // A page the small model does reliably (testPromptsForAPage), without a library from the web. PAGE_PROMPT: another one.
        type(ProcessInfo.processInfo.environment["PAGE_PROMPT"] ?? "Make a page with a bouncing ball, save it as ball.html")
        before = replies; sawStop = false
        send()
        begin("artifact: the file streams", minutes: 40)
        wait("the reply to finish", timeout: 35 * 60) {
            // files defaults to asking; tap Allow once when the card shows.
            if self.button("Allow once").exists { if self.button("Allow once").isHittable { self.button("Allow once").tap() } else { self.scrollTowards(self.button("Allow once")) } }
            return self.replyDone(before)
        }
        pause(3)
        begin("artifact: the test run")
        waitFor(element("file-card"), "the file card", timeout: 60)
        wait("the test run's result", timeout: 5 * 60) { self.element("file-ran").exists }
        closeKeyboardIfOpen()
        if element("artifact-inline-preview").waitForExistence(timeout: 5) {
            pause(2.5)
        }
        pause(2)
        begin("artifact: play")
        tap(button("Play"), "Play")
        waitFor(element("artifact-full"), "the full-screen game", timeout: 90)
        pause(2)
        begin("artifact: play a little")
        let webButtons = app.webViews.firstMatch.buttons.allElementsBoundByIndex.filter { $0.exists && $0.isHittable }
        if let target = webButtons.first {
            for _ in 0..<4 {
                target.tap()
                pause(0.8)
            }
        } else {
            let screen = app.windows.firstMatch
            for (from, to) in [(0.3, 0.7), (0.7, 0.4), (0.5, 0.8), (0.6, 0.3)] {
                screen.coordinate(withNormalizedOffset: CGVector(dx: from, dy: 0.45))
                    .press(forDuration: 0.05, thenDragTo: screen.coordinate(withNormalizedOffset: CGVector(dx: to, dy: 0.55)))
                pause(1.0)
            }
        }
        pause(2)
        begin("artifact: close")
        tap(button("Close"), "Close")
        // The game view goes; if a tap went to the page instead, Close once more.
        if !element("artifact-full").waitForNonExistence(timeout: 5) { tap(button("Close"), "Close") }
        wait("the game to close", timeout: 30) { !self.element("artifact-full").exists }
        waitFor(composer, "the chat after closing the game", timeout: 30)
        pause(2)

        theStepsAfterTheGame()
        say("DONE")
        pause(2)
    }

    /// Which prompt for a page the small model does well, in the recording app as the last run left it: each in a new
    /// session, with how long it took and how the page's test run went. A 1.7B model cannot do three.js: it wrote the same
    /// broken page again and again for twelve minutes.
    func testPromptsForAPage() {
        sayConditions()
        app = XCUIApplication()
        // The model is on the phone from the last run; the launch argument names it as the chosen one.
        app.launchArguments += ["-tsunami_selected_model", "hf:LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf"]
        leaveOtherApps()
        app.launch()
        waitFor(composer, "the chat", timeout: 60)
        pause(3)
        baselineBanners = banners()
        // An app stopped in its first minutes starts with the hardware profile, which covers the chat: let it finish, start again.
        if any(containing: "hardware profile").exists || button("Pick a model").exists {
            begin("the hardware profile, left unfinished last time", minutes: 16)
            wait("the hardware profile to finish", timeout: 15 * 60) { self.button("Pick a model").exists }
            app.terminate()
            app.launch()
            waitFor(composer, "the chat", timeout: 60)
            pause(3)
        }
        for prompt in ["Make a page with a bouncing ball, save it as ball.html", "Make a page that counts my taps, save it as taps.html",
                       "Make a page with a bouncing ball, save it as ball.html", "Make a page that counts my taps, save it as taps.html"] {
            begin("prompt: \(prompt)", minutes: 6)
            closeKeyboardIfOpen()
            tap(button("Chats"), "the chats button")
            tap(button("New session"), "New session")
            pause(1)
            type(prompt)
            let before = replies; sawStop = false
            let began = Date()
            send()
            var done = false
            var asked = false
            while Date().timeIntervalSince(began) < 200, !done {
                let allow = button("Allow once")
                if allow.exists {
                    if !asked { say("ASKED Allow once"); asked = true }
                    if allow.isHittable { allow.tap() } else { scrollTowards(allow) }
                }
                done = replyDone(before)
                pause(1)
            }
            pause(2)
            let ran = element("file-ran")
            say("PROMPT \(Int(Date().timeIntervalSince(began))) s, finished \(done), file card \(element("file-card").exists), test run \"\(ran.exists ? ran.label : "none")\": \(prompt)")
            if !done { tap(button("Stop"), "Stop"); pause(2) }
        }
        say("DONE")
    }

    /// The steps after the game alone, in the recording app as the last run left it: a two-minute rehearsal, so that a
    /// step that cannot work is not found after ten minutes of recording.
    func testOnlyTheStepsAfterTheGame() {
        app = XCUIApplication()
        app.launch()
        waitFor(composer, "the chat", timeout: 60)
        pause(2)
        baselineBanners = banners()
        theStepsAfterTheGame()
        say("DONE")
    }

    private func theStepsAfterTheGame() {
        // 5. The context ring and its sheet.
        begin("context: ring and sheet")
        let ring = app.descendants(matching: .any).matching(NSPredicate(format: "identifier BEGINSWITH 'context-ring'")).firstMatch
        tap(ring, "the context ring")
        waitFor(text("Context window"), "the context sheet", timeout: 15)
        pause(6)
        tap(button("Close"), "Close")
        wait("the sheet to close", timeout: 15) { !self.text("Context window").exists }
        pause(1.5)

        // 6. Models and a profile: context and KV precision, the memory warning.
        begin("models: Select model")
        closeKeyboardIfOpen()
        // A chat keeps its model: a new one has the model to choose.
        tap(button("Chats"), "the chats button")
        tap(button("New session"), "New session")
        pause(1.5)
        tap(button(startingWith: "Model:"), "the model pill")
        waitFor(text("Select model"), "the Select model sheet")
        pause(3)
        begin("models: profile", minutes: 10)
        let firstModel = any(containing: "LFM")
        waitFor(firstModel, "the model row in Select model")
        tap(button("Model settings"), "Model settings")
        tap(any(containing: "LFM 3 1.7B, Default"), "its Default profile")
        wait("the profile page", timeout: 60) { self.button("New profile").exists }
        wait("the memory plan to be ready", timeout: 3 * 60) { self.button("New profile").isEnabled }
        pause(2)
        button("New profile").tap()
        waitFor(button("Save"), "the profile editor (Save)", timeout: 60)
        pause(2)
        begin("models: context", minutes: 15)
        // More context until the memory warning shows (or the context cannot grow).
        for _ in 0..<10 {
            let more = button("More: Context")
            guard more.exists, more.isEnabled else { break }
            if element("memory-warning-orange").exists || element("memory-warning-red").exists { break }
            more.tap()
            pause(1.2)
            wait("the memory plan after more context", timeout: 3 * 60) { self.planned }
            pause(0.8)
        }
        pause(3)
        begin("models: KV precision", minutes: 10)
        for row in 0..<2 {
            let found = bitButtons()
            guard found.count >= (row + 1) * 4 else { break }
            let mine = Array(found[(row * 4)..<(row * 4 + 4)])
            let chosen = mine.firstIndex { $0.isSelected } ?? 0
            let order = Array(mine[..<chosen].reversed()) + Array(mine[(chosen + 1)...])
            if let target = order.first(where: { $0.isEnabled }) {
                target.tap()
                pause(1.2)
                wait("the memory plan after the KV change", timeout: 3 * 60) { self.planned }
            }
            pause(2)
        }
        pause(2)
        // Leave without saving: nothing of the recording's settings changes.
        begin("models: back")
        tap(button("Back"), "Back")
        pause(1.5)
        for name in ["Discard", "Don\u{2019}t Save", "Don't Save"] where app.buttons[name].exists { app.buttons[name].tap(); pause(1) }
        for _ in 0..<3 {
            if text("Select model").exists { break }
            if button("Back").exists { button("Back").tap(); pause(1) } else { break }
        }
        if button("Close").exists { button("Close").tap(); pause(1.5) }

        // 7. The gear: Storage.
        begin("storage")
        closeKeyboardIfOpen()
        tap(button("Chats"), "the chats button")
        tap(button("Storage"), "the gear (Storage)")
        waitFor(text("Cache"), "the Storage page", timeout: 30)
        pause(6)
        tap(button("Back"), "Back")
        waitFor(button("New session"), "the sidebar", timeout: 15)
        pause(1)
        app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
        pause(1.5)
    }

    // MARK: master 4-chapter showcase (single continuous take for App Store + 4 X GIFs)

    func testMasterLaunchShowcase() {
        say("READY")
        pause(6)
        app = XCUIApplication()
        app.launchArguments += ["-tsunami_show_taps"]
        leaveOtherApps()
        say("LAUNCH")
        app.launch()
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 30), "The app did not come to the front.")
        pause(2)
        baselineBanners = banners()

        // CHAPTER 1 (GIF 3): First launch — live per-step hardware profile, download LFM 3 1.7B,
        // first chat, and code tool with a clear pause on the permission card.
        begin("ch1:hardware-profile", minutes: 20)
        waitFor(any(containing: "hardware profile"), "the hardware profile screen", timeout: 60)
        pause(2)
        wait("the hardware profile to finish", timeout: 15 * 60) { self.button("Pick a model").exists }
        pause(2.5)

        begin("ch1:download-lfm", minutes: 30)
        tap(button("Pick a model"), "Pick a model")
        waitFor(text("Pick your first model"), "the model list")
        pause(1.5)
        let lfmRows = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'LFM'"))
        wait("the LFM 3 row", timeout: 60) { lfmRows.count > 0 }
        let lfmPick = lfmRows.allElementsBoundByIndex.first { $0.label.contains("1.7") } ?? lfmRows.firstMatch
        lfmPick.tap()
        pause(1.5)
        tap(button(startingWith: "Download "), "the download button")
        wait("LFM download and optimization to finish", timeout: 25 * 60) { self.button("Chat").exists }
        pause(1.5)
        tap(button("Chat"), "Chat")
        waitFor(composer, "the chat", timeout: 60)
        pause(1.5)

        begin("ch1:first-chat", minutes: 20)
        type("How does a fridge keep food cold?")
        var before = replies; sawStop = false
        send()
        wait("first LFM reply", timeout: 15 * 60) { self.replyDone(before) }
        pause(2.5)

        begin("ch1:tool-code", minutes: 20)
        type("Use code: $6,000 a year at 6% for 30 years?")
        before = replies; sawStop = false
        send()
        closeKeyboardIfOpen()
        var lastScroll = Date()
        wait("the Ask card (Allow once)", timeout: 10 * 60) {
            if self.button("Allow once").exists { return true }
            if Date().timeIntervalSince(lastScroll) > 8 {
                lastScroll = Date()
                let w = self.app.windows.firstMatch
                w.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.7))
                    .press(forDuration: 0.05, thenDragTo: w.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35)), withVelocity: .slow, thenHoldForDuration: 0.1)
            }
            return false
        }
        begin("ch1:tool-permission-hold", minutes: 2)
        // Deliberate clear hold on the permission sheet so GIF 3 can slow/highlight it.
        pause(4.0)
        begin("ch1:tool-allow", minutes: 10)
        tap(button("Allow once"), "Allow once")
        wait("\"Ran code\"", timeout: 5 * 60) { self.any(containing: "Ran code").exists }
        wait("tool reply to finish", timeout: 10 * 60) {
            if self.button("Allow once").exists {
                if self.button("Allow once").isHittable { self.button("Allow once").tap() } else { self.scrollTowards(self.button("Allow once")) }
            }
            return self.replyDone(before)
        }
        pause(2.5)

        // CHAPTER 2 (GIF 2 + Hero Screenshot #1): Download Nanbeige 4.3 3B in Models, then long-press ->
        // Edit profiles, scrub Context / KV / Drafter (DFlash2) live, save, show dropdown & Models screen.
        begin("ch2:open-more-models", minutes: 35)
        closeKeyboardIfOpen()
        tap(button("Chats"), "the chats button")
        tap(button("New session"), "New session")
        pause(1.0)
        tap(button(startingWith: "Model:"), "the model pill")
        waitFor(text("Select model"), "the Select model sheet")
        pause(1.5)
        tap(button(startingWith: "Model settings"), "Model settings")
        waitFor(text("Model settings"), "the Model settings screen", timeout: 20)
        pause(2.0)
        let nbDownload = button(startingWith: "Download Nanbeige")
        waitFor(nbDownload, "Download Nanbeige button", timeout: 20)
        nbDownload.tap()
        pause(2.0)
        wait("Nanbeige 4.3 3B download to finish", timeout: 30 * 60) {
            let stillDownloading = self.button(startingWith: "Downloading,").exists
                || self.button(startingWith: "Waiting").exists
                || self.button(startingWith: "Download Nanbeige").exists
            return !stillDownloading
        }
        pause(2.0)
        tap(button("Back"), "Back to Select model")
        waitFor(text("Select model"), "Select model sheet", timeout: 20)
        pause(1.5)

        begin("ch2:long-press-edit-profiles", minutes: 15)
        let nbRow = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'Nanbeige'")).firstMatch
        waitFor(nbRow, "Nanbeige row in Select model", timeout: 20)
        tap(button("Model settings"), "Model settings")
        tap(any(containing: "Nanbeige 4.3 3B, Default"), "its Default profile")
        wait("the profile editor", timeout: 60) { self.button("New profile").exists }
        wait("the memory plan to finish", timeout: 3 * 60) { self.button("New profile").isEnabled }
        pause(1.5)

        begin("ch2:profile-editor-start", minutes: 15)
        button("New profile").tap()
        waitFor(button("Save"), "Save button in profile editor", timeout: 60)
        pause(2.0)
        begin("ch2:hero-profile-shot", minutes: 2)
        pause(1.5)

        // Scrub Context up & down so the memory bar + ~tok/s animate live.
        begin("ch2:scrub-context", minutes: 10)
        for _ in 0..<3 {
            let more = button("More: Context")
            if more.exists, more.isEnabled {
                more.tap()
                pause(1.0)
                wait("memory plan after more context", timeout: 2 * 60) { self.planned }
                pause(0.8)
            }
        }
        let less = button("Less: Context")
        if less.exists, less.isEnabled {
            less.tap()
            pause(1.0)
            wait("memory plan after less context", timeout: 2 * 60) { self.planned }
            pause(0.8)
        }

        // Toggle KV precision bits so memory bar reacts live.
        begin("ch2:scrub-kv", minutes: 10)
        let bits = bitButtons()
        if bits.count >= 4 {
            let keyRow = Array(bits[0..<4])
            let chosen = keyRow.firstIndex { $0.isSelected } ?? 0
            let order = Array(keyRow[..<chosen].reversed()) + Array(keyRow[(chosen + 1)...])
            if let target = order.first(where: { $0.isEnabled }) {
                target.tap()
                pause(1.0)
                wait("memory plan after KV change", timeout: 2 * 60) { self.planned }
                pause(1.2)
            }
        }

        // Scroll to Drafter (DFlash2) and toggle On -> watch green Drafter segment appear -> Save!
        begin("ch2:toggle-drafter", minutes: 5)
        let drafterOn = button("On")
        if !drafterOn.exists || !drafterOn.isHittable {
            let w = app.windows.firstMatch
            w.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.72))
                .press(forDuration: 0.05, thenDragTo: w.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.30)), withVelocity: .default, thenHoldForDuration: 0.1)
            pause(0.8)
        }
        if drafterOn.exists, drafterOn.isEnabled {
            drafterOn.tap()
            pause(2.5)
        }
        // Scroll back up slightly so the updated memory bar (with green Drafter) is cleanly visible, then Save.
        let wUp = app.windows.firstMatch
        wUp.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.30))
            .press(forDuration: 0.05, thenDragTo: wUp.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.72)), withVelocity: .default, thenHoldForDuration: 0.1)
        pause(2.0)
        if button("Save").exists, button("Save").isEnabled {
            button("Save").tap()
            wait("profile editor to finish saving", timeout: 90) { self.text("Select model").exists }
            pause(1.5)
        }

        // Back out to Select model, show the saved profile in long-press dropdown, then show More models screen!
        begin("ch2:back-and-models", minutes: 5)
        for _ in 0..<3 {
            if text("Select model").exists { break }
            if button("Back").exists { button("Back").tap(); pause(1.2) } else { break }
        }
        pause(1.0)
        if text("Select model").exists {
            tap(button(startingWith: "Model settings"), "Model settings")
            waitFor(text("Model settings"), "Model settings screen", timeout: 20)
            pause(2.5)
            tap(button("Back"), "Back to Select model")
            waitFor(text("Select model"), "Select model", timeout: 20)
            pause(1.0)
        }
        let nbRowAgain = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'Nanbeige'")).firstMatch
        if nbRowAgain.exists {
            nbRowAgain.press(forDuration: 1.0)
            pause(2.0)
            tap(button("Default"), "Default in dropdown")
            pause(1.5)
        }
        // Close Select model if still open (Default loads Nanbeige and closes when it wasn't held).
        if text("Select model").exists {
            let nbChoose = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'Nanbeige'")).firstMatch
            if nbChoose.exists { nbChoose.tap(); pause(1.5) }
            if button("Close").exists { button("Close").tap(); pause(1.0) }
        }

        // CHAPTER 3 (GIF 1): Nanbeige 4.3 3B Three.js tilt hanggliding game + mid-stream context window tap + Play!
        begin("ch3:hanggliding-prompt", minutes: 35)
        waitFor(composer, "the chat composer for hanggliding", timeout: 30)
        type("make me a threejs hanggliding phone game in a single HTML file. write all of the JS and make the controls based on tilting my phone to the side. i want to be able to pick up coins to get points, there should be an animation and noise if i get a coin. and if you crash the round is over. the terrain should be procedurally generated with detailed trees and mountain scenery.")
        before = replies; sawStop = false
        send()
        closeKeyboardIfOpen()

        var openedContextMidStream = false
        let genStart = Date()
        begin("ch3:hanggliding-generating", minutes: 30)
        wait("hanggliding generation to finish", timeout: 25 * 60) {
            if self.button("Allow once").exists {
                if self.button("Allow once").isHittable { self.button("Allow once").tap() } else { self.scrollTowards(self.button("Allow once")) }
            }
            // Mid-generation: tap the context window ring once it's live and ~18 s into streaming!
            if !openedContextMidStream, Date().timeIntervalSince(genStart) > 25, self.button("Stop").exists {
                let ring = self.app.descendants(matching: .any).matching(NSPredicate(format: "identifier BEGINSWITH 'context-ring'")).firstMatch
                if ring.exists && ring.isHittable {
                    openedContextMidStream = true
                    self.begin("ch3:context-ring-midstream", minutes: 3)
                    ring.tap()
                    if self.text("Context window").waitForExistence(timeout: 8) {
                        self.pause(3.0)
                        if self.button("Close").exists { self.button("Close").tap() }
                        self.pause(1.0)
                    }
                    self.begin("ch3:hanggliding-resumed", minutes: 25)
                }
            }
            return self.replyDone(before)
        }
        pause(2.5)

        begin("ch3:hanggliding-play", minutes: 5)
        waitFor(element("file-card"), "the hanggliding file card", timeout: 60)
        wait("the artifact test run", timeout: 5 * 60) { self.element("file-ran").exists }
        closeKeyboardIfOpen()
        pause(2.0)
        tap(button("Play"), "Play hanggliding game")
        waitFor(element("artifact-full"), "the hanggliding game WebView", timeout: 90)
        pause(2.0)
        // Interact with any Start button in the game and glide/steer!
        let gameButtons = app.webViews.firstMatch.buttons.allElementsBoundByIndex.filter { $0.exists && $0.isHittable }
        if let startBtn = gameButtons.first {
            startBtn.tap()
            pause(1.5)
        }
        let win = app.windows.firstMatch
        for (fx, tx) in [(0.5, 0.25), (0.25, 0.75), (0.75, 0.35), (0.35, 0.65)] {
            win.coordinate(withNormalizedOffset: CGVector(dx: fx, dy: 0.55))
                .press(forDuration: 0.08, thenDragTo: win.coordinate(withNormalizedOffset: CGVector(dx: tx, dy: 0.55)))
            pause(1.2)
        }
        pause(2.0)
        tap(button("Close"), "Close hanggliding game")
        if !element("artifact-full").waitForNonExistence(timeout: 5) { tap(button("Close"), "Close") }
        wait("game to close", timeout: 30) { !self.element("artifact-full").exists }
        pause(1.5)

        // CHAPTER 4 (GIF 4): Settings & Storage sweep — inspect models & cache, remove a model, watch bar shrink!
        begin("ch4:settings-storage", minutes: 5)
        closeKeyboardIfOpen()
        tap(button("Chats"), "the chats sidebar")
        pause(1.5)
        tap(button("Storage"), "Storage gear")
        waitFor(text("Cache"), "the Storage screen", timeout: 30)
        pause(2.5)
        // Remove LFM 3 1.7B to show storage reclaiming live!
        let removeLfm = button(startingWith: "Remove LFM")
        if removeLfm.exists {
            tap(removeLfm, "Remove LFM 3")
            pause(2.0)
            let confirmRemove = app.alerts.buttons["Remove"].firstMatch
            if confirmRemove.waitForExistence(timeout: 5) {
                confirmRemove.tap()
                pause(2.5)
            }
        }
        // Clear cached web libraries (e.g. Three.js) if Clear button is enabled!
        let clearBtns = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Clear '")).allElementsBoundByIndex.filter { $0.exists && $0.isEnabled }
        if let clearBtn = clearBtns.first {
            clearBtn.tap()
            pause(1.5)
            let confirmClear = app.alerts.buttons["Clear"].firstMatch
            if confirmClear.waitForExistence(timeout: 5) {
                confirmClear.tap()
                pause(2.0)
            }
        }
        pause(2.0)
        tap(button("Back"), "Back from Storage")
        pause(1.5)
        say("DONE")
        pause(2)
    }
}
