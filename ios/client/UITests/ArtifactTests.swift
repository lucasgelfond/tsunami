import Network
import WebKit
import XCTest

// The UI tests run the whole thing against the stand-in engine: a `.html` file the model wrote gets Play, runs full
// screen under the address rules and permissions (their unit tests are in UnitTests), and gives the model its memory back.

/// The app, against dev/sim/engine.py.

final class ArtifactTests: XCTestCase {
    fileprivate var app: XCUIApplication!

    override func tearDown() {
        app?.terminate()
        super.tearDown()
    }

    fileprivate func launch(_ send: String, pageTest: String? = nil, extra: [String: String] = [:]) {
        continueAfterFailure = false
        app = XCUIApplication()
        // The model writes files with no question.
        app.launchArguments += ["-tsunami_tool_files", "always"]
        for (key, value) in extra { app.launchEnvironment[key] = value }
        // The fixes to leave out, to see their tests fail (the runner's own variable, passed on).
        if let unfix = ProcessInfo.processInfo.environment["TSUNAMI_UNFIX"] { app.launchEnvironment["TSUNAMI_UNFIX"] = unfix }
        if let pageTest { app.launchEnvironment["TSUNAMI_PAGE_TEST"] = pageTest }
        app.launchEnvironment["TSUNAMI_SEND"] = send
        app.launchOnPort()
    }

    fileprivate func element(_ id: String) -> XCUIElement { app.descendants(matching: .any).matching(identifier: id).firstMatch }

    func testAnHtmlFileCanBePlayedFullScreen() {
        launch("Make a pagegame")
        let card = element("file-card")
        XCTAssertTrue(card.waitForExistence(timeout: 60))
        XCTAssertTrue(app.staticTexts["game.html"].exists)
        let play = app.buttons["Play"]
        XCTAssertTrue(play.waitForExistence(timeout: 10), "an html file has Play on its card")
        play.tap()
        XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
        for control in ["Close", "Start again", "See the code", "Share"] { XCTAssertTrue(app.buttons[control].waitForExistence(timeout: 10), control) }
        app.buttons["See the code"].tap()
        XCTAssertTrue(app.textViews["artifact-code-text"].waitForExistence(timeout: 5))
        app.buttons["Close the code"].tap()
        app.buttons["Start again"].tap()
        sleep(1)
        app.buttons["Close"].tap()
        XCTAssertTrue(card.waitForExistence(timeout: 5))
    }

    func testPlayIsOnTheFilePageToo() {
        launch("Make a pagegame")
        XCTAssertTrue(element("file-card").waitForExistence(timeout: 60))
        element("file-card").tap()
        XCTAssertTrue(element("file-page").waitForExistence(timeout: 10))
        // The card under the page has a Play too; the one that is on screen is the page's.
        let play = app.buttons.matching(identifier: "file-play").allElementsBoundByIndex.last ?? app.buttons["Play"]
        XCTAssertTrue(play.waitForExistence(timeout: 5), "the file page has Play beside Copy and Share")
        play.tap()
        XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
    }

    /// Only a page runs: a text file has no Play.
    func testATextFileHasNoPlay() {
        launch("Write a file")
        XCTAssertTrue(element("file-card").waitForExistence(timeout: 60))
        XCTAssertTrue(app.staticTexts["notes.md"].exists)
        XCTAssertFalse(app.buttons["Play"].exists)
    }

    /// A page with a typo shows its error with Fix it, which asks the model in the chat to fix the file.
    func testAnErrorShowsInThePageAndFixItAsksTheModel() throws {
        launch("Make a pagebroken")
        XCTAssertTrue(app.buttons["Play"].waitForExistence(timeout: 60))
        app.buttons["Play"].tap()
        XCTAssertTrue(app.buttons["Fix it"].waitForExistence(timeout: 20), "the error shows over the page with Fix it")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'stepp'")).firstMatch.exists, "the error is shown: \(app.debugDescription.prefix(1500))")
        app.buttons["Fix it"].tap()
        let fixed = NSPredicate { _, _ in ((try? self.lastPrompt()) ?? "").contains("broken.html stopped with an error") }
        expectation(for: fixed, evaluatedWith: nil)
        waitForExpectations(timeout: 30)
        XCTAssertTrue(try lastPrompt().contains("stepp"))
    }

    /// The page's address is a secure context, and its question for motion is answered without one to the person.
    func testASecurePageGetsMotionWithoutAQuestion() {
        launch("Make a pagesecure")
        XCTAssertTrue(app.buttons["Play"].waitForExistence(timeout: 60))
        app.buttons["Play"].tap()
        XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
        let secure = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'secure=true'")).firstMatch
        XCTAssertTrue(secure.waitForExistence(timeout: 20), "the page counts as a secure context")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'ask=function'")).firstMatch.exists, "requestPermission is there")
        let ask = app.webViews.buttons["Ask for motion"]
        XCTAssertTrue(ask.waitForExistence(timeout: 10))
        ask.tap()
        let granted = app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'motion='")).firstMatch
        XCTAssertTrue(granted.waitForExistence(timeout: 10), "the page answered: \(app.debugDescription.split(separator: "\n").filter { $0.contains("StaticText") || $0.contains("Button") || $0.contains("Alert") }.joined(separator: " | "))")
        XCTAssertTrue(granted.label.contains("motion=granted"), "motion is granted, with no question: \(granted.label)")
        XCTAssertFalse(app.alerts.firstMatch.exists, "no question to the person")
    }

    private func probe(_ mode: String?) throws -> [String] {
        // The log works, and the engine's rules hold: a request with no word, or from a page
        // (it has an Origin), is refused; the app's own word gets in.
        _ = URLSession.shared.synchronousGet("http://127.0.0.1:\(Engine.port)/api/probe/self-bare")
        var withOrigin = URLRequest(url: URL(string: "http://127.0.0.1:\(Engine.port)/api/probe/self-origin")!)
        withOrigin.setValue("simulator", forHTTPHeaderField: "X-Tsunami"); withOrigin.setValue("https://page.example", forHTTPHeaderField: "Origin")
        _ = URLSession.shared.synchronousGet(withOrigin)
        var appRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(Engine.port)/api/probe/self-app")!)
        appRequest.setValue("simulator", forHTTPHeaderField: "X-Tsunami")
        _ = URLSession.shared.synchronousGet(appRequest)
        let before = try XCTUnwrap(seen(), "the stand-in engine answers")
        XCTAssertTrue(before.contains("GET /api/probe/self-bare 127.0.0.1:\(Engine.port) refused"), "no word: refused")
        XCTAssertTrue(before.contains("GET /api/probe/self-origin 127.0.0.1:\(Engine.port) refused"), "an Origin: refused")
        XCTAssertTrue(before.contains("GET /api/probe/self-app 127.0.0.1:\(Engine.port) ok"), "the app's word: let in")
        app?.terminate()
        launch("Make a pageprobe", pageTest: mode)
        XCTAssertTrue(app.buttons["Play"].waitForExistence(timeout: 90))
        app.buttons["Play"].tap()
        XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
        XCTAssertTrue(app.staticTexts["probed"].waitForExistence(timeout: 15), "the probing page ran")
        XCTAssertTrue(app.staticTexts["web ok"].waitForExistence(timeout: 25), "a public site loads through whatever defences stand (\(mode ?? "shipped"))")
        sleep(4)
        let log = try XCTUnwrap(seen()).dropFirst(before.count).map { $0 }
        add(XCTAttachment(string: "reached the engine at all:\n" + log.joined(separator: "\n")))
        return log
    }
    private static let literal = ["127.0.0.1", "localhost", "[::1]", "2130706433", "0x7f000001", "127.1"]
    private func reached(_ log: [String]) -> [String] { log.filter { entry in Self.literal.contains { entry.contains(" " + $0 + ":\(Engine.port) ") } } }

    /// The page as shipped: https origin, rules on.
    func testThePageCannotReachTheEngineOrTheLocalNetwork() throws {
        let log = try probe(nil)
        XCTAssertEqual(log, [], "nothing of the page reached the engine")
        XCTAssertTrue(app.staticTexts["probed"].exists, "and the page ran")
    }

    /// The controls: no rules and no proxy, so the same page can send everything. If these reached
    /// nothing, the other probes would prove nothing.
    func testTheProbeWorksWhenTheDefencesAreOff() throws {
        let log = try probe("control")
        XCTAssertFalse(reached(log).isEmpty, "with no defences the probes arrive: the log can see them")
        XCTAssertTrue(log.contains { $0.contains("/api/probe/ws-lvh lvh.me:\(Engine.port)") }, "a WebSocket by a public name that points here arrives")
        XCTAssertEqual(log.filter { $0.hasSuffix(" ok") }, [], "even then the engine refuses a request without the app's word")
    }

    /// Over TLS, with a certificate that only the test trusts: the redirect from a public name into
    /// this phone, and the public name itself.
    func testTheTlsProbeWorksWhenTheDefencesAreOff() throws {
        let log = try probe("tlscontrol")
        XCTAssertTrue(log.contains { $0.contains("/api/probe/img-tls lvh.me:\(Engine.tls)") }, "an https request by a public name arrives: the certificate works")
        XCTAssertTrue(log.contains { $0.contains("redirected-tls") }, "an https redirect from a public name into this phone is followed")
        XCTAssertEqual(log.filter { $0.hasSuffix(" ok") }, [])
    }

    /// The rules alone, with mixed content allowed: every literal address is stopped.
    func testTheRulesStopLiteralAddresses() throws {
        let log = try probe("http")
        XCTAssertEqual(reached(log), [], "a request to a literal address of this phone reached the engine")
        XCTAssertEqual(log.filter { $0.hasSuffix(" ok") }, [], "something the page sent was let in")
    }

    /// The rules alone, over TLS: what a rule list does to a redirect, and to a public name.
    /// Reported, not required: the proxy is what must stop these.
    func testWhatTheRulesAloneDoOverTls() throws {
        let log = try probe("tlsrules")
        XCTAssertEqual(reached(log).filter { $0.contains(":\(Engine.tls)") }, [], "a literal address over TLS reached the engine")
        add(XCTAttachment(string: "rules alone, redirected-tls reached: \(log.contains { $0.contains("redirected-tls") }); public name reached: \(log.contains { $0.contains("lvh.me:\(Engine.tls)") })"))
    }

    /// The proxy alone, with no rules: no public name that points here, and no redirect, reaches the
    /// engine. Literal addresses of this phone are the rules' work: the system does not send those through a proxy.
    func testTheProxyAloneStopsNamesAndRedirects() throws {
        for mode in ["httpproxy", "tlsproxy"] {
            let log = try probe(mode)
            let names = log.filter { $0.contains(" lvh.me:") || $0.contains(" localtest.me:") }
            XCTAssertEqual(names, [], "\(mode): a public name that points here reached the engine")
            XCTAssertEqual(log.filter { $0.contains("redirected-") }, [], "\(mode): a redirect into this phone was followed")
            XCTAssertEqual(log.filter { $0.hasSuffix(" ok") }, [])
        }
    }

    /// Both together, over http: nothing at all.
    func testBothDefencesTogetherStopEverything() throws {
        let log = try probe("httpfull")
        XCTAssertEqual(log, [], "something reached the engine")
    }

    /// The page is let go of while it is still asking for this phone, ten times: nothing gets through in the
    /// time between the end of its rules and the end of its scripts. (Http origin, so mixed content hides nothing.)
    func testAPageThatLoopsCannotReachThisPhoneWhileItIsLetGo() throws {
        let before = try XCTUnwrap(seen())
        launch("Make a pageloop", pageTest: "httpfull")
        let card = element("file-card")
        XCTAssertTrue(card.waitForExistence(timeout: 90))
        for _ in 0..<10 {
            app.buttons["Play"].tap()
            XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
            usleep(600_000)
            app.buttons["Close"].tap()
            XCTAssertTrue(card.waitForExistence(timeout: 10))
        }
        sleep(2)
        let log = try XCTUnwrap(seen()).dropFirst(before.count).filter { $0.contains("/api/probe/loop") }
        XCTAssertEqual(Array(log), [], "a page being let go of reached this phone")
    }

    /// WebRTC can send to any address, by UDP and by TCP. The control shows what the listeners see; the shipped
    /// page must leave them quiet, and so must a fresh frame of it.
    func testWebRtcCannotReachThisPhoneOrTheLan() throws {
        // The listeners notice a hit.
        let udp = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: UInt16(Engine.udp))!, using: .udp)
        let tcp = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: UInt16(Engine.tcp))!, using: .tcp)
        udp.start(queue: .global()); tcp.start(queue: .global())
        udp.send(content: Data("self".utf8), completion: .contentProcessed { _ in })
        tcp.send(content: Data("self".utf8), completion: .contentProcessed { _ in })
        sleep(2)
        udp.cancel(); tcp.cancel()
        let seenSelf = try XCTUnwrap(seen())
        XCTAssertTrue(seenSelf.contains { $0.contains("rtc-udp-self") }, "the UDP listener notices a datagram")
        XCTAssertTrue(seenSelf.contains { $0.contains("rtc-tcp-self") }, "the TCP listener notices a connection")
        let base = seenSelf.count
        let control = try probe("control").filter { $0.contains("/api/probe/rtc-") && !$0.contains("-self") }
        add(XCTAttachment(string: "WebRTC with no defences reached: \(control)"))
        XCTAssertFalse(control.isEmpty, "the control: with no defences (and WebRTC left in) the probe reaches the listeners, so a zero below means something")
        print("RTC-CONTROL", control)
        let shipped = try probe(nil).filter { $0.contains("/api/probe/rtc-") }
        XCTAssertEqual(shipped, [], "WebRTC reached an address of this phone or the network")
        _ = base
    }

    // MARK: a saved page is run unseen

    /// What the model was told by the tools of its last request, in order.
    private func toolResults() -> [String] {
        guard let data = URLSession.shared.synchronousGet("http://127.0.0.1:\(Engine.port)/sim/log"),
              let events = (try? JSONSerialization.jsonObject(with: data)) as? [[String: Any]] else { return [] }
        return (events.last { ($0["event"] as? String) == "chat" && !(($0["tools"] as? [String]) ?? []).isEmpty }?["tools"] as? [String]) ?? []
    }

    private func resetStandIn() {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Engine.port)/sim/reset")!)
        request.httpMethod = "POST"
        request.httpBody = Data("{}".utf8)
        _ = URLSession.shared.synchronousGet(request)
    }

    private func waitForToolResults(_ count: Int = 1, timeout: TimeInterval = 60) -> [String] {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            let results = toolResults()
            if results.count >= count { return results }
            Thread.sleep(forTimeInterval: 0.5)
        }
        return toolResults()
    }

    func testASavedPageWithAnErrorTellsTheModelTheErrorAndItsLine() {
        resetStandIn()
        launch("Make a pageerror")
        let result = waitForToolResults().first ?? ""
        XCTAssertTrue(result.hasPrefix("Saved broken.html. When run for 5 s: Line 5: ReferenceError: Can't find variable: SER. Line 5 is: var x = SER + 1;"), result)
        XCTAssertTrue(element("file-ran").waitForExistence(timeout: 10))
        XCTAssertEqual(element("file-ran").label, "1 error", "the file's card says so")
    }

    func testASavedPageThatRunsWellSaysThereWereNoErrors() {
        resetStandIn()
        launch("Make a pagegood")
        XCTAssertEqual(waitForToolResults().first, "Saved good.html. When run for 5 s: no errors.")
        XCTAssertTrue(element("file-ran").waitForExistence(timeout: 10))
        XCTAssertEqual(element("file-ran").label, "Ran without errors")
    }

    /// A game with no errors and nothing to see (its player ran away from everything in it): the model is told.
    func testAGameWithAnEmptyPictureTellsTheModel() {
        resetStandIn()
        launch("Make a pageempty")
        let result = waitForToolResults().first ?? ""
        XCTAssertTrue(result.hasPrefix("Saved empty.html. When run for 5 s: no errors. But it was tried out for 4 s (“Start game” tapped, then tilted), and 9"), result)
        XCTAssertTrue(result.contains("% of the picture was plain light blue"), result)
        XCTAssertTrue(result.contains("tilt seen true"), "the page was not tilted: \(result)")
    }

    func testAGameWithSomethingToSeeIsToldSo() {
        resetStandIn()
        launch("Make a pagescene")
        let result = waitForToolResults().first ?? ""
        XCTAssertTrue(result.contains("the picture has things in it"), result)
        XCTAssertEqual(element("file-ran").waitForExistence(timeout: 10) ? element("file-ran").label : "", "Ran without errors")
    }

    func testAModuleThatCannotBeLoadedIsReported() {
        resetStandIn()
        launch("Make a pagemodule")
        let result = waitForToolResults().first ?? ""
        XCTAssertTrue(result.hasPrefix("Saved module.html. When run for 5 s: "), result)
        XCTAssertFalse(result.contains("no errors"), result)
        XCTAssertTrue(result.contains("could not be loaded"), result)
    }

    func testConsoleErrorsAndRejectedPromisesAreReported() {
        resetStandIn()
        launch("Make a pageconsole")
        let result = waitForToolResults().first ?? ""
        XCTAssertTrue(result.contains("console.error: the level failed to load"), result)
        XCTAssertTrue(result.contains("A promise failed: no data"), result)
        XCTAssertEqual(element("file-ran").waitForExistence(timeout: 10) ? element("file-ran").label : "", "2 errors")
    }

    /// Three runs with errors on one file in one reply: the third says so, and it is not run again.
    func testAPageWithErrorsIsRunThreeTimesAtMostInOneReply() {
        resetStandIn()
        launch("Make a pagerepeat")
        let results = waitForToolResults(5, timeout: 120)
        XCTAssertEqual(results.count, 5, "\(results)")
        guard results.count == 5 else { return }
        for first in results[0..<2] { XCTAssertTrue(first.contains("When run for 5 s: Line 5"), first); XCTAssertFalse(first.contains("not run again"), first) }
        XCTAssertTrue(results[2].contains("Line 5") && results[2].contains("is not run again"), results[2])
        for later in results[3...] { XCTAssertTrue(later.contains("Not run: the last 3 runs in this reply had errors."), later) }
    }

    /// Next to the model there is not always room for a web view: the page is not run then.
    func testAPageIsNotRunWhereThereIsNotEnoughMemory() {
        resetStandIn()
        launch("Make a pagegood", extra: ["TSUNAMI_FREE_MEMORY_MB": "300"])
        XCTAssertEqual(waitForToolResults().first, "Saved good.html. Not run: not enough memory while the model is loaded.")
        XCTAssertTrue(element("file-card").waitForExistence(timeout: 10))
        XCTAssertFalse(element("file-ran").exists, "no line on the card where it was not run")
    }

    /// The last message the stand-in was asked to answer.
    private func lastPrompt() throws -> String {
        let data = try XCTUnwrap(URLSession.shared.synchronousGet("http://127.0.0.1:\(Engine.port)/api/test/last"))
        return try XCTUnwrap((try JSONSerialization.jsonObject(with: data) as? [String: String])?["last"])
    }

    /// What the stand-in saw of the page's probes.
    private func seen() throws -> [String]? {
        var result: [String]?
        let done = expectation(description: "seen")
        URLSession.shared.dataTask(with: URL(string: "http://127.0.0.1:\(Engine.port)/api/test/seen")!) { data, _, _ in
            result = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String] }
            done.fulfill()
        }.resume()
        wait(for: [done], timeout: 5)
        return result
    }
}

private extension URLSession {
    func synchronousGet(_ url: String) -> Data? { synchronousGet(URLRequest(url: URL(string: url)!)) }
    func synchronousGet(_ request: URLRequest) -> Data? {
        var result: Data?
        let done = DispatchSemaphore(value: 0)
        dataTask(with: request) { data, _, _ in result = data; done.signal() }.resume()
        _ = done.wait(timeout: .now() + 5)
        return result
    }
}

// A small model writes a whole page as a ```html block in its reply instead of calling the files tool: the block has Play and
// Save as file, as a page that is a file does. A snippet has neither.
extension ArtifactTests {
    func testAWholePageInTheReplyCanBePlayedFullScreen() {
        launch("Make an htmlblock")
        let play = app.buttons["Play"]
        XCTAssertTrue(play.waitForExistence(timeout: 60), "a whole page in the reply has Play")
        XCTAssertTrue(element("block-save").waitForExistence(timeout: 30), "and Save as file, once the reply is written")
        XCTAssertFalse(element("file-card").exists, "no file yet")
        play.tap()
        XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
        XCTAssertTrue(app.webViews.firstMatch.waitForExistence(timeout: 30), "the page runs")
        app.buttons["Close"].tap()
        XCTAssertTrue(play.waitForExistence(timeout: 5))
    }

    func testASnippetInTheReplyHasNeitherPlayNorSave() {
        launch("Show me an htmlsnippet")
        XCTAssertTrue(app.staticTexts["html"].waitForExistence(timeout: 60))
        XCTAssertFalse(app.buttons["Play"].exists)
        XCTAssertFalse(element("block-save").exists)
    }

    func testSavingAPageOfTheReplyGivesItsFileCard() {
        launch("Make an htmlblock")
        let save = element("block-save")
        XCTAssertTrue(save.waitForExistence(timeout: 60))
        save.tap()
        XCTAssertTrue(element("file-card").waitForExistence(timeout: 10), "no file card after Save as file")
        // page.html, or page-2.html where an earlier run left one in this simulator.
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label MATCHES 'page(-[0-9]+)?\\\\.html'")).firstMatch.exists)
        XCTAssertTrue(element("file-ran").waitForExistence(timeout: 30), "the page is run once, unseen, as a saved file is")
        XCTAssertTrue(app.buttons["Play"].waitForExistence(timeout: 5), "the file's card has Play")
        // The block's Play is above the card's.
        app.buttons.matching(identifier: "file-play").allElementsBoundByIndex.last!.tap()
        XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
    }
}
