import XCTest

/// The six clips of SPEC.md ("Demo videos"), one test each. dev/demo.sh runs them while recording.
/// They also serve as the end-to-end test of the whole app, so each fails with a message that says
/// what was missing. Replies are real: the model answers while the clip is recorded.
final class DemoTests: DemoCase {

    // MARK: 1. Chat

    func testClip1Chat() {
        launch()
        begin("chat", plan: ["open", "ask", "reply", "read", "follow-up", "follow-up reply", "end"])
        step("open")
        waitFor(composer, "the empty chat")
        pause(0.8)
        step("ask", .type)
        type(Ask.first)
        pause(0.6)
        step("reply", .wait)
        send()
        step("read")
        pause(2.5)
        step("follow-up", .type)
        type(Ask.followUp)
        pause(0.6)
        step("follow-up reply", .wait)
        send()
        step("end")
        pause(3)
        finish()
    }

    // MARK: 2. Chat with a tool (PENDING: the Ask card and Ran code are being built)

    func testClip2Tool() throws {
        launch()
        begin("tool", plan: ["open", "ask", "ask card", "allow", "ran code", "answer"])
        step("open")
        waitFor(composer, "the empty chat")
        pause(0.8)
        step("ask", .type)
        type(Ask.code)
        pause(0.6)
        step("ask card", .wait)
        send(then: false)
        waitFor(button(Label.allowOnce), "the Ask card (Allow once)", timeout: 900)
        pause(2)
        step("allow")
        tap(button(Label.allowOnce), "Allow once")
        step("ran code", .wait)
        waitFor(any(containing: Label.ranCode), "\"Ran code\" after allowing", timeout: 600)
        step("answer", .wait)
        wait("the answer to finish", timeout: 900) { replies > 0 }
        pause(3)
        finish()
    }

    // MARK: 3. Chat with an artifact (PENDING: the artifact card and full screen are being built)

    func testClip3Artifact() throws {
        try requireBuilt("artifacts", env: "DEMO_ARTIFACTS")
        launch()
        begin("artifact", plan: ["open", "ask", "code streams", "play", "full screen", "play a little", "end"])
        step("open")
        waitFor(composer, "the empty chat")
        pause(0.8)
        step("ask", .type)
        type(Ask.game)
        pause(0.6)
        step("code streams", .wait)
        send(then: false)
        waitFor(button(Label.play), "the Play button on the artifact card", timeout: 1500)
        wait("the reply to finish", timeout: 1500) { replies > 0 }
        step("play")
        pause(1)
        tap(button(Label.play), "Play")
        step("full screen")
        waitFor(any(containing: Label.askForChange), "the full-screen artifact (Ask for a change)", timeout: 60)
        pause(2)
        step("play a little")
        let screen = app.windows.firstMatch
        for (from, to) in [(0.3, 0.7), (0.7, 0.4), (0.5, 0.8)] {
            screen.coordinate(withNormalizedOffset: CGVector(dx: from, dy: 0.5))
                .press(forDuration: 0.05, thenDragTo: screen.coordinate(withNormalizedOffset: CGVector(dx: to, dy: 0.6)))
            pause(0.8)
        }
        step("end")
        pause(2)
        finish()
    }

    // MARK: 4. Models and profiles

    func testClip4Profiles() {
        launch()
        begin("profiles", plan: ["open", "model pill", "select model", "profile", "new profile", "context", "experts", "key precision", "value precision", "save", "end"])
        step("open")
        waitFor(composer, "the empty chat")
        pause(1.5)
        step("model pill")
        tap(button(startingWith: Label.modelPill), "the model pill")
        step("select model")
        waitFor(text(Label.selectModel), "the Select model sheet")
        pause(2)
        step("profile")
        tap(button(startingWith: Label.profileLink), "the Profile row")
        waitFor(text(startingWith: Label.profilesHeader), "the model's profiles")
        pause(1.5)
        step("new profile")
        openNewProfile()
        waitFor(button(Label.save), "the profile editor (Save)", timeout: 60)
        waitPlanned("the first memory plan")
        pause(1.5)
        step("context", .wait, deadline: 300)
        // 64K and 32K only: the stand-in's plan is "over" from 128K up (the phone plans every size for real).
        stepper(Label.lessContext)
        stepper(Label.moreContext)
        step("experts", .wait, deadline: 300)
        if button(Label.moreExperts).exists { for _ in 0..<3 { stepper(Label.moreExperts) } }
        step("key precision", .wait, deadline: 300)
        changeBits(row: 0)
        step("value precision", .wait, deadline: 300)
        changeBits(row: 1)
        pause(1)
        step("save")
        tap(button(Label.save), "Save")
        // Save keeps a new profile and stays on the page; going back leaves it.
        pause(1.5)
        if button(Label.save).exists { tap(button(Label.back), "Back") }
        wait("the editor to close", timeout: 30) { !self.button(Label.save).exists }
        step("end")
        pause(3)
        finish()
    }

    /// Tap a stepper button and wait for the memory plan to settle.
    private func stepper(_ label: String) {
        let element = button(label)
        guard element.exists, element.isEnabled else { return }
        element.tap()
        pause(0.4)
        waitPlanned("the memory plan after \(label)")
        pause(0.8)
    }

    private func waitPlanned(_ what: String) {
        wait(what, timeout: 180) { self.app.descendants(matching: .any)[Label.planned].exists || self.text(Label.doesNotFit).exists }
    }

    /// Choose another bit width in one of the two KV rows (the four buttons "2" "4" "8" "16" of that row).
    private func changeBits(row: Int) {
        let widths = ["2", "4", "8", "16"]
        let all = widths.flatMap { width in app.buttons.matching(NSPredicate(format: "label == %@", width)).allElementsBoundByIndex.map { (width, $0) } }
        let inRow = all.filter { _, element in element.exists }.sorted { $0.1.frame.minY < $1.1.frame.minY || ($0.1.frame.minY == $1.1.frame.minY && $0.1.frame.minX < $1.1.frame.minX) }
        guard inRow.count >= (row + 1) * 4 else { return fail("The KV precision buttons were not all on screen (found \(inRow.count) of 8).") }
        let mine = Array(inRow[(row * 4)..<(row * 4 + 4)]).map(\.1)
        // The next width down from the chosen one that is allowed, else any other that is.
        let chosen = mine.firstIndex { $0.isSelected } ?? 0
        let order = Array(mine[..<chosen].reversed()) + Array(mine[(chosen + 1)...])
        guard let target = order.first(where: { $0.isEnabled }) else { return }
        target.tap()
        pause(0.4)
        waitPlanned("the memory plan after the KV change")
        pause(0.8)
    }

    // MARK: 5. Adding a model

    func testClip5AddingAModel() {
        // "own": the demo's own models folder, cloned from the phone's but without LFM 3, so the clip really downloads it
        // (the phone's copy, if any, is neither touched nor needed).
        launch("own", skipping: "LFM3")
        begin("add-model", plan: ["open", "model pill", "more models", "hugging face", "search", "open repo", "estimate speed", "download",
                                  "back", "select the new model", "ask", "web answer", "end"])
        step("open")
        waitFor(composer, "the empty chat")
        pause(1.5)
        step("model pill")
        tap(button(startingWith: Label.modelPill), "the model pill")
        waitFor(text(Label.selectModel), "the Select model sheet")
        pause(1.2)
        step("more models")
        tap(button(startingWith: Label.moreModelsLink), "More models")
        waitFor(app.staticTexts[Label.moreModelsLink], "the More models page")
        pause(1.5)
        step("hugging face")
        tap(button(startingWith: Label.addFromHub), "Add other models from Hugging Face")
        step("search", .type)
        let field = app.textFields[Label.searchHub]
        tap(field, "the search field")
        for character in "lfm3 heretic" {
            app.typeText(String(character))
            Thread.sleep(forTimeInterval: 0.07)
        }
        step("open repo", .wait)
        let repo = app.buttons.matching(NSPredicate(format: "label CONTAINS[c] 'LFM3'")).firstMatch
        waitFor(repo, "a Hugging Face result for LFM3", timeout: 60)
        pause(1)
        repo.tap()
        step("estimate speed")
        let clock = button(startingWith: Label.estimateSpeed)
        waitFor(clock, "the speed clock on a quant", timeout: 60)
        pause(1)
        clock.tap()
        wait("the speed to arrive", timeout: 180) { !self.button(startingWith: Label.estimateSpeed).exists && !self.app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH %@", Label.calculating)).firstMatch.exists }
        pause(2)
        step("download", .wait)
        let download = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@ AND label ENDSWITH 'GiB'", Label.downloadPrefix)).allElementsBoundByIndex
            .first { element in
                guard let gib = element.label.split(separator: ",").last.flatMap({ Double($0.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: " GiB", with: "")) }) else { return false }
                return gib <= 1.2
            }
        guard let download else { return fail("No quant of about 1 GiB to download was listed (clips 5 and 6 download LFM 3, nothing larger).") }
        download.tap()
        wait("the download to finish", timeout: 2400) { self.app.descendants(matching: .any)[Label.downloaded].exists }
        pause(1.5)
        step("back")
        goBackToChat()
        step("select the new model")
        tap(button(startingWith: Label.modelPill), "the model pill")
        waitFor(text(Label.selectModel), "the Select model sheet")
        pause(1)
        let row = any(containing: "LFM")
        tap(row, "the LFM row in Select model")
        wait("the chat to use LFM", timeout: 600) { self.button(startingWith: Label.modelPill).label.contains("LFM") }
        pause(0.8)
        step("ask", .type)
        type(Ask.web)
        pause(0.6)
        step("web answer", .wait)
        let before = replies
        tap(button(Label.send), "Send")
        // The Ask card of the web search tool, once it exists, is allowed once.
        wait("the web answer to finish", timeout: 1200) {
            let once = self.button(Label.allowOnce)
            if once.exists && once.isHittable { once.tap() }
            return self.replies > before
        }
        step("end")
        pause(3)
        finish()
    }

    private func goBackToChat() {
        for _ in 0..<4 {
            if text(Label.selectModel).exists || composer.exists && !app.buttons[Label.back].exists { break }
            if app.buttons[Label.back].firstMatch.exists { app.buttons[Label.back].firstMatch.tap(); pause(0.8) } else { break }
        }
        if button("Close").exists { button("Close").tap(); pause(0.8) }
    }

    // MARK: 6. First launch

    func testClip6FirstLaunch() {
        launch("fresh")
        begin("first-launch", plan: ["open", "hardware profile", "pick a model", "choose", "download", "chat", "end"])
        step("open")
        waitFor(any(containing: "hardware profile"), "the hardware profile screen", timeout: 60)
        pause(2)
        step("hardware profile", .wait)
        wait("the hardware profile to finish", timeout: 900) { self.button(Label.pickModel).exists }
        pause(1.5)
        step("pick a model")
        tap(button(Label.pickModel), "Pick a model")
        waitFor(text(Label.pickHeader), "the model list")
        pause(1.5)
        step("choose")
        let row = any(containing: "LFM")
        tap(row, "the LFM 3 row")
        pause(1.2)
        step("download", .wait)
        tap(button(startingWith: Label.downloadPrefix), "the download button")
        wait("the download and optimizing to finish", timeout: 2400) { self.button(Label.chatButton).exists }
        pause(1.5)
        step("chat")
        tap(button(Label.chatButton), "Chat")
        waitFor(composer, "the chat", timeout: 60)
        step("end")
        pause(3)
        finish()
    }

    // MARK: not yet buildable
}
