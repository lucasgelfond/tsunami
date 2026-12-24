import XCTest

/// The ten App Store pictures of appstore/README.md, in its order, one test each: ScreenshotTests.testShot01 ... 10.
/// Every picture is the device's own screen at its full resolution (dev/screenshots.sh checks 1320 x 2868).
/// Replies, speeds and memory figures are real: the model writes them while the picture is taken.
final class ScreenshotTests: DemoCase {

    private func open(_ flavor: String = "1") {
        begin("shots", plan: [])
        launch(flavor)
        waitFor(composer, "the empty chat")
        pause(1)
    }

    // MARK: PENDING (tools, artifacts)

    /// 1. Asking to run code, with an earlier question and its finished reply above it.
    func testShot01AskToRunCode() throws {
        open()
        type(Ask.first)
        send()
        type(Ask.code)
        send(then: false)
        waitFor(button(Label.allowOnce), "the Ask card (Allow once)", timeout: 900)
        // The keyboard is still up from typing: tap the chat above the card to put it away, so the card is whole.
        hideKeyboard()
        wait("the card to show whole", timeout: 15) { self.button(Label.allowOnce).isHittable }
        pause(1)
        shot("01-ask-to-run-code")
    }

    /// 2. The 3D marble game in the chat. Until the artifact screens are merged (DEMO_ARTIFACTS=1 says they are), the
    /// spare of appstore/README.md takes its place: a new session (`Chat`), saved as 02-new-session-spare.
    func testShot02MarbleGame() throws {
        open()
        guard ProcessInfo.processInfo.environment["DEMO_ARTIFACTS"] == "1" else {
            pause(1)
            return shot("02-new-session-spare")
        }
        type(Ask.game)
        send(then: false)
        waitFor(button(Label.play), "the Play button on the artifact card", timeout: 1500)
        wait("the reply to finish", timeout: 1500) { replies > 0 }
        pause(1)
        shot("02-marble-game")
    }

    // MARK: models

    /// 3. Select model.
    func testShot03SelectModel() {
        open()
        tap(button(startingWith: Label.modelPill), "the model pill")
        waitFor(text(Label.selectModel), "the Select model sheet")
        pause(4)
        // The sheet lists the models on the phone. The picture needs several of them, really downloaded (nothing is
        // faked): the original Qwen 4 35B A3B and LFM 3 1.7B, and Inkling 2 Mini if its download is allowed.
        if !practice {
            for name in ["Qwen 4 35B A3B", "LFM 3 1.7B"] where !any(containing: name).exists {
                return fail("Select model does not list \(name). Download it on the phone first; the picture must show real, downloaded models.")
            }
        }
        shot("03-select-model", sheet: Label.selectModel)
    }

    /// 4. Profiles: the editor with its memory bar, on a profile whose GPU tuning is done (the check, not "Tune").
    func testShot04Profile() {
        open()
        reachProfileEditor()
        if !tunedProfileShown() && !practice { return fail("No profile of this model has GPU tuning done (every one shows Tune). Tune one on the phone first, then run again.") }
        pause(1)
        shot("04-profile")
    }

    /// From a new session to the profile page of the chat model.
    private func reachProfileEditor() {
        tap(button(startingWith: Label.modelPill), "the model pill")
        waitFor(text(Label.selectModel), "the Select model sheet")
        tap(button(startingWith: Label.profileLink), "the Profile row")
        wait("the Profile sheet's rows", timeout: 15) { self.button(startingWith: Label.advanced).exists || self.button(startingWith: Label.newProfile).exists }
        if button(startingWith: Label.advanced).exists {
            button(startingWith: Label.advanced).tap()
        } else if let row = firstSavedProfileRow() {
            row.press(forDuration: 0.8)          // older design: hold a saved profile to edit it
        } else {
            if !practice { return fail("There is no saved profile to show. Make one, tune it (Tune), and run again.") }
            button(startingWith: Label.newProfile).tap()
        }
        waitFor(button(Label.save), "the profile page (Save)", timeout: 60)
    }

    /// Looks through the profiles for one that is tuned; stays on it. The first row is Default, the automatic setting.
    private func tunedProfileShown() -> Bool {
        let rows = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'KV' AND label CONTAINS 'tok/s'"))
        for index in 0..<max(rows.count, 1) {
            if rows.count > index { rows.element(boundBy: index).tap() }
            wait("the memory plan", timeout: 180) { self.app.descendants(matching: .any)[Label.planned].exists }
            // The check comes from what the engine said about the setting at the latest load of the model, so the first
            // row (Default) gets time for the load that starts with the app to report.
            if app.descendants(matching: .any)["Tuned"].waitForExistence(timeout: index == 0 ? 240 : 3) { return true }
        }
        return false
    }

    private func firstSavedProfileRow() -> XCUIElement? {
        let rows = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'KV' OR (label CONTAINS 'tok' AND NOT label BEGINSWITH 'Default')"))
        return rows.count > 1 ? rows.element(boundBy: 1) : nil
    }

    /// 5. The hardware profile, running.
    func testShot05HardwareProfile() {
        begin("shots", plan: [])
        launch("fresh")
        let running = text(Label.hardwareRunning)
        waitFor(running, "the running hardware profile", timeout: 60)
        let bar = app.descendants(matching: .any)["Hardware profile"]
        var caught = false
        wait("the hardware profile to be about half done", timeout: 600) {
            if self.text(Label.hardwareDone).exists { return true }
            let value = (bar.value as? String).flatMap { Int($0.dropLast()) } ?? 0
            caught = value >= 40
            return caught
        }
        if !caught && !practice { return fail("The hardware profile finished before it could be captured halfway.") }
        shot("05-hardware-profile")
    }

    // MARK: chats

    /// 6. The sidebar holding a chat.
    func testShot06SidebarHold() {
        open()
        tap(button(Label.chats), "the Chats button")
        waitFor(button(Label.newSession), "the sidebar", timeout: 10)
        let row = app.descendants(matching: .any)["Sourdough starter tips"].firstMatch
        waitFor(row, "a prepared chat in the sidebar")
        assertOnlyPreparedChats()
        row.press(forDuration: 0.9)
        waitFor(button("Delete"), "the hold menu (Pin, Delete)", timeout: 5)
        pause(0.6)
        shot("06-sidebar-hold")
    }

    /// 8. Chat search, typing.
    func testShot08ChatSearch() {
        open()
        tap(button(Label.chats), "the Chats button")
        tap(button(Label.searchChats), "Search chats")
        let field = app.textFields.matching(NSPredicate(format: "label == %@ OR placeholderValue == %@", Label.searchChats, Label.searchChats)).firstMatch
        tap(field, "the search field")
        for character in "lisb" { app.typeText(String(character)); pause(0.15) }
        waitFor(app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS[c] 'Lisbon'")).firstMatch, "the Lisbon chat among the hits")
        assertOnlyPreparedChats()
        pause(0.8)
        shot("08-chat-search")
    }

    /// 9. Add to chat, over a full conversation (real replies, the Reasoning of one opened, the speed lines).
    func testShot09AddToChat() {
        open()
        for question in [Ask.first, Ask.followUp, "Which part of it uses the most power?"] {
            type(question)
            send()
        }
        // Put the keyboard away, then open the Reasoning of one reply so the thoughts show.
        let window = app.windows.firstMatch
        hideKeyboard()
        let lines = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Reasoning'"))
        func visibleLine() -> XCUIElement? { lines.allElementsBoundByIndex.first { $0.isHittable } }
        for _ in 0..<6 where visibleLine() == nil && lines.count > 0 {
            window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.4))
                .press(forDuration: 0.05, thenDragTo: window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.7)))
            pause(0.4)
        }
        if let reasoning = visibleLine() {
            reasoning.tap()
            pause(0.6)
            // Bring it into the top part of the screen, which the sheet leaves visible and readable.
            for _ in 0..<8 {
                let y = (reasoning.frame.midY - window.frame.minY) / window.frame.height
                if y > 0.14 && y < 0.34 { break }
                let delta = min(max(y - 0.22, -0.3), 0.3)
                window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.6))
                    .press(forDuration: 0.05, thenDragTo: window.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.6 - delta)))
                pause(0.4)
            }
        } else if !practice {
            return fail("No reply has a Reasoning line, so the thoughts cannot be shown. Use a model that thinks.")
        }
        tap(button(Label.attach), "the plus button")
        waitFor(text(Label.addToChat), "the Add to chat sheet")
        pause(1)
        shot("09-add-to-chat", sheet: Label.addToChat)
    }

    // MARK: Hugging Face

    /// 7. Other models, searching. The first query whose results show none of the banned words is used.
    func testShot07OtherModels() {
        open()
        tap(button(startingWith: Label.modelPill), "the model pill")
        tap(button(startingWith: Label.moreModelsLink), "More models")
        tap(button(startingWith: Label.addFromHub), "Add other models from Hugging Face")
        let field = app.textFields[Label.searchHub]
        tap(field, "the search field")
        var clean = false
        for query in ["granite", "unsloth gemma 4", "ministral", "smollm3", "nemotron"] {
            if let current = field.value as? String, !current.isEmpty, current != Label.searchHub {
                if button("Clear search").exists { button("Clear search").tap() }
            }
            for character in query { app.typeText(String(character)); pause(0.08) }
            let result = app.buttons.matching(NSPredicate(format: "label CONTAINS[c] %@", query.components(separatedBy: " ")[0])).firstMatch
            if !result.waitForExistence(timeout: 40) {
                print("DEMO-QUERY \(query): no result in 40 s (no network, or nothing found)")
                if button("Clear search").exists { button("Clear search").tap() }
                continue
            }
            pause(2)
            let labels = (app.staticTexts.allElementsBoundByIndex + app.buttons.allElementsBoundByIndex).map { $0.label.lowercased() }
            let banned = Self.bannedWords.first(where: { w in labels.contains { $0.contains(w) } })
            print("DEMO-QUERY \(query): \(banned.map { "banned word " + $0 } ?? "clean")")
            if banned == nil { clean = true; break }
        }
        if !clean { return fail("No search tried (granite, unsloth gemma 4, ministral, smollm3, nemotron) gave results free of the banned words (see the DEMO-QUERY lines): no network, or pick other queries.") }
        pause(1)
        shot("07-other-models")
    }

    // MARK: PENDING (tools)

    /// 10. Tools, with a different setting on each: Ask, Always, Never.
    func testShot10Tools() throws {
        open()
        tap(button(Label.attach), "the plus button")
        tap(button(Label.toolsTile), "the Tools tile")
        waitFor(text(Label.toolsScreen), "the Tools screen")
        for (row, level) in zip(Label.toolRows.prefix(3), [Label.levelAsk, Label.levelAlways, Label.levelNever]) {
            let rowElement = app.descendants(matching: .any)[row].firstMatch
            waitFor(rowElement, "the \"\(row)\" row")
            let choice = app.buttons.matching(NSPredicate(format: "label == %@", level)).element(boundBy: Label.toolRows.firstIndex(of: row)!)
            tap(choice, "\"\(level)\" for \(row)")
        }
        pause(1)
        shot("10-tools")
    }

    /// Every chat title in the open sidebar or search results is one demo mode made: none of the phone's own. A
    /// title that is not is never printed; the run just stops.
    private func assertOnlyPreparedChats() {
        let titles = app.descendants(matching: .any).matching(NSPredicate(format: "label != '' AND label != 'Tsunami'")).allElementsBoundByIndex
            .filter { $0.frame.height >= 40 && $0.frame.height <= 80 && $0.frame.width > 200 && $0.elementType != .button && $0.elementType != .textField }
            .map(\.label)
        let strange = titles.filter { label in !preparedTitles.contains { label.contains($0) } && !["Pinned", "Recents", "New Chat", "New session", "Today", "Yesterday"].contains { label.hasPrefix($0) } }
        if !strange.isEmpty && !practice { fail("\(strange.count) item(s) in the list are not demo chats, so the demo store is not isolating. Nothing is printed here; look at the phone, not at pictures.") }
    }

    /// Run first (dev/pictures.sh does): nothing is saved. The demo store opens with only its own chats, and the models
    /// the pictures need are on the phone.
    func testPreflight() {
        open()
        tap(button(Label.chats), "the Chats button")
        waitFor(button(Label.newSession), "the sidebar", timeout: 10)
        waitFor(app.descendants(matching: .any)["Three days in Lisbon"].firstMatch, "the demo store's prepared chats (is demo mode on?)")
        assertOnlyPreparedChats()
        button(Label.newSession).tap()
        tap(button(startingWith: Label.modelPill), "the model pill")
        waitFor(text(Label.selectModel), "the Select model sheet")
        pause(2)
        func close() { if button("Close").exists { button("Close").tap(); pause(0.8) } }
        var missing: [String] = []
        for name in ["Qwen 4 35B A3B", "LFM 3 1.7B"] where !any(containing: name).exists { missing.append(name) }
        if !missing.isEmpty && !practice { fail("Not downloaded on the phone (in this build): \(missing.joined(separator: ", ")). Download them first.") }
        // One short real reply from each original, with the App Store build itself, in demo mode: proof that both load and
        // answer. The first with the chat model, the second in a new session with LFM 3.
        close()
        type("Say hello in one short sentence.")
        send(timeout: 1200)
        tap(button(Label.chats), "the Chats button")
        tap(button(Label.newSession), "New session")
        tap(button(startingWith: Label.modelPill), "the model pill")
        waitFor(text(Label.selectModel), "the Select model sheet")
        tap(any(containing: "LFM 3 1.7B"), "the LFM 3 row")
        wait("the chat to use LFM 3", timeout: 600) { self.button(startingWith: Label.modelPill).label.contains("LFM") }
        type("Say hello in one short sentence.")
        send(timeout: 1200)
        // And the GPU tuning of the chat model's automatic setting is done, which picture 4 needs.
        close()
        tap(button(Label.chats), "the Chats button")
        tap(button(Label.newSession), "New session")
        tap(button(startingWith: Label.modelPill), "the model pill")
        if !practice {
            tap(any(containing: "Qwen 4 35B A3B"), "the Qwen row")
            wait("the chat to use Qwen", timeout: 900) { self.button(startingWith: Label.modelPill).label.contains("Qwen") }
            reachProfileEditor()
            if !tunedProfileShown() { return fail("The chat model's GPU tuning is not done (Default shows Tune). Tune it first (the Tune button in the profile page), then run again.") }
        }
        print("DEMO-PREFLIGHT ok")
    }
}
