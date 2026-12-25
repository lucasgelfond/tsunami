import XCTest

/// Quants and profiles against dev/sim/engine.py, which also stands in for Hugging Face: the model on the phone has seven
/// more quants there, two of them too big for it, and one, Q3_K_XL, with room for 32K of context but not for 64K.
final class QuantTests: XCTestCase {
    private let qwen = "qwen4-35b-a3b-uncensored-iq2_xs"
    private let engine = URL(string: "http://127.0.0.1:\(Engine.port)")!
    private var app: XCUIApplication!

    override func tearDown() { app?.terminate(); super.tearDown() }

    private func call(_ path: String, body: [String: Any]? = nil) -> Any? {
        var request = URLRequest(url: engine.appendingPathComponent(path))
        if let body {
            request.httpMethod = "POST"
            request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        var result: Any?
        let done = expectation(description: path)
        URLSession.shared.dataTask(with: request) { data, _, _ in
            result = data.flatMap { try? JSONSerialization.jsonObject(with: $0) }
            done.fulfill()
        }.resume()
        wait(for: [done], timeout: 10)
        return result
    }
    private func events(_ name: String) -> [[String: Any]] { ((call("sim/log") as? [[String: Any]]) ?? []).filter { $0["event"] as? String == name } }
    private var loads: [String] { events("load").compactMap { $0["model"] as? String } }

    private func eventually(_ what: String, timeout: TimeInterval = 25, file: StaticString = #filePath, line: UInt = #line, _ check: () -> Bool) {
        let end = Date().addingTimeInterval(timeout)
        while !check() {
            if Date() > end { return XCTFail("never: \(what)", file: file, line: line) }
            Thread.sleep(forTimeInterval: 0.2)
        }
    }

    /// Model settings, by taps from the chat, with no profiles saved.
    private func open(_ more: [String: String] = [:], planSeconds: Double = 0.2) {
        continueAfterFailure = false
        _ = call("sim/reset", body: ["load_seconds": 0.3, "plan_seconds": planSeconds])
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", qwen, "-tsunami_load_deaths", "0", "-tsunami_speed_estimates", "none", "-tsunami_estimates_planner", "1",
                               "-tsunami_chat_speeds", "none", "-tsunami_planned_speeds", "none", "-tsunami_failed_estimates", "()"]
        app.launchEnvironment = ["TSUNAMI_CHATS": "[]", "TSUNAMI_FORGET_PROFILES": "1", "TSUNAMI_HUB": engine.appendingPathComponent("hub").absoluteString,
                                 "TSUNAMI_DOWNLOADS": engine.appendingPathComponent("models").absoluteString].merging(more) { $1 }
        app.launchOnPort()
        eventually("the launch load") { loads == [qwen] }
        // The line over the composer goes when the model is ready: the chat is redrawn then.
        eventually("the model is ready") { !text(containing: "Loading").exists && !text(containing: "ready…").exists }
        openSettings()
    }
    private func openSettings() {
        let pill = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Model: '")).firstMatch
        XCTAssertTrue(pill.waitForExistence(timeout: 10))
        pill.tap()
        // The first launch after the simulator starts can drop a tap.
        if !app.buttons["Model settings"].waitForExistence(timeout: 5) { pill.tap() }
        XCTAssertTrue(app.buttons["Model settings"].waitForExistence(timeout: 5))
        app.buttons["Model settings"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5))
    }

    private func element(_ id: String) -> XCUIElement { app.descendants(matching: .any).matching(identifier: id).firstMatch }
    private func profile(_ name: String, _ quant: String) -> XCUIElement { element("profile-\(name)-\(quant)") }
    private func text(containing words: String) -> XCUIElement { app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", words)).firstMatch }
    private func button(containing words: String) -> XCUIElement { app.buttons.matching(NSPredicate(format: "label CONTAINS %@", words)).firstMatch }
    private var quantButton: XCUIElement { app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Quant: '")).firstMatch }

    /// Default's page, once every quant is planned.
    private func openDefault() {
        profile("Default", "IQ2_XS").tap()
        XCTAssertTrue(quantButton.waitForExistence(timeout: 10))
        eventually("every quant planned") { app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'Planned'")).firstMatch.exists }
    }
    private func pick(_ quant: String) {
        quantButton.tap()
        // The simulator can drop a tap.
        if !element("quant-\(quant)").waitForExistence(timeout: 5) { quantButton.tap() }
        XCTAssertTrue(element("quant-\(quant)").waitForExistence(timeout: 5))
        element("quant-\(quant)").coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.5)).tap()
        XCTAssertTrue(app.buttons["Quant: \(quant)"].waitForExistence(timeout: 5))
    }
    private func shot(_ name: String) {
        let picture = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        picture.name = name
        picture.lifetime = .keepAlways
        add(picture)
    }

    func testModelSettingsListsTheProfilesUnderTheirModel() {
        open()
        shot("model-settings")
        XCTAssertTrue(app.staticTexts["Model settings"].exists)
        let row = profile("Default", "IQ2_XS")
        XCTAssertTrue(row.exists)
        XCTAssertTrue(row.isSelected, "the one in use is marked")
        let quant = row.staticTexts["IQ2_XS"], name = row.staticTexts["Default"], context = app.staticTexts["Context"].firstMatch
        XCTAssertLessThan(name.frame.maxX, quant.frame.minX)
        XCTAssertLessThan(quant.frame.minX, context.frame.minX)
        // Sizes are for the Storage page and the list of quants.
        let edge = app.staticTexts["Recommended"].frame.minY
        let sizes = app.staticTexts.matching(NSPredicate(format: "label MATCHES '.*[0-9] Gi?B.*'")).allElementsBoundByIndex.filter { $0.frame.maxY < edge }
        XCTAssertEqual(sizes.map(\.label), [])
        row.tap()
        XCTAssertTrue(app.staticTexts["GPU tuning"].waitForExistence(timeout: 5))
    }

    func testTheControlsAndTheListOfQuants() {
        open()
        openDefault()
        shot("profile")
        let experts = app.staticTexts["Experts in memory"], context = app.staticTexts.matching(identifier: "Context").allElementsBoundByIndex.last!
        XCTAssertLessThan(quantButton.frame.midY, experts.frame.midY)
        XCTAssertLessThan(experts.frame.midY, context.frame.midY)
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label MATCHES '\\\\([0-9]+%\\\\)'")).firstMatch.exists, "the share of the experts is in parentheses")
        // The quant stands over the figures below it.
        let less = app.buttons["Less: Context"].frame, more = app.buttons["More: Context"].frame
        XCTAssertEqual(quantButton.frame.midX, (less.midX + more.midX) / 2, accuracy: 1.5)
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'total'")).firstMatch.exists)
        // Each of the others was planned once, and none was downloaded.
        let planned = events("estimate").compactMap { $0["quant"] as? String }
        XCTAssertEqual(planned.sorted(), ["IQ1_S", "IQ2_S", "IQ2_XXS", "IQ3_XXS", "IQ4_XS", "Q3_K_XL", "Q8_0"])
        XCTAssertEqual(events("download").count, 0)

        quantButton.tap()
        XCTAssertTrue(app.staticTexts["2 more are too big for this iPhone"].waitForExistence(timeout: 5))
        shot("quants")
        XCTAssertFalse(element("quant-Q8_0").exists)
        XCTAssertTrue(app.staticTexts["Size"].exists)
        XCTAssertTrue(text(containing: "23 MB").exists)
        XCTAssertTrue(element("quant-IQ2_XS").isSelected)
        // Up to 64K was asked for: the heaviest has room for 32K.
        XCTAssertTrue(element("quant-Q3_K_XL").staticTexts["32K"].exists)
        XCTAssertTrue(element("quant-IQ1_S").staticTexts["64K"].exists)
    }

    /// By size the stand-in has IQ1_S, IQ2_XXS, IQ2_S, IQ3_XXS, Q3_K_XL, IQ4_XS and Q8_0, then the phone's own IQ2_XS.
    func testTheNearestQuantIsPlannedFirstUntilAnotherIsChosen() {
        open(planSeconds: 8) // long enough to choose another while the first three are planned
        profile("Default", "IQ2_XS").tap()
        eventually("the count") { text(containing: "of 9 quants)").exists }
        shot("planning-others")
        pick("IQ1_S")
        shot("skeletons")
        eventually("every quant planned", timeout: 60) { events("estimate").count == 7 }
        let planned = events("estimate").compactMap { $0["quant"] as? String }
        XCTAssertEqual(Set(planned.prefix(3)), ["Q8_0", "IQ4_XS", "Q3_K_XL"], "the three nearest")
        XCTAssertLessThan(planned.firstIndex(of: "IQ1_S")!, planned.firstIndex(of: "IQ2_XXS")!)
        XCTAssertEqual(Set(planned).count, 7, "each once")
        eventually("the count is gone") { !text(containing: "quants)").exists }
    }

    func testOneClockWorksOutTheSpeedOfEveryQuant() {
        open(planSeconds: 2)
        button(containing: "Add other models").tap()
        let clocks = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Estimate speed of ' AND NOT label CONTAINS 'every quant'"))
        let all = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Estimate speed of every quant of '")).firstMatch
        XCTAssertTrue(all.waitForExistence(timeout: 10))
        shot("clocks")
        let clock = clocks.firstMatch, before = clocks.count
        XCTAssertEqual(all.frame.maxX, clock.frame.maxX, accuracy: 1, "over the clocks")
        XCTAssertEqual(clock.frame.maxX, app.staticTexts["~tok/s"].frame.maxX, accuracy: 1.5, "level with the column")
        all.tap()
        eventually("every quant of the card is working") { clocks.count < before && !all.label.isEmpty }
        shot("clocks-running")
        eventually("the speeds") { !app.descendants(matching: .any)["Calculating speed"].exists }
        shot("clocks-done")
    }

    func testMinusAndPlusGoToTheNextQuantThatFits() {
        open()
        openDefault()
        app.buttons["Less: Quant"].tap()
        XCTAssertTrue(app.buttons["Quant: Q3_K_XL"].waitForExistence(timeout: 5), "the two that are too big are passed over")
        shot("next-quant")
        app.buttons["More: Quant"].tap()
        XCTAssertTrue(app.buttons["Quant: IQ2_XS"].waitForExistence(timeout: 5))
    }

    /// Plans are kept on the phone: another start of the app asks the engine for none.
    func testPlansAreKeptAcrossLaunches() {
        open()
        openDefault()
        app.terminate()
        let before = events("estimate").count
        app.launchEnvironment["TSUNAMI_FORGET_PROFILES"] = nil
        app.launchArguments = ["-tsunami_selected_model", qwen, "-tsunami_load_deaths", "0"]
        app.launchOnPort()
        eventually("the second launch load") { loads.count == 2 }
        openSettings()
        openDefault()
        app.buttons["Less: Quant"].tap()
        XCTAssertTrue(app.buttons["Quant: Q3_K_XL"].waitForExistence(timeout: 5))
        XCTAssertEqual(events("estimate").count, before)
    }

    func testAQuantIsChosenWithoutDownloadingItAndTheButtonsSayWhatTheyDo() {
        open()
        openDefault()
        XCTAssertTrue(app.buttons["Save"].exists)
        XCTAssertTrue(app.buttons["Save and set default"].exists)
        let tuning = app.staticTexts["GPU tuning"].frame.minY
        pick("Q3_K_XL")
        XCTAssertTrue(app.buttons["Download and save"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["Download, save and set default"].exists)
        XCTAssertFalse(app.buttons["Save"].exists)
        XCTAssertEqual(app.staticTexts["GPU tuning"].frame.minY, tuning, "the page does not move for a quant that is not here")
        XCTAssertTrue(app.staticTexts["32K"].exists, "less context, where 64K does not fit")
        XCTAssertFalse(text(containing: "Lowered").exists)
        shot("bigger-quant")
        // A smaller one has room for what was asked for at first.
        pick("IQ1_S")
        XCTAssertTrue(app.staticTexts["64K"].exists)
        pick("IQ2_XS")
        XCTAssertTrue(app.buttons["Save"].waitForExistence(timeout: 5))
        XCTAssertEqual(events("download").count, 0, "looking downloads nothing")
        // Left without saving, nothing stays.
        app.buttons["Back"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 5))
        XCTAssertFalse(profile("New profile", "IQ2_XS").exists)
        // What the page planned stands on the row.
        XCTAssertTrue(profile("Default", "IQ2_XS").staticTexts["64K"].exists)
    }

    func testADrafterIsChosenDownloadedAndTimed() {
        let small = "drafter-tsunami/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
        let coreML = "drafter-tsunami/Qwen4-35B-A3B-DFlash2-CoreML/drafter.mlpackage"
        open()
        openDefault()
        app.buttons["Drafter: None"].tap()
        XCTAssertTrue(element(small).waitForExistence(timeout: 10))
        XCTAssertTrue(app.staticTexts["Neural Engine (CoreML)"].exists)
        XCTAssertTrue(app.staticTexts["GPU"].exists)
        XCTAssertTrue(element(coreML).exists)
        XCTAssertFalse(app.staticTexts["~+40%"].exists, "its maker's figure is not ours")
        XCTAssertFalse(text(containing: "someone").exists, "another app's Core ML files are not offered")
        let large = element("drafter-magnitudedev/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf")
        XCTAssertFalse(large.isEnabled, "there is no room for it: shown, but off")
        XCTAssertTrue(element(small).isEnabled)
        large.coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.5)).tap()
        XCTAssertTrue(element("drafter-none").isSelected, "a tap does not choose it")
        shot("drafters")
        element(small).coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.5)).tap()
        XCTAssertTrue(app.buttons["Drafter: DFlash 2 (4-bit, GPU)"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Drafter"].firstMatch.exists)
        shot("drafter-chosen")
        XCTAssertTrue(app.buttons["Download and save"].exists)

        app.buttons["Drafter: DFlash 2 (4-bit, GPU)"].tap()
        let download = element(small).buttons.matching(NSPredicate(format: "label BEGINSWITH 'Download '")).firstMatch
        XCTAssertTrue(download.waitForExistence(timeout: 5))
        let clock = app.buttons["Time DFlash 2 (4-bit, GPU)"]
        XCTAssertFalse(clock.exists, "nothing is downloaded only to time it")
        download.tap()
        XCTAssertTrue(clock.waitForExistence(timeout: 20), "on the phone, it can be timed")
        clock.tap()
        let measured = element(small).staticTexts.matching(NSPredicate(format: "label MATCHES '\\\\+[0-9]+%'")).firstMatch
        XCTAssertTrue(measured.waitForExistence(timeout: 60))
        shot("drafter-timed")
        let drafted = events("load").map { $0["drafts"] as? Bool ?? false }
        XCTAssertEqual(Array(drafted.dropFirst().prefix(2)), [false, true], "without it, then with it")
    }

    func testDownloadSavesTheProfileAndLeavesTheDefault() {
        open()
        openDefault()
        pick("IQ2_S")
        app.buttons["Download and save"].tap()
        XCTAssertTrue(app.staticTexts["Your models"].waitForExistence(timeout: 15), "the page closes")
        XCTAssertTrue(profile("New profile", "IQ2_S").waitForExistence(timeout: 5))
        XCTAssertTrue(text(containing: "Downloading").waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label MATCHES 'Downloading [0-9]+%'")).firstMatch.exists)
        shot("downloading")
        XCTAssertTrue(profile("Default", "IQ2_S").waitForExistence(timeout: 20), "downloaded")
        XCTAssertFalse(text(containing: "Downloading").exists)
        sleep(2)
        XCTAssertTrue(profile("Default", "IQ2_XS").isSelected, "the default is as it was")
        XCTAssertEqual(loads, [qwen])
    }

    func testDownloadAndSetDefaultSwitchesOnceItIsHere() {
        open()
        openDefault()
        pick("IQ2_S")
        app.buttons["Download, save and set default"].tap()
        XCTAssertTrue(profile("New profile", "IQ2_S").waitForExistence(timeout: 15))
        XCTAssertTrue(profile("Default", "IQ2_XS").isSelected, "until then the old one is used")
        eventually("the new quant loaded") { loads.count == 2 && loads[1].hasSuffix("IQ2_S.gguf") }
        eventually("the mark moved") { profile("New profile", "IQ2_S").isSelected }
        XCTAssertFalse(profile("Default", "IQ2_XS").isSelected)
        shot("new-default")
        // One row for the model in the sheet, whatever quants it has.
        app.buttons["Back"].tap()
        XCTAssertTrue(app.staticTexts["Select model"].waitForExistence(timeout: 5))
        XCTAssertEqual(app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Qwen 4 35B A3B'")).count, 1)
        shot("select-model")
    }

    func testTheArrowInTheListDownloadsWithoutChoosing() {
        open()
        openDefault()
        quantButton.tap()
        let row = element("quant-IQ1_S")
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        row.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Download '")).firstMatch.tap()
        XCTAssertTrue(row.buttons.matching(NSPredicate(format: "label ENDSWITH 'Stop'")).firstMatch.waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Size"].exists, "the list stays open")
        XCTAssertTrue(element("quant-IQ2_XS").isSelected)
        eventually("the tick") { row.descendants(matching: .any).matching(NSPredicate(format: "label == 'Downloaded'")).firstMatch.exists }
        XCTAssertEqual(loads, [qwen])
    }

    func testStorageKeepsTheProfilesOfAQuantItRemoves() {
        open()
        openDefault()
        pick("IQ2_S")
        app.buttons["Download and save"].tap()
        XCTAssertTrue(profile("Default", "IQ2_S").waitForExistence(timeout: 30))
        app.buttons["Back"].tap()
        app.buttons["Close"].tap()
        XCTAssertTrue(app.staticTexts["Select model"].waitForNonExistence(timeout: 5))
        app.buttons["Chats"].tap()
        app.buttons["Storage"].tap()
        let remove = app.buttons.matching(NSPredicate(format: "label == 'Remove Qwen 4 35B A3B IQ2_S'")).firstMatch
        XCTAssertTrue(remove.waitForExistence(timeout: 10))
        XCTAssertTrue(app.descendants(matching: .any).matching(NSPredicate(format: "identifier BEGINSWITH 'total-'")).firstMatch.exists, "two quants have a total")
        shot("storage")
        remove.tap()
        XCTAssertTrue(app.alerts.staticTexts["Frees 26 MB. New profile uses it. It stays, and needs it downloaded again."].waitForExistence(timeout: 5))
        shot("storage-remove")
        app.alerts.buttons["Remove"].tap()
        XCTAssertTrue(remove.waitForNonExistence(timeout: 5))
        XCTAssertFalse(app.descendants(matching: .any).matching(NSPredicate(format: "identifier BEGINSWITH 'total-'")).firstMatch.exists)
        app.buttons["Back"].tap()
        XCTAssertTrue(app.buttons["Storage"].waitForExistence(timeout: 5))
        app.coordinate(withNormalizedOffset: CGVector(dx: 0.97, dy: 0.5)).tap()
        sleep(1)
        openSettings()
        XCTAssertTrue(profile("New profile", "IQ2_S").staticTexts["Not downloaded"].waitForExistence(timeout: 5))
        XCTAssertFalse(profile("Default", "IQ2_S").exists)
        // It opens on its quant, to download it again.
        profile("New profile", "IQ2_S").tap()
        XCTAssertTrue(app.buttons["Quant: IQ2_S"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["Download and save"].exists)
    }
}
