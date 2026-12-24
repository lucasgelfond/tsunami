import XCTest

// The Storage page against the stand-in engine. Its figures and the cache's rules are unit tests (UnitTests/StorageTests.swift).

/// The page, in the simulator.
final class StoragePageTests: XCTestCase {
    private var app: XCUIApplication!

    private func open(_ environment: [String: String]) {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchEnvironment = environment
        app.launch()
    }

    private func element(_ id: String) -> XCUIElement { app.descendants(matching: .any).matching(identifier: id).firstMatch }
    private let inkling = "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"

    func testTheGearInTheSidebarOpensStorage() {
        open([:])
        app.buttons["Chats"].tap()
        let gear = app.buttons["Storage"]
        XCTAssertTrue(gear.waitForExistence(timeout: 5))
        XCTAssertEqual(gear.frame.width, 48, accuracy: 1)
        XCTAssertLessThan(gear.frame.minX, app.buttons["Search chats"].frame.minX, "to the left of search")
        gear.tap()
        XCTAssertTrue(app.staticTexts["Application cache"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Models"].exists)
        XCTAssertTrue(element("storage-used").exists)
        app.buttons["Back"].tap()
        XCTAssertTrue(app.buttons["New session"].waitForExistence(timeout: 5))
    }

    func testRemoveAsksFirstAndThenRemovesTheModel() {
        open(["TSUNAMI_SCREEN": "storage", "TSUNAMI_ADD_FILES": inkling, "TSUNAMI_STORAGE_RESET": "1"])
        let remove = element("remove-inkling-2-mini-q2_k_xl")
        XCTAssertTrue(remove.waitForExistence(timeout: 10))
        let before = element("storage-used").label
        remove.tap()
        XCTAssertTrue(app.alerts.firstMatch.waitForExistence(timeout: 5), "asks first")
        XCTAssertTrue(app.alerts.staticTexts.matching(NSPredicate(format: "label CONTAINS 'download it again'")).firstMatch.exists)
        app.alerts.buttons["Cancel"].tap()
        XCTAssertTrue(remove.exists, "a no removes nothing")
        remove.tap()
        app.alerts.buttons["Remove"].tap()
        XCTAssertTrue(remove.waitForNonExistence(timeout: 5), "the row is gone")
        XCTAssertNotEqual(element("storage-used").label, before)
        // And the file is.
        app.terminate()
        open(["TSUNAMI_SCREEN": "storage"])
        XCTAssertTrue(element("storage-used").waitForExistence(timeout: 10))
        XCTAssertFalse(element("remove-inkling-2-mini-q2_k_xl").exists)
    }

    func testClearAsksFirstAndThenEmptiesTheCache() {
        open(["TSUNAMI_SCREEN": "storage", "TSUNAMI_STORAGE_RESET": "1", "TSUNAMI_STORAGE_SEED": "artifact=18000000,state=412000000"])
        let size = element("size-artifacts")
        XCTAssertTrue(size.waitForExistence(timeout: 10))
        XCTAssertEqual(size.label, "18 MB")
        XCTAssertEqual(element("size-conversationState").label, "412 MB")
        element("clear-artifacts").tap()
        XCTAssertTrue(app.alerts.firstMatch.waitForExistence(timeout: 5), "asks first")
        app.alerts.buttons["Cancel"].tap()
        XCTAssertEqual(size.label, "18 MB", "a no clears nothing")
        element("clear-artifacts").tap()
        app.alerts.buttons["Clear"].tap()
        XCTAssertTrue(size.waitForLabel("0 MB", timeout: 5))
        XCTAssertEqual(element("size-conversationState").label, "412 MB", "the other is not touched")
        element("clear-conversationState").tap()
        app.alerts.buttons["Clear"].tap()
        XCTAssertEqual(element("size-conversationState").label, "0 MB")
    }

    func testTheInfoPopoversSayWhatTheyShould() {
        open(["TSUNAMI_SCREEN": "storage", "TSUNAMI_STORAGE_RESET": "1", "TSUNAMI_STORAGE_SEED": "state=1000000"])
        // (Texts over 128 characters cannot be matched by a plain label query: by predicate.)
        func text(_ words: String) -> XCUIElement { app.staticTexts.matching(NSPredicate(format: "label == %@", words)).firstMatch }
        element("info-artifacts").tap()
        XCTAssertTrue(text("Artifacts often fetch large libraries over the web. This caches them across future runs.").waitForExistence(timeout: 5))
        // A tap anywhere outside the popover closes it: on the dimming region behind it.
        app.otherElements["PopoverDismissRegion"].firstMatch.tap()
        XCTAssertTrue(text("Artifacts often fetch large libraries over the web. This caches them across future runs.").waitForNonExistence(timeout: 5), "the popover is dismissed by a tap outside it")
        element("info-conversationState").tap()
        XCTAssertTrue(text("We save the KV cache of recent conversations so that resumption is as quick as possible (ie not dependent on pre-filling the whole conversation).").waitForExistence(timeout: 5))
    }

    func testConversationStateIsHiddenWithoutItsFolder() {
        open(["TSUNAMI_SCREEN": "storage", "TSUNAMI_STORAGE_RESET": "1"])
        XCTAssertTrue(element("size-artifacts").waitForExistence(timeout: 10))
        XCTAssertFalse(element("size-conversationState").exists)
        XCTAssertFalse(app.staticTexts["Conversation state"].exists)
        app.terminate()
        open(["TSUNAMI_SCREEN": "storage", "TSUNAMI_STORAGE_RESET": "1", "TSUNAMI_STORAGE_SEED": "state=1000000"])
        XCTAssertTrue(app.staticTexts["Conversation state"].waitForExistence(timeout: 10))
    }
}

private extension XCUIElement {
    func waitForLabel(_ text: String, timeout: Double) -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end { if label == text { return true }; Thread.sleep(forTimeInterval: 0.2) }
        return label == text
    }
}

/// The artifact pages' disk cache, as WebKit really does it in the simulator: a library that may be kept for a year is loaded once,
/// then comes from disk with its server gone, in a new run of the app too; the Storage page shows its size; Clear empties it.
/// (The library is served by the stand-in, with the page's defences off, so that the page can reach it.)
final class ArtifactCacheTests: XCTestCase {
    private var app: XCUIApplication!
    override func tearDown() { app?.terminate(); super.tearDown() }

    private func element(_ id: String) -> XCUIElement { app.descendants(matching: .any).matching(identifier: id).firstMatch }
    private func engine(_ path: String, post: [String: Any]? = nil) -> Data? {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Engine.port)\(path)")!)
        if let post { request.httpMethod = "POST"; request.httpBody = try? JSONSerialization.data(withJSONObject: post); request.setValue("application/json", forHTTPHeaderField: "Content-Type") }
        var result: Data?
        let done = DispatchSemaphore(value: 0)
        URLSession.shared.dataTask(with: request) { data, _, _ in result = data; done.signal() }.resume()
        _ = done.wait(timeout: .now() + 5)
        return result
    }
    private func cdn(_ what: String) -> Int {
        let seen = (engine("/api/test/seen").flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String] }) ?? []
        return seen.filter { $0 == "CDN " + what }.count
    }

    /// A run of the page that loads the library: what it shows of it.
    private func play() -> String {
        app = XCUIApplication()
        app.launchArguments += ["-tsunami_tool_files", "always"]
        app.launchEnvironment["TSUNAMI_PAGE_TEST"] = "control"
        app.launchEnvironment["TSUNAMI_SEND"] = "Make a pagecache"
        app.launchOnPort()
        XCTAssertTrue(app.buttons["Play"].waitForExistence(timeout: 90))
        app.buttons["Play"].tap()
        XCTAssertTrue(element("artifact-full").waitForExistence(timeout: 15))
        let shown = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'lib '")).firstMatch
        XCTAssertTrue(shown.waitForExistence(timeout: 20), "the page ran")
        let end = Date().addingTimeInterval(5)
        while shown.label == "lib pending", Date() < end { Thread.sleep(forTimeInterval: 0.2) }
        let text = shown.label
        add(XCTAttachment(string: "page says '\(text)'; the stand-in saw: \((engine("/api/test/seen").flatMap { String(data: $0, encoding: .utf8) }) ?? "?")"))
        app.terminate()
        return text
    }

    private func storageSize() -> String {
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_SCREEN"] = "storage"
        app.launchOnPort()
        let size = element("size-artifacts")
        XCTAssertTrue(size.waitForExistence(timeout: 15))
        Thread.sleep(forTimeInterval: 1.5)
        return size.label
    }

    private func clear() {
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_SCREEN"] = "storage"
        app.launchOnPort()
        XCTAssertTrue(element("clear-artifacts").waitForExistence(timeout: 15))
        element("clear-artifacts").tap()
        app.alerts.buttons["Clear"].tap()
        Thread.sleep(forTimeInterval: 1.5)
    }

    func testALibraryIsKeptOnDiskAndComesBackWithItsServerGoneAndClearEmptiesIt() {
        _ = engine("/api/test/cdn/gone", post: ["gone": false])
        clear()
        let before = cdn("hit")
        XCTAssertEqual(play(), "lib loaded", "the first run loads it from the server")
        XCTAssertEqual(cdn("hit"), before + 1)
        // The size on the Storage page is that of what WebKit keeps (more than a few bytes: the library is 26 kB).
        let size = storageSize()
        XCTAssertNotEqual(size, "Unknown", "the folders of the store are found")
        XCTAssertNotEqual(size, "0 MB")
        add(XCTAttachment(string: "size after one run: \(size)"))
        app.terminate()
        // The server is gone, and the app is a new process: the page still has its library.
        _ = engine("/api/test/cdn/gone", post: ["gone": true])
        XCTAssertEqual(play(), "lib loaded", "from the disk cache, offline")
        XCTAssertEqual(cdn("hit"), before + 1, "the server was asked again")
        XCTAssertEqual(cdn("gone"), 0, "the server was asked again, and was gone")
        // Clear empties it: now the page has no library.
        clear()
        app.terminate()
        XCTAssertEqual(play(), "lib missing", "Clear removed what was kept")
        XCTAssertGreaterThan(cdn("gone"), 0, "the page asked the gone server for it")
        _ = engine("/api/test/cdn/gone", post: ["gone": false])
    }

    /// The pictures of the Storage page with what one page run left in the cache, and a look at the folders: TSUNAMI_SHOTS names a folder.
    func testPicturesOfTheStoragePageWithARealCache() throws {
        guard let folder = ProcessInfo.processInfo.environment["TSUNAMI_SHOTS"] else { throw XCTSkip("TSUNAMI_SHOTS names no folder") }
        _ = engine("/api/test/cdn/gone", post: ["gone": false])
        clear()
        XCTAssertEqual(play(), "lib loaded")
        app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_SCREEN"] = "storage"
        app.launchEnvironment["TSUNAMI_ADD_FILES"] = "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
        app.launchEnvironment["TSUNAMI_STORAGE_SEED"] = "state=412000000"
        app.launchOnPort()
        XCTAssertTrue(element("size-artifacts").waitForExistence(timeout: 15))
        sleep(2)
        func shot(_ name: String) { try? XCUIScreen.main.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: folder).appendingPathComponent(name + ".png")) }
        shot("storage")
        element("info-artifacts").tap()
        sleep(1)
        shot("info")
        // Leave the data where it is for a look at its folders (the test's own tearDown ends the app, not the data).
    }
}
