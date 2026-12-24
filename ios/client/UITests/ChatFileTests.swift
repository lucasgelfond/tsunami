import XCTest

/// The chats on disk, in a folder of the test's own that it can read, lock and damage.
extension ChatModelTests {
    func chatsFolder() throws -> URL {
        let folder = URL(fileURLWithPath: "/tmp/tsunami-chats-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock {
            try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder.path)
            try? FileManager.default.removeItem(at: folder)
        }
        return folder
    }
    private func file(_ folder: URL) -> URL { folder.appendingPathComponent("tsunami_chats.json") }
    private func writeQwenChat(_ folder: URL) throws {
        let chat: [String: Any] = ["id": "one", "title": "Before the swap", "updatedAt": 1, "modelId": Self.qwen, "messages": []]
        try JSONSerialization.data(withJSONObject: [chat]).write(to: file(folder))
    }
    private func model(_ folder: URL) -> String? {
        let chats = (try? JSONSerialization.jsonObject(with: Data(contentsOf: file(folder)))) as? [[String: Any]]
        return chats?.first { $0["id"] as? String == "one" }?["modelId"] as? String
    }
    /// A normal start in the state after the swap: the original whole, the uncensored file gone.
    private func startAfterTheSwap(_ folder: URL) {
        open(chats: nil, maskMove: false, more: ["TSUNAMI_CHATS_FOLDER": folder.path, "TSUNAMI_ADD_FILES": Self.originalParts, "TSUNAMI_REMOVE_FILES": Self.uncensoredFile + "," + Self.missingFile])
        XCTAssertTrue(input.waitForExistence(timeout: 15))
        sleep(2)
    }

    func testTheMoveReachesTheDiskAndHappensOnce() throws {
        let folder = try chatsFolder()
        try writeQwenChat(folder)
        startAfterTheSwap(folder)
        XCTAssertTrue(model(folder)?.contains("unsloth") == true, "on the disk: \(model(folder) ?? "nothing")")
        app.terminate()
        startAfterTheSwap(folder)
        XCTAssertTrue(model(folder)?.contains("unsloth") == true, "after a second start: \(model(folder) ?? "nothing")")
        app.terminate()
        // Once: a chat that is given to the uncensored one later stays with it.
        try writeQwenChat(folder)
        startAfterTheSwap(folder)
        XCTAssertEqual(model(folder), Self.qwen)
    }

    func testAMoveThatWasNotSavedIsTriedAgain() throws {
        let folder = try chatsFolder()
        try writeQwenChat(folder)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: folder.path)
        startAfterTheSwap(folder)
        app.terminate()
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder.path)
        XCTAssertEqual(model(folder), Self.qwen, "the folder was not locked, so this tests nothing")
        startAfterTheSwap(folder)
        XCTAssertTrue(model(folder)?.contains("unsloth") == true, "on the disk: \(model(folder) ?? "nothing")")
    }

    func testAFileThatCanNotBeReadIsKept() throws {
        let folder = try chatsFolder()
        let damaged = Data("[{\"id\": \"one\", \"title\": \"cut off in the mid".utf8)
        try damaged.write(to: file(folder))
        open(chats: nil, more: ["TSUNAMI_CHATS_FOLDER": folder.path])
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS 'They are kept on this iPhone'")).firstMatch.waitForExistence(timeout: 15), "nothing is said about it")
        send("What is tea?")
        eventually("the new chat is saved") { ((try? JSONSerialization.jsonObject(with: Data(contentsOf: self.file(folder)))) as? [Any])?.isEmpty == false }
        let copies = try FileManager.default.contentsOfDirectory(atPath: folder.path).filter { $0.contains("unreadable") }
        XCTAssertEqual(copies.count, 1, "\(copies)")
        XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent(try XCTUnwrap(copies.first))), damaged)
    }
}
