import XCTest

/// A reply that iOS ended the app under (its memory taken in the middle of a call to the files tool, on 15 Dec) was left on the
/// disk as it stood, with no sign that it was left in order, and after the next launch it showed "Editing hangglide.html" for
/// good. A reply that is in progress at a launch goes on like one that was left, or stands as stopped with what was written;
/// a call that was being written is never run half.
extension ChatModelTests {
    /// "é" as the stand-in's JSON writes it: a backslash and u00e9.
    private static let accent = "\\u00e9"
    private static let writtenLines = (1...70).map { #"Line \#($0): \"quoted\" \\ back, caf\#(accent), and some more words to fill it"# }
    /// What the stand-in sends for "longfile" as the call's arguments, from its start.
    private static let fileCall = #"{"action": "write", "name": "long-notes.md", "text": ""# + writtenLines.joined(separator: #"\n"#) + #"\n"}"#

    /// A chat whose last reply was in progress: a call to the files tool written to its 60th token, saved by the app as it goes
    /// (the app's own `cutOff` and `open`, and no `left`, which only a reply that was left in order has).
    private func chatEndedUnderACall(in folder: URL, model: String) throws {
        let tokens = 60
        // Piece 0 of the stand-in's turn is the call's name; each piece after it is four characters of its arguments.
        let arguments = String(Self.fileCall.prefix((tokens - 1) * 4))
        let call = "call_ended_under"
        let reply: [String: Any] = [
            "id": UUID().uuidString, "role": "assistant", "content": "", "reasoning": "", "tokenCount": tokens, "createdAt": 2,
            "cutOff": true,
            "toolEvents": [["id": call, "name": "files", "arguments": arguments, "output": "", "isRunning": true]],
            "steps": [["id": call, "kind": "tool", "text": call]],
            "open": ["rounds": [], "tokens": (0..<tokens).map { 1000 + $0 }, "content": "", "reasoning": "",
                     "calls": [["id": call, "name": "files", "arguments": arguments, "allowed": "Save long-notes.md?"]]],
        ]
        let chat: [String: Any] = ["id": "ended", "title": "Please longfile now", "updatedAt": 5, "modelId": model, "messages": [
            ["id": UUID().uuidString, "role": "user", "content": "Please longfile now", "reasoning": "", "toolEvents": [], "tokenCount": 0, "createdAt": 1],
            reply,
        ]]
        try JSONSerialization.data(withJSONObject: [chat]).write(to: folder.appendingPathComponent("tsunami_chats.json"))
    }

    private func savedReply(_ folder: URL) -> [String: Any]? {
        let chats = (try? JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("tsunami_chats.json")))) as? [[String: Any]] ?? []
        return (chats.first?["messages"] as? [[String: Any]])?.last
    }

    private var unfix: [String: String] {
        ProcessInfo.processInfo.environment["TSUNAMI_UNFIX"].map { ["TSUNAMI_UNFIX": $0] } ?? [:]
    }

    func testAReplyTheAppWasEndedUnderGoesOnAtTheLaunch() throws {
        let folder = try chatsFolder()
        try chatEndedUnderACall(in: folder, model: Self.qwen)
        // The model takes a while to load, as it does after a launch: the reply says what it waits for.
        open(chats: nil, load: 4, speed: 60, more: ["TSUNAMI_CHATS_FOLDER": folder.path].merging(unfix) { $1 })
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Reloading '")).firstMatch.waitForExistence(timeout: 15), "it says nothing of why it does not move")
        eventually("it is asked to go on from its 60th token", timeout: 40) { requests.contains { $0["stream"] as? Bool == true && $0["continued"] as? Int == 60 } }
        eventually("the reply ends", timeout: 120) { savedReply(folder)?["cutOff"] == nil && (savedReply(folder)?["toolEvents"] as? [[String: Any]])?.first?["isRunning"] as? Bool == false }
        let call = try XCTUnwrap((savedReply(folder)?["toolEvents"] as? [[String: Any]])?.first)
        XCTAssertEqual(call["arguments"] as? String, Self.fileCall, "not the call an uninterrupted reply writes")
        XCTAssertEqual(call["output"] as? String, "Saved long-notes.md.")
        XCTAssertNil(savedReply(folder)?["open"])
        XCTAssertFalse(app.buttons["Allow once"].exists, "the question that was answered is asked again")
    }

    /// Its model is not on the phone: nothing can go on with it, and it must not stay as writing. What was written stays, with
    /// a quiet line that the call was not saved, and the call did not run.
    func testAReplyTheAppWasEndedUnderStandsAsStoppedWhereItCannotGoOn() throws {
        let folder = try chatsFolder()
        try chatEndedUnderACall(in: folder, model: Self.missing)
        open(chats: nil, speed: 60, more: ["TSUNAMI_CHATS_FOLDER": folder.path].merging(unfix) { $1 })
        XCTAssertTrue(app.staticTexts["Not saved"].waitForExistence(timeout: 20), "it is still shown as being written")
        eventually("it is kept as stopped", timeout: 20) {
            savedReply(folder)?["open"] == nil && (savedReply(folder)?["toolEvents"] as? [[String: Any]])?.first?["isRunning"] as? Bool == false
        }
        let call = try XCTUnwrap((savedReply(folder)?["toolEvents"] as? [[String: Any]])?.first)
        XCTAssertEqual(call["refused"] as? Bool, true)
        XCTAssertEqual(call["arguments"] as? String, String(Self.fileCall.prefix(59 * 4)), "what was written is kept")
        XCTAssertEqual(savedReply(folder)?["cutOff"] as? Bool, true)
        XCTAssertTrue(requests.allSatisfy { $0["continued"] as? Int ?? 0 == 0 }, "it was asked to go on")
    }
}
