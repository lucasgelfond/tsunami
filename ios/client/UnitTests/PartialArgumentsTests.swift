import XCTest
@testable import TsunamiCore

final class PartialArgumentsTests: XCTestCase {
    func testWholeObject() {
        let r = PartialArguments.read(#"{"action":"write","name":"notes.md","text":"a\nb \"q\" \\ é 😀"}"#)
        XCTAssertTrue(r.complete)
        XCTAssertEqual(r.values["action"], "write")
        XCTAssertEqual(r.values["name"], "notes.md")
        XCTAssertEqual(r.values["text"], "a\nb \"q\" \\ é 😀")
    }

    /// Every cut of a call gives text that is a prefix of the whole text, never a half escape.
    func testEveryCutGivesAPrefixOfTheText() {
        let whole = #"{"action":"write","name":"n.md","text":"first\nsecond \"q\" \\ é 😀 end"}"#
        let final = PartialArguments.read(whole).values["text"]!
        var longest = ""
        for end in whole.unicodeScalars.indices {
            let cut = String(whole.unicodeScalars[..<end])
            let r = PartialArguments.read(cut)
            if let text = r.values["text"] {
                XCTAssertTrue(final.hasPrefix(text), "cut \(cut.count): \(text.debugDescription)")
                XCTAssertFalse(text.contains("\\u"), text)
                XCTAssertGreaterThanOrEqual(text.count, longest.count, "the text only grows")
                longest = text
            }
        }
        XCTAssertEqual(longest, String(final.dropLast(0)))
    }

    func testACutEscapeIsLeftOut() {
        XCTAssertEqual(PartialArguments.read(#"{"text":"ab\"#).values["text"], "ab")
        XCTAssertEqual(PartialArguments.read(#"{"text":"ab\u00"#).values["text"], "ab")
        XCTAssertEqual(PartialArguments.read(#"{"text":"abé"#).values["text"], "abé")
        XCTAssertEqual(PartialArguments.read(#"{"text":"ab\ud83d"#).values["text"], "ab", "a high half waits for its low half")
        XCTAssertEqual(PartialArguments.read(#"{"text":"ab\ud83d\ude"#).values["text"], "ab")
        XCTAssertEqual(PartialArguments.read(#"{"text":"ab\n"#).values["text"], "ab\n")
    }

    func testTheNameMayComeAfterTheText() {
        let early = PartialArguments.read(#"{"text":"line one\nline"#)
        XCTAssertEqual(early.values["text"], "line one\nline")
        XCTAssertNil(early.values["name"])
        let later = PartialArguments.read(#"{"text":"line one","name":"a.md"#)
        XCTAssertEqual(later.values["name"], "a.md")
        XCTAssertFalse(later.complete)
    }

    func testNothingYetGivesNothing() {
        XCTAssertEqual(PartialArguments.read(""), .init())
        XCTAssertEqual(PartialArguments.read("{"), .init())
        XCTAssertEqual(PartialArguments.read(#"{"te"#), .init(), "half a key is no key")
        XCTAssertEqual(PartialArguments.read(#"{"text""#), .init())
        XCTAssertEqual(PartialArguments.read(#"{"text":"#), .init())
        XCTAssertEqual(PartialArguments.read(#"{"text":""#).values["text"], "")
        XCTAssertEqual(PartialArguments.read("not json"), .init())
    }

    func testOtherValues() {
        let r = PartialArguments.read(#"{"count":12,"flag":true,"list":[1,"a]",2],"nested":{"a":"}"},"text":"x"}"#)
        XCTAssertEqual(r.values["count"], "12")
        XCTAssertEqual(r.values["flag"], "true")
        XCTAssertEqual(r.values["list"], #"[1,"a]",2]"#)
        XCTAssertEqual(r.values["nested"], #"{"a":"}"}"#)
        XCTAssertEqual(r.values["text"], "x")
        XCTAssertTrue(r.complete)
    }
}

/// The pieces Qwen 4's own parser sent for a write call of the app's `files` tool, as the app receives them
/// (dev/sim/fixtures/qwen4-files-write.json, made by Magnitude's real output stream).
final class RealPiecesTests: XCTestCase {
    private struct Piece: Decodable { let event: String; let fragment: String?; let after_tokens: Int }
    private struct Fixture: Decodable { let pieces: [Piece] }

    private func fixture() throws -> [Piece] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("dev/sim/fixtures/qwen4-files-write.json"))
        return try JSONDecoder().decode(Fixture.self, from: data).pieces
    }

    /// After how many tokens the card is there, with its name, and with its first text; and that the text then grows.
    func testTheCardShowsAsSoonAsTheCallIsAWriteAndTheTextGrowsWithEachPiece() throws {
        var arguments = ""
        var appeared: Int?, named: Int?, texted: Int?
        var lengths: [Int] = []
        for piece in try fixture() where piece.event == "arguments" {
            arguments += piece.fragment ?? ""
            guard let shown = ToolWriting.parts(tool: "files", arguments: arguments) else { continue }
            if appeared == nil { appeared = piece.after_tokens }
            if named == nil, shown.title == "notes.md" { named = piece.after_tokens }
            if texted == nil, !shown.text.isEmpty { texted = piece.after_tokens }
            if texted != nil { lengths.append(shown.text.count) }
        }
        let a = try XCTUnwrap(appeared), n = try XCTUnwrap(named), t = try XCTUnwrap(texted)
        print("REAL-PIECES: card after \(a) tokens, named after \(n), first text after \(t)")
        XCTAssertLessThanOrEqual(a, 24, "the card is there when the call is known to be a write (the model has said \"wr\")")
        XCTAssertGreaterThan(t - a, 10, "and well before the first text, which takes a slow model seconds")
        XCTAssertLessThan(a, n); XCTAssertLessThan(n, t)
        XCTAssertEqual(lengths, lengths.sorted(), "the text only grows")
        let grew = zip(lengths, lengths.dropFirst()).filter { $0 < $1 }.count
        XCTAssertGreaterThan(Double(grew) / Double(max(lengths.count - 1, 1)), 0.9, "and grows with nearly every piece")
    }

    func testNothingFlickersForAListOrARead() {
        for action in ["list", "read"] {
            var arguments = ""
            for part in ["{", "\"action\":\"", String(action.prefix(2)), String(action.dropFirst(2)), "\"", ",\"name\":\"a.md\"", "}"] {
                arguments += part
                XCTAssertNil(ToolWriting.parts(tool: "files", arguments: arguments), "\(action): \(arguments)")
            }
        }
        XCTAssertNil(ToolWriting.parts(tool: "files", arguments: ""))
        XCTAssertNil(ToolWriting.parts(tool: "files", arguments: "{"))
        XCTAssertNil(ToolWriting.parts(tool: "web_search", arguments: #"{"query":"x"}"#))
    }

    func testOtherNamesAndAnActionLeftOutStillShowTheText() {
        XCTAssertEqual(ToolWriting.parts(tool: "files", arguments: #"{"action":"write","filename":"a.md","content":"hi"#), .init(title: "a.md", old: nil, text: "hi"))
        XCTAssertEqual(ToolWriting.parts(tool: "files", arguments: #"{"action":"write","name":"hangglider.html","old":"<!DOCTYPE html>"#), .init(title: "hangglider.html", old: nil, text: "<!DOCTYPE html>"))
        XCTAssertEqual(ToolWriting.parts(tool: "files", arguments: #"{"path":"b.md","text":"no action"#), .init(title: "b.md", old: nil, text: "no action"))
        XCTAssertNil(ToolWriting.parts(tool: "files", arguments: #"{"path":"b.md"#), "a name alone is not a write")
        XCTAssertEqual(ToolWriting.parts(tool: "files", arguments: #"{"action":"edit","name":"c.md","old":"x","text":"y"#), .init(title: "c.md", old: "x", text: "y"))
        XCTAssertEqual(ToolWriting.parts(tool: "run_javascript", arguments: ""), .init(title: "Code", old: nil, text: ""), "code, from the first piece of its call")
        XCTAssertEqual(ToolWriting.parts(tool: "run_javascript", arguments: #"{"source":"let a"#)?.text, "let a")
    }
}

final class ResolveTests: XCTestCase {
    func testTheNamesAModelMayUseAreTheNamesOfTheTool() {
        let r = ToolWriting.resolve(["filename": "a.md", "content": "hi"])
        XCTAssertEqual(r, .init(action: "write", name: "a.md", text: "hi", old: "", code: ""))
        XCTAssertEqual(ToolWriting.resolve(["path": "b.md", "body": "x", "action": "write"]).name, "b.md")
        XCTAssertEqual(ToolWriting.resolve(["action": "write", "name": "hangglider.html", "old": "<html></html>"]), .init(action: "write", name: "hangglider.html", text: "<html></html>", old: "", code: ""))
        XCTAssertEqual(ToolWriting.resolve(["source": "1+1"]).code, "1+1")
    }

    func testAMissingActionWithTextIsAWriteAndWithOldAnEdit() {
        XCTAssertEqual(ToolWriting.resolve(["name": "a.md", "text": "hi"]).action, "write")
        XCTAssertEqual(ToolWriting.resolve(["name": "a.md", "old": "x", "text": "y"]).action, "edit")
        XCTAssertEqual(ToolWriting.resolve(["name": "a.md", "old": "x"]).action, "edit")
        XCTAssertEqual(ToolWriting.resolve(["name": "a.md"]).action, "", "a name alone is nothing")
        XCTAssertEqual(ToolWriting.resolve([:]).action, "")
    }

    func testWhatItSaysIsKeptAndOnlyKnownWordsAreMapped() {
        for action in ["list", "read", "write", "edit"] { XCTAssertEqual(ToolWriting.resolve(["action": action, "text": "t"]).action, action) }
        XCTAssertEqual(ToolWriting.resolve(["action": "Write ", "text": "t"]).action, "write")
        XCTAssertEqual(ToolWriting.resolve(["action": "create", "text": "t"]).action, "write")
        XCTAssertEqual(ToolWriting.resolve(["action": "replace", "old": "a", "text": "t"]).action, "edit")
        // An action that is none of these, even with text, is not guessed at: the tool says that there is no such action.
        XCTAssertEqual(ToolWriting.resolve(["action": "delete", "name": "a.md", "text": "t"]).action, "delete")
        XCTAssertEqual(ToolWriting.resolve(["action": "append", "name": "a.md", "text": "t"]).action, "append", "an append is not a write: it would replace")
    }
}

final class AreaRulesTests: XCTestCase {
    func testFollowsWithinAFewPointsOfTheEnd() {
        XCTAssertTrue(AreaRules.follows(offsetY: 100, contentHeight: 300, viewHeight: 200))
        XCTAssertTrue(AreaRules.follows(offsetY: 80, contentHeight: 300, viewHeight: 200))
        XCTAssertFalse(AreaRules.follows(offsetY: 60, contentHeight: 300, viewHeight: 200))
        XCTAssertTrue(AreaRules.follows(offsetY: 0, contentHeight: 150, viewHeight: 200), "a text that fits is at its end")
    }

    func testOnlyWhatWasAddedIsTaken() {
        let first = "Line 1\nLine 2"
        let guardBytes = AreaRules.guardBytes(of: first)
        XCTAssertEqual(AreaRules.suffix(of: first + "\nLine 3", after: first.utf8.count, guardBytes: guardBytes), "\nLine 3")
        XCTAssertEqual(AreaRules.suffix(of: first, after: first.utf8.count, guardBytes: guardBytes), "")
        XCTAssertNil(AreaRules.suffix(of: "Other text entirely", after: first.utf8.count, guardBytes: guardBytes), "not the same text any more")
        XCTAssertNil(AreaRules.suffix(of: "Line 1", after: first.utf8.count, guardBytes: guardBytes), "the text got shorter")
        XCTAssertEqual(AreaRules.suffix(of: "café au lait", after: 0, guardBytes: []), "café au lait")
        XCTAssertEqual(AreaRules.suffix(of: "café au lait", after: "café".utf8.count, guardBytes: AreaRules.guardBytes(of: "café")), " au lait")
    }

    func testTheWorkIsTheSizeOfWhatWasAddedNotOfTheText() {
        var text = String(repeating: "x", count: 40_000)
        let applied = text.utf8.count
        let guardBytes = AreaRules.guardBytes(of: text)
        text += "12 more chars"
        let started = Date()
        for _ in 0..<2_000 { _ = AreaRules.suffix(of: text, after: applied, guardBytes: guardBytes) }
        XCTAssertLessThan(Date().timeIntervalSince(started) / 2_000 * 1000, 0.05, "milliseconds per piece")
    }
}

final class AreaSeparatorTests: XCTestCase {
    /// An edit whose old text ends without a line break: the new text is a line of its own, in either order.
    func testTheOtherPartOfAnEditBeginsOnALineOfItsOwn() {
        XCTAssertEqual(AreaRules.separator(lastShown: "A", changedPart: true), "\n", "after \"A\" comes a break, not \"A+ B\"")
        XCTAssertEqual(AreaRules.separator(lastShown: "\n", changedPart: true), "", "already at the start of a line")
        XCTAssertEqual(AreaRules.separator(lastShown: nil, changedPart: true), "", "nothing before it")
        XCTAssertEqual(AreaRules.separator(lastShown: "A", changedPart: false), "", "more of the same part goes on the same line")
    }
}
