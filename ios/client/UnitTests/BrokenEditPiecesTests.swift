import XCTest
@testable import TsunamiCore

/// The same on the pieces of the call, with no app: where it is seen that the call is lost, and that a good edit is left alone.
final class BrokenEditPiecesTests: XCTestCase {
    private struct Piece: Decodable { let event: String; let fragment: String? }
    private struct Fixture: Decodable { let pieces: [Piece] }

    private func fragments() throws -> [String] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("dev/sim/fixtures/qwen4-files-edit-repeated-old.json"))
        return try JSONDecoder().decode(Fixture.self, from: data).pieces.filter { $0.event == "arguments" }.map { $0.fragment ?? "" }
    }

    func testTheRealSequenceIsStoppedWhereTheKeyOldComesAgain() throws {
        var arguments = ""
        var stoppedAt: Int?
        let pieces = try fragments()
        for (number, piece) in pieces.enumerated() {
            arguments += piece
            if ToolWriting.whyBroken(arguments) != nil { stoppedAt = number; break }
        }
        let at = try XCTUnwrap(stoppedAt, "never seen as lost")
        XCTAssertTrue(arguments.hasSuffix(#","old":""#), "stopped at: …\(arguments.suffix(20))")
        XCTAssertEqual(PartialArguments.read(arguments).repeated, "old")
        XCTAssertLessThan(PartialArguments.read(arguments).values["old"]?.count ?? 0, 100, "it was not stopped at the second old, but later")
        XCTAssertGreaterThan(pieces.count - at, 100, "nearly all of the call was still to come")
        XCTAssertTrue(ToolWriting.whyBroken(arguments)?.contains("“old” twice") == true)
    }

    func testAnOldThatIsTooLongWithNoTextIsStopped() {
        let head = #"{"action":"edit","name":"a.md","old":""#
        XCTAssertNil(ToolWriting.whyBroken(head + String(repeating: "x", count: ToolWriting.longestOld)))
        XCTAssertNotNil(ToolWriting.whyBroken(head + String(repeating: "x", count: ToolWriting.longestOld + 1)))
        XCTAssertTrue(ToolWriting.whyBroken(head + String(repeating: "x", count: 3000))?.contains("2000 characters") == true)
    }

    func testAGoodEditIsNeverStopped() {
        let whole = #"{"action":"edit","name":"a.md","old":"one line\nanother","text":"new \"quoted\" café"}"#
        var arguments = ""
        for scalar in whole.unicodeScalars {
            arguments.unicodeScalars.append(scalar)
            XCTAssertNil(ToolWriting.whyBroken(arguments), arguments)
        }
        // A call to write, to read, or code, has nothing to do with `old`.
        XCTAssertNil(ToolWriting.whyBroken(#"{"action":"write","name":"a.md","text":"\#(String(repeating: "x", count: 5000))"}"#))
        XCTAssertNil(ToolWriting.whyBroken(#"{"action":"read","name":"a.md"}"#))
        // The text may come before the old one.
        XCTAssertNil(ToolWriting.whyBroken(#"{"action":"edit","name":"a.md","text":"new","old":"\#(String(repeating: "x", count: 3000))"#))
    }

    func testAKeyTwiceIsSeenForAWriteToo() {
        XCTAssertEqual(ToolWriting.whyBroken(#"{"action":"write","name":"a.md","text":"a","text":""#)?.hasPrefix("Not saved: the call wrote “text” twice."), true)
    }
}
