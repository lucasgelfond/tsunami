import XCTest
@testable import TsunamiCore

/// What a call that is cut off is called, and told.
final class CutCallTests: XCTestCase {
    /// The words of the row of a call that is cut off: past, and saying that it did not finish.
    func testTheTitleOfACutCallIsNotInThePresentTense() {
        func parts(_ tool: String, _ arguments: String) -> ToolWriting.Parts { ToolWriting.parts(tool: tool, arguments: arguments)! }
        let write = parts("files", #"{"action":"write","name":"hangglide.html","text":"<html"#)
        let edit = parts("files", #"{"action":"edit","name":"hangglide.html","old":"a","text":"b"#)
        let code = parts("run_javascript", #"{"code":"let x"#)
        XCTAssertEqual(ToolWriting.rowTitle(isCode: false, parts: write, cut: false), "Writing hangglide.html")
        XCTAssertEqual(ToolWriting.rowTitle(isCode: false, parts: edit, cut: false), "Editing hangglide.html")
        XCTAssertEqual(ToolWriting.rowTitle(isCode: false, parts: write, cut: true), "Didn’t finish hangglide.html")
        XCTAssertEqual(ToolWriting.rowTitle(isCode: false, parts: edit, cut: true), "Didn’t finish hangglide.html")
        XCTAssertEqual(ToolWriting.rowTitle(isCode: true, parts: code, cut: true), "Didn’t finish the code")
    }

    func testACallThatIsLostIsToldWhy() {
        let twice = #"{"action":"edit","name":"a.md","old":"x","text":"y","old":"z"#
        XCTAssertTrue(ToolWriting.whyBroken(twice)?.hasPrefix("Not saved: the call wrote “old” twice.") == true)
        let huge = #"{"action":"edit","name":"a.md","old":""# + String(repeating: "a", count: 2001)
        XCTAssertTrue(ToolWriting.whyBroken(huge)?.contains("longer than 2000 characters") == true)
        XCTAssertNil(ToolWriting.whyBroken(#"{"action":"edit","name":"a.md","old":"x","text":"y"}"#), "a good edit")
        XCTAssertNil(ToolWriting.whyBroken(#"{"action":"read","name":"a.md","name":"b.md"#), "a read is not a write")
    }

    func testAHalfCallIsAskedAboutOnlyOnceItIsKnownWhatItWrites() {
        XCTAssertFalse(ToolWriting.canBeAskedAbout(#"{"action":"wr"#))
        XCTAssertFalse(ToolWriting.canBeAskedAbout(#"{"action":"write","name":"no"#), "the name is not whole")
        XCTAssertTrue(ToolWriting.canBeAskedAbout(#"{"action":"write","name":"notes.md","te"#))
        XCTAssertTrue(ToolWriting.canBeAskedAbout(#"{"action":"write","text":"hi"#), "text before the name")
        XCTAssertFalse(ToolWriting.canBeAskedAbout(#"{"action":"list","name":"notes.md","#))
    }
}
