import XCTest
@testable import TsunamiCore

/// The ring in the chat's top bar and the sheet it opens: how much of the loaded context the open chat fills, by the engine's
/// own count of exactly what is sent. Against dev/sim/engine.py, whose count is four characters a token, a few for the template
/// around each message, and the tool definitions as they are written.
final class ContextUsageTests: XCTestCase {
    func testTheRingTurnsOrangeFrom85AndRedFrom95() {
        XCTAssertEqual(ContextUsage.Tone(fraction: 0), .blue)
        XCTAssertEqual(ContextUsage.Tone(fraction: 0.41), .blue)
        XCTAssertEqual(ContextUsage.Tone(fraction: 0.8499), .blue)
        XCTAssertEqual(ContextUsage.Tone(fraction: 0.85), .orange)
        XCTAssertEqual(ContextUsage.Tone(fraction: 0.88), .orange)
        XCTAssertEqual(ContextUsage.Tone(fraction: 0.9499), .orange)
        XCTAssertEqual(ContextUsage.Tone(fraction: 0.95), .red)
        XCTAssertEqual(ContextUsage.Tone(fraction: 1), .red)
        // Through the window: 85 of 100 tokens, and 95.
        XCTAssertEqual(ContextUsage(window: 100, messages: 84).tone, .blue)
        XCTAssertEqual(ContextUsage(window: 100, messages: 85).tone, .orange)
        XCTAssertEqual(ContextUsage(window: 100, messages: 95).tone, .red)
        // More than the window is a full ring, not a broken one.
        XCTAssertEqual(ContextUsage(window: 100, messages: 140).fraction, 1)
        XCTAssertEqual(ContextUsage(window: 100, messages: 140).free, 0)
    }

    func testThePartsAndWhatIsFreeAddUpToTheWindow() {
        let usage = ContextUsage(window: 32768, system: 1100, tools: 1500, messages: 7900, files: 2900, reasoning: 0)
        XCTAssertEqual(usage.used, 1100 + 1500 + 7900 + 2900)
        XCTAssertEqual(usage.rows.reduce(0) { $0 + $1.tokens }, usage.window, "the rows, Free included, are the window")
        XCTAssertEqual(usage.rows.map(\.name), ["Messages", "Files and tool results", "Tools", "System prompt", "Free"])
        let thoughts = ContextUsage(window: 32768, system: 1100, tools: 1500, messages: 7900, files: 2900, reasoning: 640)
        XCTAssertEqual(thoughts.rows.map(\.name), ["Messages", "Reasoning", "Files and tool results", "Tools", "System prompt", "Free"], "Reasoning only where some is sent")
        XCTAssertEqual(thoughts.rows.reduce(0) { $0 + $1.tokens }, thoughts.window)
        XCTAssertEqual(thoughts.rows.map(\.tokens).reduce(0, +) - thoughts.free, thoughts.used)
    }

    /// The offer under the sheet's card: none while the ring is blue, from 85% a new chat, with a reference to the latest file if there is one.
    func testTheNewChatOfferIsThereFrom85PercentAndNamesTheFile() {
        let under = ContextUsage(window: 100, messages: 84), at = ContextUsage(window: 100, messages: 85), over = ContextUsage(window: 100, messages: 96)
        XCTAssertNil(ContextUsage.NewChatOffer.of(under, file: nil), "84% is still blue")
        XCTAssertNil(ContextUsage.NewChatOffer.of(under, file: "hangglide.html"), "a file does not bring it earlier")
        XCTAssertNil(ContextUsage.NewChatOffer.of(ContextUsage(window: 100), file: "a.html"))
        XCTAssertEqual(ContextUsage.NewChatOffer.of(at, file: nil), .init(label: "New chat", prefill: nil))
        XCTAssertEqual(ContextUsage.NewChatOffer.of(at, file: ""), .init(label: "New chat", prefill: nil))
        XCTAssertEqual(ContextUsage.NewChatOffer.of(at, file: "hangglide.html"), .init(label: "New chat with this file", prefill: "Continue with hangglide.html"))
        XCTAssertEqual(ContextUsage.NewChatOffer.of(over, file: "hangglide.html")?.label, "New chat with this file", "red as well")
        XCTAssertEqual(ContextUsage.NewChatOffer.of(ContextUsage(window: 100, messages: 140), file: nil)?.label, "New chat", "a chat past the window as well")
    }

    func testTheNumbersAreWrittenAsInTheSketch() {
        XCTAssertEqual(ContextUsage.tokens(13722), "13.4K")
        XCTAssertEqual(ContextUsage.tokens(13400), "13.1K")
        XCTAssertEqual(ContextUsage.tokens(32768), "32K")
        XCTAssertEqual(ContextUsage.tokens(131072), "128K")
        XCTAssertEqual(ContextUsage.tokens(950), "950")
        XCTAssertEqual(ContextUsage.percent(0.045), "4.5%")
        XCTAssertEqual(ContextUsage.percent(0.59), "59%")
        XCTAssertEqual(ContextUsage.percent(0.24), "24%")
        XCTAssertEqual(ContextUsage.percent(0), "0%")
        XCTAssertEqual(ContextUsage.percent(0.0004), "<0.1%")
        let usage = ContextUsage(window: 32768, system: 1126, tools: 1536, messages: 7768, files: 2970)
        XCTAssertEqual(usage.usedText, "41% used")
        XCTAssertEqual(usage.totalText, "13.1K of 32K tokens")
    }
}

/// The sheet's bar (the approved design: 40 pt, 2 pt gaps, the figure inside the segments that have room for it).
final class ContextBarTests: XCTestCase {
    private let design = ContextUsage(window: 32768, system: 1126, tools: 1536, messages: 10342, files: 2970)

    func testSegmentsAreInTheRowsOrderWithoutFreeAndLabelThoseWithRoom() {
        let segments = design.segments(width: 353)
        XCTAssertEqual(segments.map(\.part), [.messages, .files, .tools, .system])
        XCTAssertEqual(segments.map(\.label), ["10.1K", "2.9K", nil, nil], "a sliver has no room for its figure")
    }

    func testTheSegmentsAndTheirGapsStayInsideTheTrackAndAreInProportion() {
        let segments = design.segments(width: 353)
        let total = segments.map(\.width).reduce(0, +) + 2.0 * Double(segments.count - 1)
        XCTAssertLessThan(total, 353)
        XCTAssertEqual(segments[0].width, (353 - 6) * 10342.0 / 32768, accuracy: 0.001)
        // Full to the brim: the parts and gaps are the track, not more.
        let full = ContextUsage(window: 100, system: 10, tools: 20, messages: 30, files: 40).segments(width: 200)
        XCTAssertEqual(full.map(\.width).reduce(0, +) + 6, 200, accuracy: 0.001)
    }

    func testNothingUsedHasNoSegmentsAndAZeroPartHasNone() {
        XCTAssertTrue(ContextUsage(window: 4096).segments(width: 300).isEmpty)
        XCTAssertEqual(ContextUsage(window: 4096, messages: 100).segments(width: 300).map(\.part), [.messages])
        XCTAssertEqual(ContextUsage(window: 0).segments(width: 300), [])
    }
}
