import XCTest
@testable import TsunamiCore

/// The parts of the context, from the engine's counts of a request and of the same request without a part.
final class ContextBreakdownTests: XCTestCase {
    func testWhatIsLeftOverIsWhatWasSaid() {
        let usage = ContextUsage.breakdown(window: 32768, bare: 14, tools: 100, total: 1000, withoutFiles: nil, withoutThoughts: nil, withoutRounds: nil)
        XCTAssertEqual(usage, ContextUsage(window: 32768, system: 14, tools: 100, messages: 886, files: 0, reasoning: 0))
        XCTAssertEqual(usage.used, 1000)
    }

    func testFilesThoughtsAndToolTurnsAreWhatTakingThemOutSaves() {
        let usage = ContextUsage.breakdown(window: 32768, bare: 14, tools: 100, total: 1000, withoutFiles: 900, withoutThoughts: 850, withoutRounds: 700)
        XCTAssertEqual(usage.files, 100 + 300, "attached files and the results of the tools of this reply")
        XCTAssertEqual(usage.reasoning, 150)
        XCTAssertEqual(usage.messages, 1000 - 14 - 100 - 400 - 150)
        XCTAssertEqual(usage.used, 1000, "the parts add up to the request")
    }

    func testACountThatGrewIsNoNegativePart() {
        let usage = ContextUsage.breakdown(window: 100, bare: 10, tools: 0, total: 50, withoutFiles: 60, withoutThoughts: nil, withoutRounds: nil)
        XCTAssertEqual(usage.files, 0)
        XCTAssertEqual(usage.messages, 40)
    }

    func testTheRowsAreInTheOrderOfTheSheet() {
        let usage = ContextUsage.breakdown(window: 1000, bare: 10, tools: 20, total: 500, withoutFiles: nil, withoutThoughts: 450, withoutRounds: nil)
        XCTAssertEqual(usage.rows.map(\.part), [.messages, .reasoning, .files, .tools, .system, .free])
        XCTAssertEqual(usage.rows.map(\.tokens).reduce(0, +), 1000, "with the free part, they fill the window")
    }
}
