import XCTest
@testable import TsunamiCore

/// What is asked about, and what is chosen once: the levels, kept in a suite of their own (never the app's defaults).
final class ToolLevelsTests: XCTestCase {
    private var suite = ""
    private var levels: ToolLevels!

    override func setUp() {
        suite = "tsunami-tests-\(UUID().uuidString)"
        levels = ToolLevels(defaults: UserDefaults(suiteName: suite)!)
    }
    override func tearDown() { UserDefaults.standard.removePersistentDomain(forName: suite) }

    func testWhatIsNotChosenIsTheStandard() {
        XCTAssertEqual(levels.level(of: "run_javascript", standard: ToolLevels.standardLevel(for: "run_javascript")), .ask)
        XCTAssertEqual(levels.level(of: "web_search", standard: ToolLevels.standardLevel(for: "web_search")), .always)
        XCTAssertEqual(levels.level(of: "web_fetch", standard: ToolLevels.standardLevel(for: "web_fetch")), .always)
        XCTAssertEqual(
            levels.level(of: "files", standard: ToolLevels.standardLevel(for: "files")),
            .always,
            "saving and editing artifacts must be automatic without asking to allow"
        )
    }

    func testALevelIsKeptForItsToolAndForNoOther() {
        levels.set(.never, for: "run_javascript")
        XCTAssertEqual(levels.level(of: "run_javascript", standard: .ask), .never)
        XCTAssertEqual(levels.level(of: "files", standard: .ask), .ask)
        levels.set(.always, for: "run_javascript")
        XCTAssertEqual(levels.level(of: "run_javascript", standard: .ask), .always)
    }

    func testTheKeyIsTheOneTheLaunchArgumentsOfTheUITestsSet() {
        let defaults = UserDefaults(suiteName: suite)!
        defaults.set("never", forKey: "tsunami_tool_files")
        XCTAssertEqual(levels.level(of: "files", standard: .ask), .never)
        defaults.set("nonsense", forKey: "tsunami_tool_files")
        XCTAssertEqual(levels.level(of: "files", standard: .ask), .ask, "a word that is no level is no choice")
    }
}
