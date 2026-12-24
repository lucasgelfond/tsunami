import XCTest

/// Tsunami is a chat app: iOS must not turn Game Mode on for it. It did, as the app asks for the
/// gaming performance tier to keep out iPhones with too little memory.
final class GameModeTests: XCTestCase {
    func testTheAppSaysItIsNoGame() throws {
        let here = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        let file = here.deletingLastPathComponent().appendingPathComponent("Tsunami/Info.plist")
        let info = try XCTUnwrap(try PropertyListSerialization.propertyList(from: Data(contentsOf: file), format: nil) as? [String: Any])
        XCTAssertEqual(info["GCSupportsGameMode"] as? Bool, false)
        XCTAssertEqual(info["LSSupportsGameMode"] as? Bool, false)
        XCTAssertEqual(info["LSApplicationCategoryType"] as? String, "public.app-category.productivity")
    }
}
