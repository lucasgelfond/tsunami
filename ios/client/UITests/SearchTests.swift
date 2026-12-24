import XCTest

/// Search with hits, at the usual text size and at a large one: a long title keeps its day, a
/// long line with the match stays on one line, and rows end where the Cancel button ends.
final class SearchTests: XCTestCase {
    private func open(large: Bool) -> XCUIApplication {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchEnvironment["TSUNAMI_SCREEN"] = "search"
        app.launchEnvironment["TSUNAMI_SEED_SEARCH"] = "1"
        if large { app.launchArguments += ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityL"] }
        app.launchOnPort()
        return app
    }

    private func check(_ app: XCUIApplication, minimumRowHeight: CGFloat) {
        let long = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'The kernel reads each row once'")).firstMatch
        XCTAssertTrue(long.waitForExistence(timeout: 15), "the chat with the long title is found")
        let day = Date().addingTimeInterval(-40 * 86400).formatted(.dateTime.month(.abbreviated).day())
        XCTAssertTrue(long.label.contains(day), "its day is there, not cut off with the title: \(long.label)")
        XCTAssertGreaterThanOrEqual(long.frame.height, minimumRowHeight)
        let cancel = app.buttons["Cancel"]
        XCTAssertTrue(cancel.exists)
        XCTAssertLessThanOrEqual(long.frame.maxX, cancel.frame.maxX + 1, "rows end where the field's row ends")
        XCTAssertGreaterThanOrEqual(long.frame.minX, 0)
        // Every chat that says "read" is there, the older ones too.
        XCTAssertTrue(app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Reading list'")).firstMatch.exists)
        XCTAssertTrue(app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Sourdough'")).firstMatch.exists)
        // The long line is one line: the row is no taller than a title and a snippet.
        XCTAssertLessThan(long.frame.height, minimumRowHeight * 2.4)
    }

    func testHitsWithALongTitleAndAnOlderDay() {
        check(open(large: false), minimumRowHeight: 46)
    }

    func testHitsAtALargerTextSize() {
        check(open(large: true), minimumRowHeight: 69)
    }

    /// The same chat in the sidebar and in search's Recents: one height for the row, one for its title.
    func testAChatIsTheSameSizeInTheSidebarAndInRecents() throws {
        func row(_ screen: String) throws -> (height: CGFloat, title: CGFloat) {
            let app = XCUIApplication()
            app.launchEnvironment["TSUNAMI_SCREEN"] = screen
            app.launchEnvironment["TSUNAMI_SEED_SEARCH"] = "1"
            app.launchEnvironment["TSUNAMI_CHATS"] = "[]" // no others: the list makes only the rows on the screen
            app.launchOnPort()
            let found = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Sourdough'")).firstMatch
            XCTAssertTrue(found.waitForExistence(timeout: 15), "the chat is in \(screen)")
            sleep(1) // whatever slides in has arrived
            return (found.frame.height, try Self.titleHeight(found.screenshot().image))
        }
        let sidebar = try row("sidebar"), recents = try row("searchStart")
        XCTAssertEqual(sidebar.height, recents.height, accuracy: 0.5, "the rows")
        XCTAssertEqual(sidebar.title, recents.title, accuracy: 0.5, "the titles")
    }

    /// The height in points of the title's letters in a picture of a row: an icon, a gap, the title, then a wide gap.
    private static func titleHeight(_ image: UIImage) throws -> CGFloat {
        let picture = try XCTUnwrap(image.cgImage), wide = picture.width, high = picture.height
        var pixels = [UInt8](repeating: 0, count: wide * high)
        let context = try XCTUnwrap(CGContext(data: &pixels, width: wide, height: high, bitsPerComponent: 8, bytesPerRow: wide,
                                              space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue))
        context.draw(picture, in: CGRect(x: 0, y: 0, width: wide, height: high))
        let ground = Int(pixels[high / 2 * wide + wide * 2 / 3])
        let inked = { (x: Int, y: Int) in abs(Int(pixels[y * wide + x]) - ground) > 60 }
        // The rounded corners of a chosen row are not ink: only its middle is looked at.
        let rows = high / 6..<high * 5 / 6
        let columns = (0..<wide).filter { x in rows.contains { inked(x, $0) } }
        var groups: [[Int]] = []
        for x in columns { if let last = groups.last?.last, CGFloat(x - last) < 6 * image.scale { groups[groups.count - 1].append(x) } else { groups.append([x]) } }
        XCTAssertGreaterThanOrEqual(groups.count, 2, "an icon and a title")
        let title = try XCTUnwrap(groups.dropFirst().first)
        let lines = rows.filter { y in title.contains { inked($0, y) } }
        let top = try XCTUnwrap(lines.first), bottom = try XCTUnwrap(lines.last)
        return CGFloat(bottom - top + 1) / image.scale
    }
}
