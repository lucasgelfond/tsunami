import XCTest
@testable import TsunamiCore

/// Which pages the model may read, and what it is told of one: no page, no network.
final class PageReadingTests: XCTestCase {
    private func readable(_ address: String) -> Bool { PageReading.isPublic(URL(string: address)!) }

    func testPublicNamesAreRead() {
        for address in ["https://example.com/", "http://sub.example.co.uk:8443/x", "https://en.wikipedia.org/wiki/Tea"] { XCTAssertTrue(readable(address), address) }
    }

    func testThisPhoneAndTheNetworkItIsOnAreNotRead() {
        for address in ["http://127.0.0.1:18421/api/model/status", "http://localhost/", "http://a.localhost/", "https://printer.local/", "https://intranet.internal/",
                        "http://router.home.arpa/", "http://2130706433/", "http://0x7f.0.0.1/", "http://[::1]:80/", "http://192.168.1.5/", "http://intranet/",
                        "ftp://example.com/", "file:///etc/passwd", "javascript:alert(1)"] {
            XCTAssertFalse(readable(address), address)
        }
    }

    func testAShortPageIsToldToBeUnknownBeyondItsText() {
        let short = PageReading.told(title: "T", text: "a few words", limit: 100)
        XCTAssertTrue(short.hasPrefix("(This is all the page shows"), short)
        XCTAssertTrue(short.hasSuffix("T\n\na few words"), short)
        let long = PageReading.told(title: "T", text: String(repeating: "x", count: 1500), limit: 100)
        XCTAssertFalse(long.hasPrefix("("), "a page with its text needs no note")
        XCTAssertEqual(long.count, 100, "and is cut at the limit")
    }
}
