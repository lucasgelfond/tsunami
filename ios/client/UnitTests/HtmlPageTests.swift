import XCTest
@testable import TsunamiCore

final class HtmlPageTests: XCTestCase {
    func testAWholePageIsOne() {
        XCTAssertTrue(HtmlPage.isWhole(language: "html", code: "<!DOCTYPE html>\n<p>hi</p>", closed: true))
        XCTAssertTrue(HtmlPage.isWhole(language: "HTML", code: "<html><body></body></html>", closed: true))
        XCTAssertTrue(HtmlPage.isWhole(language: "html", code: "<canvas id=c></canvas>\n<script>draw()</script>", closed: true))
        XCTAssertTrue(HtmlPage.isWhole(language: "html", code: "<body><script>go()</script></body>", closed: true))
    }

    func testASnippetIsNot() {
        XCTAssertFalse(HtmlPage.isWhole(language: "html", code: "<div class=\"card\">hi</div>", closed: true))
        XCTAssertFalse(HtmlPage.isWhole(language: "html", code: "<script>alert(1)</script>", closed: true))
        XCTAssertFalse(HtmlPage.isWhole(language: "html", code: "<style>p { color: red }</style>", closed: true))
    }

    func testOnlyHtmlAndOnlyWhenFinished() {
        XCTAssertFalse(HtmlPage.isWhole(language: "js", code: "<!DOCTYPE html>", closed: true))
        XCTAssertFalse(HtmlPage.isWhole(language: "", code: "<!DOCTYPE html>", closed: true))
        XCTAssertFalse(HtmlPage.isWhole(language: "html", code: "<!DOCTYPE html>\n<p>half", closed: false))
    }

    func testTheNameIsFreshEachTime() {
        XCTAssertEqual(HtmlPage.name { _ in false }, "page.html")
        XCTAssertEqual(HtmlPage.name { ["page.html"].contains($0) }, "page-2.html")
        XCTAssertEqual(HtmlPage.name { ["page.html", "page-2.html"].contains($0) }, "page-3.html")
    }
}
