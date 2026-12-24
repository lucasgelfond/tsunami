import XCTest
@testable import TsunamiCore

/// What the model is told of the page it saved, and when the page is run at all (the run itself is a UI test).
final class PageCheckTests: XCTestCase {
    func testNoErrorsAndAnErrorWithItsLine() {
        XCTAssertEqual(PageCheck.answer(saved: "Saved good.html.", errors: [], last: false), "Saved good.html. When run for 5 s: no errors.")
        XCTAssertEqual(PageCheck.answer(saved: "Saved broken.html.", errors: ["Line 5: ReferenceError: Can't find variable: SER"], last: false),
                       "Saved broken.html. When run for 5 s: Line 5: ReferenceError: Can't find variable: SER.")
    }

    func testAtMostFiveErrorsAreListedAndTheLastRunSaysSo() {
        let text = PageCheck.answer(saved: "Saved a.html.", errors: (1...8).map { "e\($0)." }, last: true)
        XCTAssertTrue(text.contains("e5.") && !text.contains("e6."), text)
        XCTAssertTrue(text.hasSuffix("is not run again."), text)
    }

    func testAPageWithErrorsIsRunThreeTimesAtMost() {
        var tally = PageCheck.Tally()
        XCTAssertTrue(tally.mayRun("a.html"))
        XCTAssertFalse(tally.record("a.html", errors: 2))
        XCTAssertFalse(tally.record("a.html", errors: 1))
        XCTAssertTrue(tally.mayRun("a.html"))
        XCTAssertTrue(tally.record("a.html", errors: 1), "the third is the last")
        XCTAssertFalse(tally.mayRun("a.html"))
        XCTAssertTrue(tally.mayRun("b.html"), "another file has its own count")
        XCTAssertFalse(tally.record("b.html", errors: 0), "a run with no errors counts for nothing")
        XCTAssertEqual(PageCheck.answerNotRunAgain(saved: "Saved a.html."), "Saved a.html. Not run: the last 3 runs in this reply had errors.")
    }

    func testAPageIsNotRunWhereThereIsNotEnoughMemory() {
        XCTAssertFalse(PageCheck.enoughMemory(free: 300 << 20))
        XCTAssertTrue(PageCheck.enoughMemory(free: 600 << 20))
        XCTAssertEqual(PageCheck.answerLowMemory(saved: "Saved good.html."), "Saved good.html. Not run: not enough memory while the model is loaded.")
    }

    func testTheLineOnTheCard() {
        XCTAssertNil(PageCheck.cardLine(errors: nil))
        XCTAssertEqual(PageCheck.cardLine(errors: 0), "Ran without errors")
        XCTAssertEqual(PageCheck.cardLine(errors: 1), "1 error")
        XCTAssertEqual(PageCheck.cardLine(errors: 2), "2 errors")
    }

    /// As on the phone: one shape that this three.js does not have, in a page of 14 KB that the model then read twice.
    func testAnErrorComesWithItsLineAndTheLibrarysVersion() {
        let page = "<script src=\"https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js\"></script>\n<script>\n  const body = new THREE.Mesh(new THREE.CapsuleGeometry(.5, .7), mat);\n</script>"
        let text = PageCheck.answer(saved: "Saved a.html.", errors: ["Line 3: TypeError: undefined is not a constructor (evaluating 'new THREE.CapsuleGeometry')"], last: false, source: page)
        XCTAssertTrue(text.contains("Line 3 is: const body = new THREE.Mesh(new THREE.CapsuleGeometry(.5, .7), mat);"), text)
        XCTAssertTrue(text.contains("THREE.CapsuleGeometry is not in the three.js version this page loads (128)"), text)
        XCTAssertTrue(text.contains("action edit"), text)
    }

    func testAnErrorWithoutALineOrPastTheEndIsLeftAsItIs() {
        for error in ["A script could not be loaded from cdn.test", "Line 99: SyntaxError: Unexpected end of script"] {
            let text = PageCheck.answer(saved: "Saved a.html.", errors: [error], last: false, source: "one\ntwo")
            XCTAssertTrue(text.hasPrefix("Saved a.html. When run for 5 s: \(error)."), text)
        }
    }

    func testReadingAnUnchangedFileAgainDoesNotRepeatIt() {
        let long = String(repeating: "a line of a page\n", count: 100)
        XCTAssertNotNil(PageCheck.answerReadAgain("a.html", text: long, seen: ["other", long]))
        XCTAssertNil(PageCheck.answerReadAgain("a.html", text: long + "changed", seen: [long]), "it has changed since")
        XCTAssertNil(PageCheck.answerReadAgain("a.html", text: long, seen: []), "the first time")
        XCTAssertNil(PageCheck.answerReadAgain("a.html", text: "short", seen: ["short"]), "a short one is simply given again")
    }

    func testFailedScriptLoadSuggestsWebSearchWhenAvailable() {
        let error = "A script could not be loaded: https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.min.js."
        let withSearch = PageCheck.answer(saved: "Saved hangglider.html.", errors: [error], last: false, source: "<script src=\"https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.min.js\"></script>", canSearch: true)
        XCTAssertTrue(withSearch.contains("0.160.0/three.min.js"), withSearch)
        XCTAssertTrue(withSearch.contains("web_search"), withSearch)
        let withoutSearch = PageCheck.answer(saved: "Saved hangglider.html.", errors: [error], last: false, source: "<script></script>", canSearch: false)
        XCTAssertFalse(withoutSearch.contains("web_search"), withoutSearch)
    }
}
