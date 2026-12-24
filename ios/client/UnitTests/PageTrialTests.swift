@testable import TsunamiCore
import XCTest

final class PageTrialTests: XCTestCase {
    private func picture(_ parts: [(Int, (UInt8, UInt8, UInt8))]) -> [UInt8] { parts.flatMap { n, c in (0..<n).flatMap { _ in [c.0, c.1, c.2, 255] } } }

    func testASkyWithAlmostNothingInItIsEmptyAndASceneIsNot() {
        let sky: (UInt8, UInt8, UInt8) = (159, 211, 232)
        let empty = PageTrial.mostOfPicture(rgba: picture([(960, sky), (40, (160, 48, 32))]))
        XCTAssertEqual(empty.share, 0.96, accuracy: 0.001)
        XCTAssertEqual(empty.colour, "light blue")
        let scene = PageTrial.mostOfPicture(rgba: picture([(500, sky), (300, (40, 120, 40)), (200, (90, 60, 30))]))
        XCTAssertEqual(scene.share, 0.5, accuracy: 0.001)
        XCTAssertTrue(PageTrial.Result(tapped: "", share: empty.share, colour: "", text: "").isEmpty)
        XCTAssertFalse(PageTrial.Result(tapped: "", share: scene.share, colour: "", text: "").isEmpty)
    }

    func testASoftGradientStillCountsAsOneColour() {
        let gradient = picture((0..<20).map { (50, (UInt8(150 + $0), UInt8(205 + $0), 235)) })
        XCTAssertGreaterThan(PageTrial.mostOfPicture(rgba: gradient).share, 0.9)
    }

    func testTheModelIsToldWhatToLookFor() {
        let text = PageTrial.answer(.init(tapped: "▶ Start", share: 0.967, colour: "light blue", text: "36 m 0"))
        XCTAssertTrue(text.contains("“▶ Start” tapped") && text.contains("96% of the picture was plain light blue") && text.contains("“36 m 0”") && text.contains("negative z"), text)
        XCTAssertTrue(PageTrial.answer(.init(tapped: "", share: 0.4, colour: "green", text: "")).contains("has things in it"))
        XCTAssertEqual(PageTrial.mostOfPicture(rgba: []).share, 0)
    }

    func testColoursInWords() {
        XCTAssertEqual(PageTrial.name(8, 8, 8), "black"); XCTAssertEqual(PageTrial.name(248, 248, 248), "white")
        XCTAssertEqual(PageTrial.name(40, 120, 40), "green"); XCTAssertEqual(PageTrial.name(88, 40, 24), "dark red")
    }
}
