import WebKit
import XCTest
@testable import TsunamiCore

final class ArtifactAccessTests: XCTestCase {
    func testWhatAPageSavedIsToldOfItsRun() {
        XCTAssertEqual(PageCheck.answer(saved: "Saved a.html.", errors: [], last: false), "Saved a.html. When run for 5 s: no errors.")
        XCTAssertEqual(PageCheck.answer(saved: "Saved a.html.", errors: ["Line 32: ReferenceError: Can't find variable: SER"], last: false),
                       "Saved a.html. When run for 5 s: Line 32: ReferenceError: Can't find variable: SER.")
        let many = (1...8).map { "Line \($0): x" }
        XCTAssertEqual(PageCheck.answer(saved: "Saved a.html.", errors: many, last: false).components(separatedBy: "; ").count, PageCheck.mostListed)
        XCTAssertTrue(PageCheck.answer(saved: "Saved a.html.", errors: ["Line 1: x"], last: true).hasSuffix("is not run again."))
    }

    func testAPageIsRunThreeTimesWithErrorsAtMostPerFile() {
        var tally = PageCheck.Tally()
        XCTAssertTrue(tally.mayRun("a.html"))
        XCTAssertFalse(tally.record("a.html", errors: 1))
        XCTAssertFalse(tally.record("a.html", errors: 0), "a run without errors does not count")
        XCTAssertFalse(tally.record("a.html", errors: 2))
        XCTAssertTrue(tally.mayRun("a.html"))
        XCTAssertTrue(tally.record("a.html", errors: 1), "the third is the last")
        XCTAssertFalse(tally.mayRun("a.html"))
        XCTAssertTrue(tally.mayRun("b.html"), "another file has its own count")
    }

    func testAPageIsRunOnlyWithRoomForAWebViewBesideTheModel() {
        XCTAssertFalse(PageCheck.enoughMemory(free: 599 << 20))
        XCTAssertTrue(PageCheck.enoughMemory(free: 600 << 20))
        XCTAssertEqual(PageCheck.answerLowMemory(saved: "Saved a.html."), "Saved a.html. Not run: not enough memory while the model is loaded.")
    }

    func testTheCardSaysHowTheRunWent() {
        XCTAssertNil(PageCheck.cardLine(errors: nil))
        XCTAssertEqual(PageCheck.cardLine(errors: 0), "Ran without errors")
        XCTAssertEqual(PageCheck.cardLine(errors: 1), "1 error")
        XCTAssertEqual(PageCheck.cardLine(errors: 3), "3 errors")
    }

    func testOnlyHtmlFilesAreArtifacts() {
        for name in ["game.html", "Game.HTML", "page.htm", " x.html "] { XCTAssertTrue(ArtifactAccess.isPage(name), name) }
        for name in ["notes.md", "script.js", "html", "game.html.txt", "style.css", ""] { XCTAssertFalse(ArtifactAccess.isPage(name), name) }
    }

    /// The decision the page's own question for motion gets: given, with no question to the person.
    func testMotionAndOrientationAreGrantedWithoutAsking() {
        XCTAssertEqual(ArtifactAccess.motion(), .grant)
        XCTAssertNotEqual(ArtifactAccess.motion(unfixed: true), .grant, "the test would not notice a refusal")
    }

    /// Camera and microphone go to iOS's own question, never granted or refused by the app on its own.
    func testCameraAndMicrophoneGoToTheSystemsQuestion() {
        for type in [WKMediaCaptureType.camera, .microphone, .cameraAndMicrophone] {
            XCTAssertEqual(ArtifactAccess.capture(type), .prompt)
            XCTAssertNotEqual(ArtifactAccess.capture(type, unfixed: true), .prompt)
        }
    }

    /// `DeviceOrientationEvent.requestPermission`, `getUserMedia`, geolocation and module imports need a secure context.
    func testThePageOriginIsASecureContext() {
        XCTAssertTrue(ArtifactAccess.originIsSecure())
        XCTAssertEqual(ArtifactGuard.origin.scheme, "https")
        XCTAssertFalse(ArtifactAccess.originIsSecure(URL(string: "http://page.tsunami.invalid/")!))
    }

    /// iOS shows its question only for what the app says it may ask: the usage texts are in the app.
    func testTheAppSaysWhyItMayAskForTheCameraMicrophoneAndLocation() throws {
        let plist = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Tsunami/Info.plist")
        let info = try XCTUnwrap(NSDictionary(contentsOf: plist) as? [String: Any])
        for key in ["NSCameraUsageDescription", "NSMicrophoneUsageDescription", "NSLocationWhenInUseUsageDescription"] {
            XCTAssertFalse((info[key] as? String ?? "").isEmpty, key)
        }
    }

    /// The model is not told about any of it: the tool's description says nothing of tilt, motion or pages.
    func testTheToolsDescriptionHasNoHintAboutTilt() throws {
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Tsunami/LocalTools.swift")
        let text = try String(contentsOf: source, encoding: .utf8).lowercased()
        for word in ["tilt", "accelerometer", "deviceorientation", "devicemotion"] { XCTAssertFalse(text.contains(word), word) }
    }

    func testHeavyPageDetection() {
        XCTAssertFalse(ArtifactAccess.isHeavyPage("<!DOCTYPE html><html><body><h1>Tap Counter</h1><button>Add Tap</button></body></html>"))
        XCTAssertTrue(ArtifactAccess.isHeavyPage("<canvas id='c'></canvas>"))
        XCTAssertTrue(ArtifactAccess.isHeavyPage("<script src='https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js'></script>"))
        XCTAssertTrue(ArtifactAccess.isHeavyPage("gl = el.getContext('webgl2')"))
    }

    func testSmallModelWithHeadroomDoesNotUnloadForPlainPage() {
        let plain = "<html><body><h1>Taps</h1></body></html>"
        let heavy = "<html><body><canvas></canvas></body></html>"
        let gb: Int64 = 1_000_000_000

        // No model loaded
        XCTAssertFalse(ArtifactAccess.needsUnload(loadedBytes: nil, availableBytes: 1 * gb, html: heavy))
        // Small model (LFM 1.7B, ~1.1 GB) + plain page + ~3.9 GB free -> stay loaded (no 14s unload)
        XCTAssertFalse(ArtifactAccess.needsUnload(loadedBytes: Int64(1.1 * Double(gb)), availableBytes: Int64(3.9 * Double(gb)), html: plain))
        // Small model + heavy WebGL/canvas page + plenty of RAM (4 GB) -> stay loaded
        XCTAssertFalse(ArtifactAccess.needsUnload(loadedBytes: Int64(1.1 * Double(gb)), availableBytes: 4 * gb, html: heavy))
        // Small model + heavy WebGL/canvas page + moderate RAM (2.5 GB) -> unload
        XCTAssertTrue(ArtifactAccess.needsUnload(loadedBytes: Int64(1.1 * Double(gb)), availableBytes: Int64(2.5 * Double(gb)), html: heavy))
        // Small model + tight RAM (1.5 GB) -> unload even for plain page
        XCTAssertTrue(ArtifactAccess.needsUnload(loadedBytes: Int64(1.1 * Double(gb)), availableBytes: Int64(1.5 * Double(gb)), html: plain))
        // Large model (Qwen 35B, ~22.8 GB) -> always unload
        XCTAssertTrue(ArtifactAccess.needsUnload(loadedBytes: Int64(22.8 * Double(gb)), availableBytes: 5 * gb, html: plain))
    }
}
