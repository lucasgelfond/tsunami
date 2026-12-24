import XCTest
@testable import TsunamiCore

final class KernelTuningTests: XCTestCase {
    func testTheFirstLoadInFrontTunes() {
        XCTAssertTrue(KernelTuning.tunesOnLoad(inFront: true, tuned: false, attempts: 0))
    }

    func testATunedModelDoesNotTuneAgain() {
        XCTAssertFalse(KernelTuning.tunesOnLoad(inFront: true, tuned: true, attempts: 0))
    }

    func testNothingTunesWhileTheAppIsNotInFront() {
        XCTAssertFalse(KernelTuning.tunesOnLoad(inFront: false, tuned: false, attempts: 0))
    }

    func testATunerThatKeepsFailingIsGivenUp() {
        XCTAssertTrue(KernelTuning.tunesOnLoad(inFront: true, tuned: false, attempts: KernelTuning.maxAttempts - 1))
        XCTAssertFalse(KernelTuning.tunesOnLoad(inFront: true, tuned: false, attempts: KernelTuning.maxAttempts))
    }

    func testTheFirstTimeWordsReplaceTheEngineSOnlyWhileLoading() {
        XCTAssertEqual(KernelTuning.status(tuningFirstTime: true, loading: true, engine: "tuning kernels 3/40"), KernelTuning.firstLoadStatus)
        XCTAssertEqual(KernelTuning.status(tuningFirstTime: true, loading: false, engine: "Ready"), "Ready")
        XCTAssertEqual(KernelTuning.status(tuningFirstTime: false, loading: true, engine: "Reading model"), "Reading model")
        XCTAssertEqual(KernelTuning.status(tuningFirstTime: false, loading: true, engine: nil), "")
    }
}
