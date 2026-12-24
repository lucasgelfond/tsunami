import XCTest
@testable import TsunamiCore

final class LoadWaitTextTests: XCTestCase {
    private func line(_ stage: String, _ step: LoadProgress.Step? = nil, first: Bool = false, sinceChange: TimeInterval = 0, reloading: Bool = false) -> String {
        LoadWaitText.line(model: "LFM 3", stage: stage, steps: [step].compactMap { $0 }, firstTime: first, sinceChange: sinceChange, reloading: reloading)
    }

    private func running(_ key: String, _ detail: String = "", elapsed: TimeInterval = 0) -> LoadProgress.Step {
        .init(key: key, state: "running", detail: detail, elapsed: elapsed)
    }

    func testTheStageWhenNoStepRuns() {
        XCTAssertEqual(line("Reading model & planning memory…"), "Getting LFM 3 ready…")
        XCTAssertEqual(line("Preparing", first: true), "Loading. The first time takes a few minutes.")
        XCTAssertEqual(line("Preparing"), "Loading LFM 3…")
        XCTAssertEqual(line(KernelTuning.firstLoadStatus), "Loading. The first time takes a few minutes.")
        XCTAssertEqual(line(""), "Loading…")
        XCTAssertEqual(line("", .init(key: "measure", state: "done")), "Loading…")
    }

    func testTheRunningStepGivesTheWords() {
        XCTAssertEqual(line("", running("measure", "NVMe read curve 3/9", elapsed: 30)), "Checking this iPhone\u{2019}s speed…")
        XCTAssertEqual(line("", running("plan")), "Planning memory for LFM 3…")
        XCTAssertEqual(line("", running("tune", "opening the Metal device")), "Compiling LFM 3…")
        XCTAssertEqual(line("", running("tune", "compiling kernels 48/116", elapsed: 17)), "Compiling LFM 3, about 25 s left")
        XCTAssertEqual(line("", running("tune", "tuning kernels 20/64 · 12 configs timed", elapsed: 60)), "Tuning LFM 3, about 2 min left")
        XCTAssertEqual(line("", running("tune", "compiling kernels 9/0", elapsed: 30)), "Compiling LFM 3…", "a count that makes no sense")
        XCTAssertEqual(line("", running("weights", "building the execution graph")), "Loading LFM 3…")
        XCTAssertEqual(line("", running("weights", "1.40 / 2.60 GB", elapsed: 5)), "Loading LFM 3, a few seconds left")
        XCTAssertEqual(line("", running("finalize")), "Finishing up…")
    }

    func testAFirstLoadSaysItTakesMinutesUntilTheTimeLeftIsKnown() {
        let early = running("tune", "compiling kernels 2/116", elapsed: 1)
        let later = running("tune", "compiling kernels 48/116", elapsed: 17)
        XCTAssertEqual(line(KernelTuning.firstLoadStatus, early), "Loading. The first time takes a few minutes.")
        XCTAssertEqual(line(KernelTuning.firstLoadStatus, later), "Compiling LFM 3, about 25 s left")
    }

    func testAReplyThatGoesOnSaysReloading() {
        XCTAssertEqual(line("Reading model & planning memory…", reloading: true), "Reloading LFM 3…")
        XCTAssertEqual(line("", running("weights", "1.40 / 2.60 GB", elapsed: 5), reloading: true), "Reloading LFM 3, a few seconds left")
    }

    func testNoChangeForThreeMinutesIsSaidAlone() {
        let step = running("measure")
        XCTAssertEqual(line("", step, sinceChange: 179), "Checking this iPhone\u{2019}s speed…")
        XCTAssertEqual(line("", step, sinceChange: 180), "Taking longer than usual. Still working.")
    }

    /// Time left only from counts and this phone's own pace, never before there is a pace to read.
    func testTimeLeftIsHonest() {
        XCTAssertNil(LoadWaitText.timeLeft(done: 2, total: 100, elapsed: 20), "under a tenth done: no pace yet")
        XCTAssertNil(LoadWaitText.timeLeft(done: 20, total: 100, elapsed: 2), "too few seconds to read a pace")
        XCTAssertNil(LoadWaitText.timeLeft(done: 100, total: 100, elapsed: 30))
        XCTAssertEqual(LoadWaitText.timeLeft(done: 25, total: 100, elapsed: 20), "about 60 s left")
        XCTAssertEqual(LoadWaitText.timeLeft(done: 90, total: 100, elapsed: 30), "a few seconds left")
        XCTAssertEqual(LoadWaitText.timeLeft(done: 10, total: 100, elapsed: 60), "about 9 min left")
        XCTAssertEqual(LoadWaitText.timeLeft(done: 0.5, total: 1.25, elapsed: 4), "a few seconds left")
    }

    func testSpokenValueNeverSaysHundredBeforeReady() {
        XCTAssertEqual(LoadWaitText.spoken(fraction: 0), "about 0 percent")
        XCTAssertEqual(LoadWaitText.spoken(fraction: 0.42), "about 40 percent")
        XCTAssertEqual(LoadWaitText.spoken(fraction: LoadProgress.ceiling), "about 95 percent")
    }
}

extension LoadWaitTextTests {
    func testDownloadEstimateCopyAndSingleLineCompaction() {
        XCTAssertNil(LoadWaitText.downloadEstimate(done: 0.05, total: 1, elapsed: 10))
        XCTAssertNil(LoadWaitText.downloadEstimate(done: 0.2, total: 1, elapsed: 2))
        XCTAssertNil(LoadWaitText.downloadEstimate(done: 1.0, total: 1, elapsed: 30))

        // Seconds stay compact under 60 s.
        let secs = LoadWaitText.downloadEstimate(done: 0.5, total: 1, elapsed: 23)
        XCTAssertEqual(secs, "Estimated: 25s left to download, then ~1 min for one-time optimization")

        // 60+ s switches to minutes so it never grows to 3-digit seconds.
        let mins = LoadWaitText.downloadEstimate(done: 0.2, total: 1, elapsed: 45)
        XCTAssertEqual(mins, "Estimated: 3 min left to download, then ~1 min for one-time optimization")

        // Very slow downloads switch to hours and remain compact on one line.
        let hrs = LoadWaitText.downloadEstimate(done: 0.1, total: 1, elapsed: 800)
        XCTAssertEqual(hrs, "Estimated: 2 hr left to download, then ~1 min for one-time optimization")

        for line in [secs, mins, hrs].compactMap({ $0 }) {
            XCTAssertLessThanOrEqual(line.count, 76, "download estimate must stay compact for single-line fit: \(line)")
        }
    }
}
