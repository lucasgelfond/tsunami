import XCTest
@testable import TsunamiCore

final class LoadProgressTests: XCTestCase {
    typealias Step = LoadProgress.Step

    private func five(_ states: [String], fractions: [Double?] = [nil, nil, nil, nil, nil], elapsed: [TimeInterval] = [0, 0, 0, 0, 0]) -> [Step] {
        zip(LoadProgress.order.indices, LoadProgress.order).map { i, key in
            Step(key: key, state: states[i], fraction: fractions[i], elapsed: elapsed[i])
        }
    }

    /// A first load as the phone showed it: measuring (no fraction) 6 s, planning 3 s, compiling 25 s, weights 4 s.
    private func firstLoad() -> [(t: TimeInterval, steps: [Step])] {
        var frames: [(TimeInterval, [Step])] = []
        for t in stride(from: 0.0, to: 45, by: 1) {
            let steps: [Step]
            if t < 6 { steps = five(["running", "pending", "pending", "pending", "pending"], elapsed: [t, 0, 0, 0, 0]) }
            else if t < 9 { steps = five(["done", "running", "pending", "pending", "pending"], elapsed: [6, t - 6, 0, 0, 0]) }
            else if t < 34 {
                let f = (t - 9) / 25
                steps = five(["done", "done", "running", "pending", "pending"], fractions: [nil, nil, f * 0.5 + 0.0001, nil, nil], elapsed: [6, 3, t - 9, 0, 0])
            } else if t < 38 { steps = five(["done", "done", "done", "running", "pending"], fractions: [nil, nil, nil, (t - 34) / 4, nil], elapsed: [6, 3, 25, t - 34, 0]) }
            else { steps = five(["done", "done", "done", "done", "running"], elapsed: [6, 3, 25, 4, t - 38]) }
            frames.append((t, steps))
        }
        return frames
    }

    func testMonotonicAndNeverFullOverAFirstLoad() {
        var last = -1.0
        for (t, steps) in firstLoad() {
            let f = LoadProgress.fraction(steps, elapsed: t)
            XCTAssertGreaterThanOrEqual(f, last - 1e-9, "went back at \(t) s")
            XCTAssertLessThan(f, 1, "full before ready at \(t) s")
            last = f
        }
        XCTAssertGreaterThan(last, 0.9, "the last stretch gets close to the end")
    }

    func testTheBarMovesEverySecondOfAPhaseThatReportsNothing() {
        var last = -1.0
        for t in 0..<20 {
            let f = LoadProgress.fraction(five(["running", "pending", "pending", "pending", "pending"], elapsed: [Double(t), 0, 0, 0, 0]))
            XCTAssertGreaterThan(f, last, "stood still at \(t) s of measuring")
            last = f
        }
        // Measuring has a sixth of the bar: after 20 s it has crept most of the way through its share, never to the end of it.
        XCTAssertGreaterThan(last, 0.1)
        XCTAssertLessThan(last, 0.16)
        XCTAssertLessThan(LoadProgress.fraction(five(["running", "pending", "pending", "pending", "pending"], elapsed: [10_000, 0, 0, 0, 0])), 0.16)
    }

    func testPhasesAreWeightedByTheirTimeNotEqually() {
        // Measuring done: a sixth of the bar, not a fifth as if the phases were equal.
        let afterMeasure = LoadProgress.fraction(five(["done", "pending", "pending", "pending", "pending"]))
        XCTAssertGreaterThan(afterMeasure, 0.1)
        XCTAssertLessThan(afterMeasure, 0.2)
        let afterWeights = LoadProgress.fraction(five(["done", "done", "done", "running", "pending"], elapsed: [0, 0, 0, 0, 0]))
        XCTAssertGreaterThan(afterWeights, 0.85)
    }

    func testAFractionIsUsedWhereOneIsSent() {
        let half = LoadProgress.fraction(five(["cached", "cached", "running", "pending", "pending"], fractions: [nil, nil, 0.5, nil, nil], elapsed: [0, 0, 1, 0, 0]))
        let early = LoadProgress.fraction(five(["cached", "cached", "running", "pending", "pending"], fractions: [nil, nil, 0.1, nil, nil], elapsed: [0, 0, 1, 0, 0]))
        // tune 25 of 30 weight: half of it is 12.5 of 30, 0.1 of it 2.5 of 30, whatever the seconds say
        XCTAssertEqual(half, 12.5 / 30.0, accuracy: 0.001)
        XCTAssertEqual(early, 2.5 / 30.0, accuracy: 0.001)
    }

    func testCachedPhasesCostNothing() {
        // A later load: measuring and kernels stored. Plan is done: the bar is mostly full already, (3 + 2 of 8 weight), not at a first load's few percent.
        let quick = LoadProgress.fraction(five(["cached", "done", "cached", "running", "pending"], fractions: [nil, nil, nil, 0.5, nil], elapsed: [0, 0, 0, 1, 0]))
        XCTAssertGreaterThan(quick, 0.6)
        // Everything cached but the last: not full, not zero.
        let nearly = LoadProgress.fraction(five(["cached", "cached", "cached", "done", "running"], elapsed: [0, 0, 0, 0, 0.1]))
        XCTAssertGreaterThan(nearly, 0.6)
        XCTAssertLessThanOrEqual(nearly, LoadProgress.ceiling)
        // A pending phase that the engine has gone past without running it is skipped too.
        let passed = LoadProgress.fraction(five(["pending", "done", "running", "pending", "pending"], fractions: [nil, nil, 0.5, nil, nil], elapsed: [0, 0, 1, 0, 0]))
        XCTAssertEqual(passed, 15.5 / 33.0, accuracy: 0.001)
    }

    func testAQuickLoadNeverGoesBackWhenAPhaseTurnsCached() {
        let t = LoadProgress.Tracker()
        let a = t.value(five(["cached", "done", "running", "pending", "pending"], elapsed: [0, 0, 3, 0, 0]), elapsed: 3, load: 1)
        let b = t.value(five(["cached", "done", "cached", "running", "pending"], elapsed: [0, 0, 0, 0.1, 0]), elapsed: 4, load: 1)
        XCTAssertGreaterThanOrEqual(b, a)
    }

    func testTheTrackerNeverGoesBackAndStartsAgainForANewLoad() {
        let t = LoadProgress.Tracker()
        let high = t.value(five(["done", "done", "running", "pending", "pending"], fractions: [nil, nil, 0.8, nil, nil]), elapsed: 100, load: "a")
        // The engine's fraction drops (a second round of measuring starts at 0 again).
        let dip = t.value(five(["running", "pending", "pending", "pending", "pending"], fractions: [0, nil, nil, nil, nil]), elapsed: 101, load: "a")
        XCTAssertEqual(dip, high)
        XCTAssertLessThan(t.value(five(["running", "pending", "pending", "pending", "pending"]), elapsed: 0, load: "b"), high, "a new load starts from the start")
    }

    func testNoPhasesYetStillMovesButSlowly() {
        let a = LoadProgress.fraction([], elapsed: 1)
        let b = LoadProgress.fraction([], elapsed: 20)
        XCTAssertGreaterThan(b, a)
        XCTAssertLessThan(LoadProgress.fraction([], elapsed: 100_000), 0.2)
    }

    func testAFailedOrFullySettledListNeverShowsFull() {
        XCTAssertLessThan(LoadProgress.fraction(five(["done", "done", "done", "done", "done"])), 1)
        XCTAssertLessThanOrEqual(LoadProgress.fraction(five(["cached", "cached", "cached", "cached", "cached"])), LoadProgress.ceiling)
    }

    /// The engine counts compiling as the first half of "tune"; on the phone nothing follows it.
    func testCompilingFillsItsWholeShare() {
        let nearlyDone = LoadProgress.Step(key: "tune", state: "running", detail: "compiling kernels 115/116", fraction: 0.5 * 115 / 116, elapsed: 50)
        XCTAssertGreaterThan(LoadProgress.completion(nearlyDone), 0.95)
    }

    /// A coarse fraction that does not change for a minute does not stop the bar.
    func testMeasuringKeepsMovingBetweenFractions() {
        func at(_ seconds: Double) -> Double {
            LoadProgress.completion(.init(key: "measure", state: "running", detail: "NVMe read curve", fraction: 0.1, elapsed: seconds))
        }
        XCTAssertGreaterThan(at(12), at(3) + 0.05)
    }
}
