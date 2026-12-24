import XCTest
@testable import TsunamiCore

final class HardwareProfileTests: XCTestCase {
    private let allPending: [HardwareProfileState.RowStatus] = [
        .init(key: "storage", done: false),
        .init(key: "memory", done: false),
        .init(key: "gpu", done: false),
        .init(key: "unpacking", done: false),
        .init(key: "kv", done: false),
        .init(key: "models", done: false),
    ]

    /// Regression test: the engine runs memory/gpu/kv probes before storage. The spinner must
    /// follow each individual active step reported by the engine, not stay stuck on "storage".
    func testSpinnerFollowsEachIndividualActiveStepInsteadOfStickingOnStorage() {
        for active in ["memory", "gpu", "kv", "storage", "unpacking", "models"] {
            XCTAssertEqual(
                HardwareProfileState.activeRowKey(rows: allPending, reportedActive: active),
                active,
                "spinner should highlight \(active) when the engine reports it active"
            )
        }
    }

    func testDoneActiveStepFallsBackToNextUndoneStep() {
        let rows: [HardwareProfileState.RowStatus] = [
            .init(key: "storage", done: true),
            .init(key: "memory", done: true),
            .init(key: "gpu", done: true),
            .init(key: "unpacking", done: true),
            .init(key: "kv", done: true),
            .init(key: "models", done: false),
        ]
        XCTAssertEqual(HardwareProfileState.activeRowKey(rows: rows, reportedActive: "kv"), "models")
        XCTAssertEqual(HardwareProfileState.activeRowKey(rows: rows, reportedActive: nil), "models")
    }

    func testAllDoneReturnsNil() {
        let rows = allPending.map { HardwareProfileState.RowStatus(key: $0.key, done: true) }
        XCTAssertNil(HardwareProfileState.activeRowKey(rows: rows, reportedActive: "storage"))
        XCTAssertNil(HardwareProfileState.activeRowKey(rows: rows, reportedActive: nil))
    }

    /// Regression test: once hardware profiling has run, launching the app (even with no
    /// downloaded model yet, when switching/downloading a new model, or after an engine
    /// upgrade adds a few incremental points) must never re-run the hardware profile screen.
    func testMeasuredDeviceNeverRerunsHardwareProfile() {
        XCTAssertEqual(HardwareProfileState.launchRoute(measured: false, hasModel: false, measuredBefore: false), .runHardware)
        XCTAssertEqual(HardwareProfileState.launchRoute(measured: false, hasModel: true, measuredBefore: false), .runHardware)
        XCTAssertEqual(
            HardwareProfileState.launchRoute(measured: true, hasModel: false, measuredBefore: true),
            .pickModel,
            "a measured device with no model must go directly to model selection, not re-run hardware profiling"
        )
        XCTAssertEqual(
            HardwareProfileState.launchRoute(measured: true, hasModel: true, measuredBefore: true),
            .chat,
            "a measured device with a model must go straight to chat"
        )
        XCTAssertEqual(
            HardwareProfileState.launchRoute(measured: false, hasModel: true, measuredBefore: true),
            .chat,
            "an already-calibrated device with a downloaded model must never pop up hardware profiling over a model load after an upgrade"
        )
    }
}
