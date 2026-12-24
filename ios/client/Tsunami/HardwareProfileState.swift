import Foundation

/// Pure state logic for the hardware profile rows so unit tests can verify which row shows
/// the loading spinner at each step without running the Metal engine.
enum HardwareProfileState {
    struct RowStatus: Equatable {
        let key: String
        let done: Bool
    }

    enum LaunchRoute: Equatable {
        case chat
        case pickModel
        case runHardware
    }

    /// Where launch should route given whether the engine reports all hardware points stored,
    /// whether a model is downloaded, and whether this device already completed hardware
    /// profiling in an earlier launch/build. Once profiled, upgrading the app or loading a
    /// new model must never re-open the full-screen hardware profile onboarding.
    static func launchRoute(measured: Bool, hasModel: Bool, measuredBefore: Bool = false) -> LaunchRoute {
        if measured || (measuredBefore && hasModel) {
            return hasModel ? .chat : .pickModel
        }
        return .runHardware
    }

    /// Which row should display the loading spinner right now.
    /// Uses the engine's explicitly reported `active` row whenever that row is still running,
    /// so the spinner tracks each individual benchmark (`memory`, `gpu`, `kv`, `storage`,
    /// `unpacking`) instead of staying pinned on the first undone row (`storage`).
    /// Falls back to the first undone row when `reportedActive` is nil (e.g. `models`).
    static func activeRowKey(rows: [RowStatus], reportedActive: String?) -> String? {
        if let active = reportedActive, rows.contains(where: { $0.key == active && !$0.done }) {
            return active
        }
        return rows.first(where: { !$0.done })?.key
    }
}
