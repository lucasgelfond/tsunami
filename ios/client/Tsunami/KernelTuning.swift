import Foundation

/// When a load tunes the model's GPU kernels, and what it says while it does. Pure, so the rules
/// are tested on the Mac.
enum KernelTuning {
    /// The words of a first load, which tunes the kernels for this device.
    static let firstLoadStatus = LoadWaitText.firstTime

    /// Loads that may start tuning before the model is left at canonical defaults.
    static let maxAttempts = 3

    /// Whether a load of a model tunes its kernels: only in front (iOS stops the GPU work of an app
    /// that is not), only while the phone has not tuned the model, and not after `maxAttempts`
    /// loads that did not finish it (a model that takes the app down, a phone that keeps leaving).
    static func tunesOnLoad(inFront: Bool, tuned: Bool, attempts: Int) -> Bool {
        inFront && !tuned && attempts < maxAttempts
    }

    /// What the load's status line says: the first-time words while it tunes, else the engine's own.
    static func status(tuningFirstTime: Bool, loading: Bool, engine: String?) -> String {
        tuningFirstTime && loading ? firstLoadStatus : engine ?? ""
    }
}
