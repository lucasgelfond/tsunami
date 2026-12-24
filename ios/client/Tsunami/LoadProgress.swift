import Foundation

/// How far along a model load is, for the thin bar under the chat's load line. Pure Foundation, so that `run.sh unit` tests it.
///
/// The engine's own fraction is finished phases / 5, and its measuring phase reports little, so the bar would sit near
/// zero for most of a first load. Here each phase has a share of the bar by how long it typically takes. Measured on an
/// iPhone 16 Pro Max before the fast first load: 42 s measuring, 25 s compiling kernels, 2 s reading weights. The shares
/// below are what a first load of LFM 3 should take now that measuring leaves out what no load waits on (to be checked on
/// the phone): about 6 s measuring, 3 s planning, 25 s compiling, 4 s reading weights. A phase that
/// reports a fraction uses it; one that does not creeps towards the end of its share by the time spent in it, and never
/// reaches it. A phase that is "cached" (or that the engine passed by without running) costs nothing, so a quick later
/// load does not look like a slow one. The bar never goes back and is never full while the model is not ready.
enum LoadProgress {
    /// One phase as the engine reports it, with the time the app has seen it running.
    struct Step: Equatable {
        var key: String
        /// pending | running | done | cached | failed
        var state: String
        var detail: String = ""
        /// The engine's fraction for the phase, when it sends one.
        var fraction: Double? = nil
        /// Seconds since the phase began, as the app saw it.
        var elapsed: TimeInterval = 0
    }

    /// Typical seconds in each phase on a first load: its share of the bar, and the time scale of its creep.
    static let typical: [String: TimeInterval] = ["measure": 6, "plan": 3, "tune": 25, "weights": 4, "finalize": 1]
    static let order = ["measure", "plan", "tune", "weights", "finalize"]
    /// A phase without a fraction creeps to this much of its share.
    static let creepCeiling = 0.9
    /// The bar stops here until the model is ready (and then goes away).
    static let ceiling = 0.98

    /// 0 ... `ceiling`. `elapsed`: seconds since the load began, used only when the engine has sent no phases yet.
    static func fraction(_ steps: [Step], elapsed: TimeInterval = 0) -> Double {
        guard !steps.isEmpty else { return min(ceiling, creepCeiling * 0.1 * (1 - exp(-elapsed / 30))) }
        let lastActive = steps.lastIndex { $0.state == "running" || $0.state == "done" || $0.state == "cached" }
        var total = 0.0, done = 0.0
        for (index, step) in steps.enumerated() {
            let weight = typical[step.key] ?? 5
            // Cached costs nothing; so does a pending phase that a later one has already passed.
            if step.state == "cached" { continue }
            if step.state == "pending", let lastActive, index < lastActive { continue }
            total += weight
            done += weight * completion(step)
        }
        guard total > 0 else { return 0 }
        return min(ceiling, max(0, done / total))
    }

    /// How much of its own share a phase has done, 0 ... 1.
    static func completion(_ step: Step) -> Double {
        switch step.state {
        case "done", "cached": return 1
        case "running":
            let creep = creepCeiling * (1 - exp(-max(0, step.elapsed) / (typical[step.key] ?? 5)))
            guard let f = step.fraction, f > 0 else { return creep }
            // The engine keeps the second half of "tune" for tuning kernels, which a load on the phone puts off: compiling
            // is then all of it, and the bar would stop halfway and jump.
            if step.key == "tune" { return min(0.99, step.detail.hasPrefix("compiling") ? f * 2 : f) }
            // Measuring reports few, coarse fractions, minutes apart: keep moving between them.
            return min(0.99, step.key == "measure" ? max(f, creep) : f)
        default: return 0
        }
    }

    /// Keeps the bar from going back: one per load, fed each time the line redraws.
    final class Tracker {
        private(set) var best = 0.0
        private var loadID: AnyHashable?
        /// `load`: anything that is the same for the whole of one load (when it began); a different one starts again.
        func value(_ steps: [Step], elapsed: TimeInterval, load: AnyHashable?) -> Double {
            if load != loadID { loadID = load; best = 0 }
            best = max(best, fraction(steps, elapsed: elapsed))
            return best
        }
    }
}
