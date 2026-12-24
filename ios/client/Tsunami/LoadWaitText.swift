import Foundation

/// What the chat says while its model loads: one line, the step in plain words with the model's name, and the time left
/// when the engine's counts give one. Never a percentage or a count: the bar under the line shows how far it is.
/// Pure Foundation, so that `run.sh unit` tests it.
enum LoadWaitText {
    /// With no change in the engine's stage or progress for this long, the line says it is taking longer than usual.
    static let slowAfter: TimeInterval = 180

    enum Kind: Equatable { case getting, preparing, loading }

    /// The stage the engine reports ("Reading model & planning memory…", "Preparing", "Initializing", kernel tuning), in words.
    static func kind(of stage: String) -> Kind {
        let s = stage.lowercased()
        if stage == firstTime { return .preparing }
        if s.contains("prepar") || s.contains("initializ") || s.contains("tun") || s.contains("kernel") || s.contains("compil") { return .preparing }
        if s.contains("read") || s.contains("plan") || s.contains("measur") || s.contains("memory") { return .getting }
        return .loading
    }

    /// The words for a model's first load on this phone.
    /// The person's own words. If a first load now takes seconds, change them here once the phone shows it (not before).
    static let firstTime = "Loading. The first time takes a few minutes."

    /// `firstTime`: this phone has no stored tuning yet, so the preparing stage takes minutes.
    /// `steps`: the engine's phases; the running one gives the words.
    /// `reloading`: a reply already begun waits for its model to come back.
    static func line(model: String, stage: String, steps: [LoadProgress.Step] = [], firstTime: Bool,
                     sinceChange: TimeInterval, reloading: Bool = false) -> String {
        if sinceChange >= slowAfter { return "Taking longer than usual. Still working." }
        let running = steps.first { $0.state == "running" }
        let left = running.flatMap(timeLeft)
        func line(_ verb: String) -> String { "\(verb) \(model)" + (left.map { ", \($0)" } ?? "…") }
        if reloading { return line("Reloading") }
        let first = firstTime || stage == Self.firstTime
        switch running?.key {
        case "measure": return "Checking this iPhone\u{2019}s speed…"
        case "plan": return "Planning memory for \(model)…"
        case "tune":
            if first, left == nil { return Self.firstTime }
            return line(running?.detail.lowercased().hasPrefix("tuning") == true ? "Tuning" : "Compiling")
        case "weights": return line("Loading")
        case "finalize": return "Finishing up…"
        default: break
        }
        switch kind(of: stage) {
        case .getting: return "Getting \(model) ready…"
        case .preparing: return first ? Self.firstTime : line("Loading")
        case .loading: return "Loading…"
        }
    }

    /// The time left in a step whose detail carries counts: "compiling kernels 48/116", "0.50 / 1.25 GB".
    private static func timeLeft(_ step: LoadProgress.Step) -> String? {
        guard step.key == "tune" || step.key == "weights",
              let (done, total) = pair(step.detail, of: #"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)"#) else { return nil }
        return timeLeft(done: done, total: total, elapsed: step.elapsed)
    }

    /// "about 40 s left" from how far a step is and how long that took on this phone; nil until a tenth is done and a few
    /// seconds have passed (before that the pace says little), and when it is all but done.
    static func timeLeft(done: Double, total: Double, elapsed: TimeInterval) -> String? {
        guard total > 0, done > 0, done / total >= 0.1, done < total, elapsed >= 3 else { return nil }
        let left = elapsed * (total - done) / done
        if left < 8 { return "a few seconds left" }
        if left < 90 { return "about \(Int((left / 5).rounded(.up)) * 5) s left" }
        return "about \(Int((left / 60).rounded())) min left"
    }

    /// Single-line download ETA shown above the download button:
    /// `"Estimated: 45s left to download, then ~1 min for one-time optimization"`.
    /// Truncates to minutes at >= 60 s (and hours at >= 60 min) so it always fits cleanly on one line.
    static func downloadEstimate(done: Double, total: Double, elapsed: TimeInterval) -> String? {
        guard total > 0, done > 0, done / total >= 0.1, done < total, elapsed >= 3 else { return nil }
        let left = elapsed * (total - done) / done
        let amount: String
        if left < 60 {
            let secs = max(5, Int((left / 5).rounded(.up)) * 5)
            amount = secs >= 60 ? "1 min" : "\(secs)s"
        } else if left < 3600 {
            let mins = max(1, Int((left / 60).rounded()))
            amount = mins >= 60 ? "1 hr" : "\(mins) min"
        } else {
            let hrs = max(1, Int((left / 3600).rounded()))
            amount = "\(hrs) hr"
        }
        return "Estimated: \(amount) left to download, then ~1 min for one-time optimization"
    }

    private static func pair(_ text: String, of pattern: String) -> (Double, Double)? {
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let m = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)), m.numberOfRanges == 3,
              let a = Range(m.range(at: 1), in: text), let b = Range(m.range(at: 2), in: text),
              let x = Double(text[a]), let y = Double(text[b]) else { return nil }
        return (x, y)
    }

    /// For VoiceOver on the bar: roughly how far along.
    static func spoken(fraction: Double) -> String {
        "about \(min(95, Int((min(max(fraction, 0), 1) * 100 / 5).rounded()) * 5)) percent"  // never "100" before it is ready
    }
}
