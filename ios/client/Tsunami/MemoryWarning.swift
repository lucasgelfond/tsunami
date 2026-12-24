import Foundation

/// The profile page's warning about too little free memory. Pure Foundation, so that the UI tests compile it too.
///
/// Free is what the memory bar says: the app's allowance, less what the setting takes and less the reserve. The figure the
/// page shows is rounded to 0.1 GB (decimal), and the warning goes by that figure, so the line and the number never disagree.
/// A setting that is over has less than nothing free, and is red. Saving stays allowed: this only warns.
enum MemoryWarning: String, Equatable {
    case orange, red

    static let text = "At least 1 GB of free memory is recommended"
    /// Below this many GB the line is there, orange; below `redBelow`, red.
    static let recommendedGB = 1.0, redBelow = 0.5

    /// The warning for this much free memory in bytes (negative where over); none from 1 GB up.
    static func of(freeBytes: Double) -> MemoryWarning? {
        let shown = (freeBytes / 1e8).rounded() / 10
        return shown < redBelow ? .red : shown < recommendedGB ? .orange : nil
    }
}

/// Pure memory budgeting for an optional speculative drafter (DFlash2 / DSpark / ANE).
enum DrafterBudget {
    static func freeBytes(budget: Double, margin: Double, baseUsed: Double, drafter: Double) -> Double {
        budget - margin - baseUsed - max(drafter, 0)
    }

    static func fits(budget: Double, margin: Double, baseUsed: Double, drafter: Double) -> Bool {
        freeBytes(budget: budget, margin: margin, baseUsed: baseUsed, drafter: drafter) >= 0
    }
}

/// Live memory pressure thresholds during active chat, plus the 32K large-MoE guidance for 8 GB iPhones.
enum LiveMemoryPressure: Equatable {
    case normal, warning, critical

    static let warningBytes: UInt64 = 900_000_000
    static let criticalBytes: UInt64 = 500_000_000
    /// Above this much `os_proc_available_memory()` headroom, a transient iOS
    /// `didReceiveMemoryWarningNotification` is not critical for this process.
    static let safeHeadroomBytes: UInt64 = 1_000_000_000

    static func of(availableBytes: UInt64, sawSystemWarning: Bool = false) -> LiveMemoryPressure {
        if availableBytes > 0 {
            if availableBytes < criticalBytes { return .critical }
            if availableBytes < warningBytes { return sawSystemWarning ? .critical : .warning }
            if availableBytes >= safeHeadroomBytes { return .normal }
            return sawSystemWarning ? .warning : .normal
        }
        return sawSystemWarning ? .warning : .normal
    }

    var message: String? { message(contextTokens: nil) }

    func message(contextTokens: Int?) -> String? {
        switch self {
        case .normal:
            return nil
        case .warning:
            return "Memory is getting tight — lower context or start a new chat if it slows down."
        case .critical:
            if let ctx = contextTokens, ctx > 32_768 {
                return "Very low memory — iOS may close the app. Lower context to 32K or switch models."
            }
            if let ctx = contextTokens, ctx <= 8_192 {
                return "Very low memory — iOS may close the app. Reduce experts in memory or switch models."
            }
            return "Very low memory — iOS may close the app. Lower context, reduce experts in memory, or switch models."
        }
    }

    /// On 8 GB-class iPhones, streamed 35B MoE models thrash above 32K context.
    static func shouldWarnLargeContext(modelBytes: Int64, contextTokens: Int, deviceTotalBytes: UInt64) -> Bool {
        modelBytes >= 10_000_000_000 && contextTokens > 32_768 && deviceTotalBytes > 0 && deviceTotalBytes <= 9_000_000_000
    }
}
