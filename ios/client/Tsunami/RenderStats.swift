import Foundation
import QuartzCore

/// Simulator measurements of a streaming reply: how many times each view's body runs, and what a
/// reply's update costs. Printed once a second to the app's log while a reply streams.
@MainActor
enum RenderStats {
    #if DEBUG
    private static var bodies: [String: Int] = [:]
    private static var updates = 0
    private static var updateSeconds = 0.0
    private static var since = CFAbsoluteTimeGetCurrent()
    private static var frames = 0, slowFrames = 0
    private static var worstFrame = 0.0
    private static var lastFrame = 0.0
    private static var link: Ticker?

    /// Counts the frames the main thread manages, and the slow ones (over 25 ms).
    private final class Ticker: NSObject {
        @objc func tick(_ link: CADisplayLink) {
            MainActor.assumeIsolated {
                let now = link.timestamp
                if lastFrame > 0 {
                    let gap = now - lastFrame
                    frames += 1
                    if gap > 0.025 { slowFrames += 1 }
                    worstFrame = max(worstFrame, gap)
                }
                lastFrame = now
            }
        }
    }

    private static func startTicking() {
        guard link == nil else { return }
        let ticker = Ticker()
        link = ticker
        CADisplayLink(target: ticker, selector: #selector(Ticker.tick)).add(to: .main, forMode: .common)
    }

    /// A view's body ran.
    static func body(_ name: String) { bodies[name, default: 0] += 1 }

    private static var costs: [String: (count: Int, seconds: Double)] = [:]

    /// `name` took `seconds` (a piece of a body worth timing by itself).
    static func cost(_ name: String, _ seconds: Double) {
        let was = costs[name] ?? (0, 0)
        costs[name] = (was.count + 1, was.seconds + seconds)
    }

    /// A reply's update, which took `seconds`, was made.
    static func update(_ seconds: Double) {
        startTicking()
        updates += 1
        updateSeconds += seconds
        let now = CFAbsoluteTimeGetCurrent()
        guard now - since >= 1 else { return }
        var line = bodies.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
        for (name, was) in costs.sorted(by: { $0.key < $1.key }) {
            line += String(format: ", %@ %.2f ms avg over %d", name, was.seconds / Double(max(was.count, 1)) * 1000, was.count)
        }
        costs = [:]
        fputs(String(format: "tsunami-swift: stats: %d updates/s, %.2f ms each; frames %d, slow %d, worst %.0f ms; bodies: %@\n",
                     updates, updateSeconds / Double(max(updates, 1)) * 1000, frames, slowFrames, worstFrame * 1000, line), stderr)
        // The simulator's stand-in keeps these for the tests (TSUNAMI_STATS=1).
        if LaunchSwitches.environment["TSUNAMI_STATS"] == "1" {
            var request = URLRequest(url: EngineController.baseURL.appendingPathComponent("sim/stats"))
            request.httpMethod = "POST"
            request.httpBody = try? JSONSerialization.data(withJSONObject: ["updates": updates, "frames": frames, "slow": slowFrames, "bodies": bodies])
            URLSession.shared.dataTask(with: request).resume()
        }
        frames = 0
        slowFrames = 0
        worstFrame = 0
        bodies = [:]
        updates = 0
        updateSeconds = 0
        since = now
    }
    #else
    static func body(_ name: String) {}
    static func update(_ seconds: Double) {}
    static func cost(_ name: String, _ seconds: Double) {}
    #endif
}
