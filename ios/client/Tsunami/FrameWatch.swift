import UIKit

/// Tells the engine while the screen scrolls, and in development builds counts the frames the
/// app was late for, a line a second in the log beside the engine's own ([watch]).
///
/// It knows of scrolling from the main run loop, which runs in a mode of its own from the
/// finger's first move until the list has come to rest: no view has to say it. What it counts
/// is the app's own lateness. A frame the system draws late, as the GPU was taken, is not seen
/// here: Apple's hitch measurement sees it (UITests/ScrollTests, on an iPhone).
@MainActor
final class FrameWatch: NSObject {
    static let shared = FrameWatch()

    func start() {
        guard observer == nil else { return }
        let activities = CFRunLoopActivity.entry.rawValue | CFRunLoopActivity.exit.rawValue
        let observer = CFRunLoopObserverCreateWithHandler(nil, activities, true, 0) { _, activity in
            MainActor.assumeIsolated { FrameWatch.shared.tracking(activity == .entry) }
        }
        self.observer = observer
        CFRunLoopAddObserver(CFRunLoopGetMain(), observer, CFRunLoopMode(RunLoop.Mode.tracking.rawValue as CFString))
        #if !APP_STORE
        if let seconds = LaunchSwitches.environment["TSUNAMI_SCROLL"].flatMap(Double.init) {
            Task { await script(every: seconds) }
        }
        #endif
    }
    private var observer: CFRunLoopObserver?

    /// The mode may be left and entered again within one movement: it ends when it stays left.
    private func tracking(_ now: Bool) {
        ending?.cancel()
        ending = nil
        if now { return moves(true, by: "finger") }
        ending = Task {
            try? await Task.sleep(for: .milliseconds(150))
            if !Task.isCancelled { moves(false, by: "finger") }
        }
    }
    private var ending: Task<Void, Never>?

    private func moves(_ now: Bool, by whom: String) {
        tsunami_screen_moves(now)
        #if !APP_STORE
        if now { count(by: whom) } else { report(); link?.invalidate(); link = nil }
        #endif
    }

    #if !APP_STORE
    private var link: CADisplayLink?
    private var who = ""
    private var began: CFTimeInterval = 0, last: CFTimeInterval = 0
    private var shown = 0, missed = 0, longest: CFTimeInterval = 0

    private func count(by whom: String) {
        guard link == nil else { return }
        who = whom
        reset()
        let link = CADisplayLink(target: self, selector: #selector(frame(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
        link.add(to: .main, forMode: .common)
        self.link = link
    }
    private func reset() { (began, last, shown, missed, longest) = (0, 0, 0, 0, 0) }

    @objc private func frame(_ link: CADisplayLink) {
        let now = link.timestamp
        if scripted { step(link) }
        guard last > 0 else { (began, last) = (now, now); return }
        // As many frames as the gap is long, less the one that is here.
        let gap = now - last
        shown += 1
        missed += max(Int((gap / max(link.duration, 1 / 240)).rounded()) - 1, 0)
        longest = max(longest, gap)
        last = now
        if now - began >= 1 { report(); (began, shown, missed, longest) = (now, 0, 0, 0) }
    }

    private func report() {
        guard shown > 0, last > began else { return }
        fputs(String(format: "tsunami-swift: frames (%@) %.1f s: %d shown, %d missed, longest gap %.0f ms\n", who, last - began, shown, missed, longest * 1000), stderr)
    }

    // MARK: a scroll without a finger

    /// TSUNAMI_SCROLL=<seconds>: from launch on, that long scrolling the longest list on screen up and
    /// down, and as long at rest, so that one reply gives the speed with and without.
    private var scripted = false
    private weak var list: UIScrollView?
    private var phase = 0.0

    private func script(every seconds: Double) async {
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(seconds))
            guard let list = Self.longestList(), list.contentSize.height > list.bounds.height * 1.5 else { continue }
            self.list = list
            (phase, scripted) = (0, true)
            moves(true, by: "script")
            try? await Task.sleep(for: .seconds(seconds))
            moves(false, by: "script")
            scripted = false
        }
    }

    /// About 1500 points a second at its fastest, as a quick finger does.
    private func step(_ link: CADisplayLink) {
        guard let list else { return }
        phase += min(link.targetTimestamp - link.timestamp, 0.1)
        let top = -list.adjustedContentInset.top
        let end = max(list.contentSize.height + list.adjustedContentInset.bottom - list.bounds.height, top)
        let reach = min(end - top, 1500)
        list.contentOffset.y = end - reach * (1 - cos(phase * 2)) / 2
    }

    private static func longestList() -> UIScrollView? {
        var found: UIScrollView?
        func look(_ view: UIView) {
            if let list = view as? UIScrollView, !(view is UITextView), list.bounds.height > 200, list.contentSize.height > found?.contentSize.height ?? 0 { found = list }
            view.subviews.forEach(look)
        }
        UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow }.forEach(look)
        return found
    }
    #endif
}
