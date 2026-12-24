import SwiftUI
import UIKit

/// The text of a call being written, in an area of its own: wrapped, with the whole text so far in it, scrolling by
/// itself, and following the end while the text comes (until the person scrolls up, and again when they scroll back to
/// the end: the rule of the chat's own list). Only the end of the text is touched when more comes, and UIKit lays out
/// only what is on screen.
struct StreamingText: UIViewRepresentable {
    /// What an edit replaces (shown as removed), or nil.
    var old: String?
    var text: String
    /// Follows the end while it is written; a finished text begins at its top.
    var follows: Bool
    var maxLines: CGFloat = 11

    static let font = UIFont.monospacedSystemFont(ofSize: 13, weight: .regular)
    static let lineHeight: CGFloat = 20.8
    static let inset = UIEdgeInsets(top: 8, left: 12, bottom: 8, right: 12)

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> AreaTextView {
        let view = AreaTextView()
        Self.configure(view)
        view.delegate = context.coordinator
        view.owner = context.coordinator
        context.coordinator.view = view
        return view
    }

    static func configure(_ view: AreaTextView) {
        view.isEditable = false
        view.isSelectable = true
        view.backgroundColor = UIColor(Theme.ground)
        view.textContainerInset = inset
        view.textContainer.lineFragmentPadding = 0
        view.textContainer.widthTracksTextView = true
        view.layoutManager.allowsNonContiguousLayout = true
        view.alwaysBounceVertical = false
        view.showsVerticalScrollIndicator = true
        view.layer.cornerRadius = 12
        view.clipsToBounds = true
        view.accessibilityIdentifier = "tool-text"
    }

    func updateUIView(_ view: AreaTextView, context: Context) {
        context.coordinator.apply(old: old, text: text, follows: follows)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, uiView view: AreaTextView, context: Context) -> CGSize? {
        let width = proposal.width ?? 320
        let cap = Self.inset.top + Self.inset.bottom + maxLines * Self.lineHeight
        let coordinator = context.coordinator
        // It grows with its text until it is as tall as it will be, and is not measured again after that.
        if coordinator.reachedCap { return CGSize(width: width, height: cap) }
        let wanted = view.sizeThatFits(CGSize(width: width, height: .greatestFiniteMagnitude)).height
        let height = min(max(wanted, Self.inset.top + Self.inset.bottom + Self.lineHeight), cap)
        if wanted >= cap { coordinator.reachedCap = true }
        return CGSize(width: width, height: height)
    }

    final class Coordinator: NSObject, UITextViewDelegate {
        weak var view: AreaTextView?
        var reachedCap = false
        /// Following the end: until the person scrolls up.
        private(set) var following = true
        private var oldApplied = 0, newApplied = 0
        private var oldGuard: [UInt8] = [], newGuard: [UInt8] = []
        private var oldAtLineStart = true, newAtLineStart = true
        private var begun = false
        /// Which part was appended last: what an edit removes (true) or the rest.
        private var lastWasOld: Bool?
        /// Updates and the time they took, for the measurement (debug builds read it).
        var lastApplyMilliseconds = 0.0

        private static let paragraph: NSParagraphStyle = {
            let style = NSMutableParagraphStyle()
            style.minimumLineHeight = StreamingText.lineHeight
            style.maximumLineHeight = StreamingText.lineHeight
            // A line that wraps goes on a little in from the line it belongs to.
            style.headIndent = 14
            style.lineBreakMode = .byWordWrapping
            return style
        }()

        func apply(old: String?, text: String, follows follow: Bool) {
            guard let view else { return }
            let began = CFAbsoluteTimeGetCurrent()
            defer { lastApplyMilliseconds = (CFAbsoluteTimeGetCurrent() - began) * 1000 }
            if !begun { begun = true; following = follow }
            let storage = view.textStorage
            var added = false
            if let old {
                if let more = AreaRules.suffix(of: old, after: oldApplied, guardBytes: oldGuard) {
                    if !more.isEmpty { append(more, to: storage, gutter: "− ", color: UIColor(Theme.muted), isOld: true); added = true }
                } else { rebuild(old: old, text: text); return }
            }
            if let more = AreaRules.suffix(of: text, after: newApplied, guardBytes: newGuard) {
                if !more.isEmpty { append(more, to: storage, gutter: old == nil ? nil : "+ ", color: old == nil ? UIColor(Theme.muted) : UIColor(Theme.text), isOld: false); added = true }
            } else { rebuild(old: old, text: text); return }
            if let old { oldApplied = old.utf8.count; oldGuard = AreaRules.guardBytes(of: old) }
            newApplied = text.utf8.count; newGuard = AreaRules.guardBytes(of: text)
            if added, follow, following { scrollToEnd(view) }
        }

        /// The text is not what was shown (it changed under the area): start again.
        private func rebuild(old: String?, text: String) {
            guard let view else { return }
            view.textStorage.setAttributedString(NSAttributedString())
            oldApplied = 0; newApplied = 0; oldGuard = []; newGuard = []; oldAtLineStart = true; newAtLineStart = true; lastWasOld = nil
            apply(old: old, text: text, follows: following)
        }

        /// Only the end of the storage is changed. A line starts with its gutter (− or +) where there is one.
        private func append(_ piece: String, to storage: NSTextStorage, gutter: String?, color: UIColor, isOld: Bool) {
            // (The line-start flags are read and written here, not passed in: two accesses to one stored property would collide.)
            var atLineStart = isOld ? oldAtLineStart : newAtLineStart
            defer { if isOld { oldAtLineStart = atLineStart } else { newAtLineStart = atLineStart } }
            let attributes: [NSAttributedString.Key: Any] = [.font: StreamingText.font, .foregroundColor: color, .paragraphStyle: Self.paragraph]
            let quiet: [NSAttributedString.Key: Any] = [.font: StreamingText.font, .foregroundColor: UIColor(Theme.muted), .paragraphStyle: Self.paragraph]
            let out = NSMutableAttributedString()
            // From the other part of an edit, and not at the start of a line: a line of its own.
            let last: Character? = storage.length > 0 ? Character(UnicodeScalar((storage.string as NSString).character(at: storage.length - 1)) ?? " ") : nil
            let separator = AreaRules.separator(lastShown: last, changedPart: lastWasOld != nil && lastWasOld != isOld)
            if !separator.isEmpty { out.append(NSAttributedString(string: separator, attributes: attributes)); atLineStart = true; if isOld { newAtLineStart = true } else { oldAtLineStart = true } }
            lastWasOld = isOld
            var first = true
            for line in piece.split(separator: "\n", omittingEmptySubsequences: false) {
                if !first { out.append(NSAttributedString(string: "\n", attributes: attributes)); atLineStart = true }
                first = false
                if line.isEmpty { continue }
                if atLineStart, let gutter { out.append(NSAttributedString(string: gutter, attributes: quiet)) }
                atLineStart = false
                out.append(NSAttributedString(string: String(line), attributes: attributes))
            }
            storage.beginEditing()
            storage.append(out)
            storage.endEditing()
        }

        /// True while the area scrolls itself: that is not the person's scrolling and must not decide whether the end is followed.
        private var scrollingItself = false

        private func scrollToEnd(_ view: AreaTextView) {
            // Not while a finger has it (or it is still coasting from one): the person's scrolling is not to be pulled back.
            if view.isTracking || view.isDragging || view.isDecelerating { return }
            // contentSize is brought up to date by a layout pass (only what is new is laid out: the layout is not contiguous).
            view.layoutIfNeeded()
            let y = max(view.contentSize.height - view.bounds.height + view.adjustedContentInset.bottom, -view.adjustedContentInset.top)
            scrollingItself = true
            view.setContentOffset(CGPoint(x: 0, y: y), animated: false)
            scrollingItself = false
        }

        // A finger on the area: the chat does not move under it (and not while it coasts).
        func scrollViewWillBeginDragging(_ scrollView: UIScrollView) { ChatFollow.held = true }
        func scrollViewDidEndDragging(_ scrollView: UIScrollView, willDecelerate decelerate: Bool) { if !decelerate { ChatFollow.held = false } }
        func scrollViewDidEndDecelerating(_ scrollView: UIScrollView) { ChatFollow.held = false }

        // The person's own scrolling decides whether the text is followed.
        func scrollViewDidScroll(_ scrollView: UIScrollView) {
            guard !scrollingItself, scrollView.isTracking || scrollView.isDragging || scrollView.isDecelerating else { return }
            following = AreaRules.follows(offsetY: Double(scrollView.contentOffset.y), contentHeight: Double(scrollView.contentSize.height),
                                          viewHeight: Double(scrollView.bounds.height))
        }
    }
}

/// A text view that gives a drag it cannot use to the list around it: at its top, a drag down; at its end, a drag up.
final class AreaTextView: UITextView {
    weak var owner: StreamingText.Coordinator?

    override func gestureRecognizerShouldBegin(_ gesture: UIGestureRecognizer) -> Bool {
        guard gesture === panGestureRecognizer else { return super.gestureRecognizerShouldBegin(gesture) }
        // Nothing to scroll: the list's.
        if contentSize.height <= bounds.height + 1 { return false }
        let velocity = panGestureRecognizer.velocity(in: self)
        guard abs(velocity.y) > abs(velocity.x) else { return super.gestureRecognizerShouldBegin(gesture) }
        let atTop = contentOffset.y <= -adjustedContentInset.top + 0.5
        let atEnd = contentOffset.y + bounds.height >= contentSize.height + adjustedContentInset.bottom - 0.5
        if velocity.y > 0, atTop { return false }
        if velocity.y < 0, atEnd { return false }
        return super.gestureRecognizerShouldBegin(gesture)
    }

    #if DEBUG
    /// The end of the text, for a test (computed when asked for, never while the text comes). Debug builds only: in the app
    /// the text view reads as itself.
    override var accessibilityLabel: String? {
        get { String(textStorage.string.suffix(3000)) }
        set {}
    }

    /// What a test can read of the area (computed when asked for, never while the text comes).
    override var accessibilityValue: String? {
        get {
            let end = contentOffset.y + bounds.height >= contentSize.height - 2
            // In the text container's own coordinates (without the inset): the first character of the first line in view.
            let point = CGPoint(x: 1, y: max(contentOffset.y - textContainerInset.top, 0) + 1)
            let index = min(layoutManager.characterIndex(for: point, in: textContainer, fractionOfDistanceBetweenInsertionPoints: nil), textStorage.length)
            let string = textStorage.string as NSString
            var top = 0
            string.enumerateSubstrings(in: NSRange(location: 0, length: index), options: [.byLines, .substringNotRequired]) { _, _, _, _ in top += 1 }
            var logical = 0, visual = 0
            string.enumerateSubstrings(in: NSRange(location: 0, length: string.length), options: [.byLines, .substringNotRequired]) { _, _, _, _ in logical += 1 }
            layoutManager.enumerateLineFragments(forGlyphRange: NSRange(location: 0, length: layoutManager.numberOfGlyphs)) { _, _, _, _, _ in visual += 1 }
            return "follow=\(owner?.following ?? false) atEnd=\(end) top=\(top) logical=\(logical) visual=\(visual) width=\(Int(contentSize.width))/\(Int(bounds.width)) height=\(Int(contentSize.height))/\(Int(bounds.height)) offset=\(Int(contentOffset.y)) inset=\(Int(adjustedContentInset.top))/\(Int(adjustedContentInset.bottom))"
        }
        set {}
    }
    #endif
}

#if DEBUG
/// Simulator: TSUNAMI_MEASURE_AREA=1 measures what one update of the text area costs the main thread at 1K, 10K and
/// 40K characters (the text of a call, in pieces of 12 characters), and writes it to /tmp/tsunami-area-bench.txt.
@MainActor
enum AreaBenchmark {
    static func runIfAsked() {
        guard ProcessInfo.processInfo.environment["TSUNAMI_MEASURE_AREA"] == "1" else { return }
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(2))
            guard let scene = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first else { return }
            let window = UIWindow(windowScene: scene)
            window.frame = CGRect(x: 0, y: 0, width: 390, height: 400)
            window.windowLevel = UIWindow.Level(rawValue: -10)
            window.rootViewController = UIViewController()
            window.isHidden = false
            let view = AreaTextView(frame: CGRect(x: 0, y: 0, width: 390, height: 240))
            StreamingText.configure(view)
            let coordinator = StreamingText.Coordinator()
            view.delegate = coordinator
            view.owner = coordinator
            coordinator.view = view
            window.rootViewController?.view.addSubview(view)
            // The text of a call: lines of about 70 characters, with a quote and a backslash in them; its arguments as JSON.
            func line(_ i: Int) -> String { "Line \(i): \"quoted\" \\ back, café, and some more words to fill it\n" }
            var text = ""
            var out = "area update, main thread, ms (apply + layout; and the reading of the call's arguments)\n"
            var line1 = 0
            for target in [1_000, 10_000, 40_000] {
                while text.count < target - 360 { line1 += 1; text += line(line1) }
                var applyTimes: [Double] = [], parseTimes: [Double] = [], finishedTimes: [Double] = []
                for _ in 0..<30 {
                    var piece = ""
                    while piece.count < 12 { line1 += 1; piece += String(line(line1).prefix(12 - piece.count)) }
                    text += piece
                    let arguments = "{\"action\":\"write\",\"name\":\"a.md\",\"text\":\"" + (text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"").replacingOccurrences(of: "\n", with: "\\n"))
                    let p0 = CFAbsoluteTimeGetCurrent()
                    _ = ToolWriting.parts(tool: "files", arguments: arguments)
                    parseTimes.append((CFAbsoluteTimeGetCurrent() - p0) * 1000)
                    // A finished call of this size higher up in the reply, read again (the cost the step views avoid by not being drawn again).
                    let f0 = CFAbsoluteTimeGetCurrent()
                    if let use = ToolUse(name: "files", arguments: arguments + "\"}") { _ = use.writingParts; _ = use.line(running: false, refused: false); _ = use.detail }
                    finishedTimes.append((CFAbsoluteTimeGetCurrent() - f0) * 1000)
                    let t0 = CFAbsoluteTimeGetCurrent()
                    coordinator.apply(old: nil, text: text, follows: true)
                    view.layoutIfNeeded()
                    applyTimes.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                }
                func stats(_ v: [Double]) -> String { String(format: "avg %.3f, max %.3f", v.reduce(0, +) / Double(v.count), v.max() ?? 0) }
                out += "\(target / 1000)K characters: apply \(stats(applyTimes)); reading the arguments \(stats(parseTimes)); a finished call read again \(stats(finishedTimes))\n"
            }
            try? out.write(toFile: "/tmp/tsunami-area-bench.txt", atomically: true, encoding: .utf8)
            window.isHidden = true
        }
    }
}
#endif

/// Simulator only: TSUNAMI_UNFIX=writing,cut,early,names switches single fixes off, to show that
/// their tests fail without them. Always false in a release build.
enum WritingFix {
    static func off(_ name: String) -> Bool {
        #if DEBUG
        return (ProcessInfo.processInfo.environment["TSUNAMI_UNFIX"] ?? "").split(separator: ",").contains { $0 == name }
        #else
        return false
        #endif
    }
}

