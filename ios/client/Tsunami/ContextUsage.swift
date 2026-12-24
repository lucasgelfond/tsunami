import Foundation

/// How much of the model's context the open chat fills, and with what. Pure Foundation, so that the UI tests compile it too.
///
/// Every figure is a count of tokens by the engine's own tokenizer, of exactly what is sent (`ContextMeter`). The parts add up
/// to `used`, and `used` and `free` to the window.
struct ContextUsage: Equatable {
    /// The loaded profile's context, in tokens.
    var window: Int
    /// The system prompt, with the few tokens the chat template puts around any request.
    var system = 0
    /// The definitions of the tools sent with the request.
    var tools = 0
    /// What the person and the model said, as the model is given it.
    var messages = 0
    /// What was attached to a message, and what the tools of the reply being written gave back.
    var files = 0
    /// The thoughts that are sent again: a reply that was stopped keeps them, and some models' templates keep every turn's.
    var reasoning = 0

    var used: Int { system + tools + messages + files + reasoning }
    var free: Int { max(window - used, 0) }
    /// 0 to 1: the ring.
    var fraction: Double { window > 0 ? min(Double(used) / Double(window), 1) : 0 }

    /// The ring's color: blue, orange from 85%, red from 95%.
    enum Tone: String, Equatable {
        case blue, orange, red
        static let orangeFrom = 0.85, redFrom = 0.95
        init(fraction: Double) { self = fraction >= Self.redFrom ? .red : fraction >= Self.orangeFrom ? .orange : .blue }
    }
    var tone: Tone { Tone(fraction: fraction) }

    /// The parts of the bar. `free` is the track.
    enum Part: String, Equatable { case messages, files, tools, system, reasoning, free }

    struct Row: Equatable, Identifiable {
        let part: Part
        let name: String
        let tokens: Int
        var id: Part { part }
    }

    /// The sheet's rows, in order; the reasoning's only where some is sent again.
    var rows: [Row] {
        [Row(part: .messages, name: "Messages", tokens: messages)]
            + (reasoning > 0 ? [Row(part: .reasoning, name: "Reasoning", tokens: reasoning)] : [])
            + [Row(part: .files, name: "Files and tool results", tokens: files),
               Row(part: .tools, name: "Tools", tokens: tools),
               Row(part: .system, name: "System prompt", tokens: system),
               Row(part: .free, name: "Free", tokens: free)]
    }

    /// A part's share of the window, 0 to 1.
    func share(_ tokens: Int) -> Double { window > 0 ? min(Double(tokens) / Double(window), 1) : 0 }

    /// The parts, from the engine's counts of the request: `bare` is a request with nothing said (system prompt and template),
    /// `total` the whole request, and the three others the same request without the attached files, without the thoughts sent
    /// again, and without the tool turns of the reply being written; nil where there is nothing to leave out.
    static func breakdown(window: Int, bare: Int, tools: Int, total: Int, withoutFiles: Int?, withoutThoughts: Int?, withoutRounds: Int?) -> ContextUsage {
        var files = 0, reasoning = 0
        if let smaller = withoutFiles { files += max(total - smaller, 0) }
        if let smaller = withoutThoughts { reasoning = max(total - smaller, 0) }
        if let smaller = withoutRounds { files += max(total - smaller, 0) }
        var usage = ContextUsage(window: window, system: bare, tools: tools, messages: 0, files: files, reasoning: reasoning)
        // The rest of the request is what was said.
        usage.messages = max(total - bare - tools - files - reasoning, 0)
        return usage
    }

    // MARK: the bar

    /// One part of the bar: its width in a track `width` points across, and the figure written inside it where it has room.
    struct Segment: Equatable {
        let part: Part
        let width: Double
        let label: String?
    }

    /// Narrowest segment that has its figure inside (13 pt semibold: "2.9K" is about 27 pt).
    static let labelRoom = 30.0
    /// The gap between two segments.
    static let gap = 2.0

    /// The bar's segments for a track `width` across, in the rows' order, without Free (the rest of the track). Widths are the
    /// share of the window, taken of the track less its gaps, so that the whole bar never runs past the track.
    func segments(width: Double) -> [Segment] {
        let shown = rows.filter { $0.part != .free && $0.tokens > 0 }
        let room = max(width - Self.gap * Double(max(shown.count - 1, 0)), 0)
        return shown.map { row in
            let w = room * share(row.tokens)
            return Segment(part: row.part, width: w, label: w >= Self.labelRoom ? Self.tokens(row.tokens) : nil)
        }
    }

    // MARK: how it is written

    /// Tokens as the context is named: 1K is 1,024. "13.4K", "32K", "950".
    static func tokens(_ count: Int) -> String {
        guard count >= 1000 else { return "\(count)" }
        let thousands = Double(count) / 1024
        let text = String(format: "%.1f", thousands)
        return (text.hasSuffix(".0") ? String(text.dropLast(2)) : text) + "K"
    }

    /// "41%", "4.5%": one decimal under 10%, none above; "<0.1%" for what is there but tiny.
    static func percent(_ share: Double) -> String {
        let value = share * 100
        if value <= 0 { return "0%" }
        if value < 0.1 { return "<0.1%" }
        if value >= 10 { return "\(Int(value.rounded()))%" }
        let text = String(format: "%.1f", value)
        return (text.hasSuffix(".0") ? String(text.dropLast(2)) : text) + "%"
    }

    var usedText: String { Self.percent(fraction) + " used" }
    var totalText: String { "\(Self.tokens(used)) of \(Self.tokens(window)) tokens" }

    /// The button under the sheet's card, from 85% (where the ring is orange): a new chat, with a reference to the chat's latest file
    /// in the composer if the chat wrote one. Nothing is sent by it.
    struct NewChatOffer: Equatable {
        let label: String
        /// What the composer starts with, for the person to edit; none without a file.
        let prefill: String?

        static func of(_ usage: ContextUsage, file: String?) -> NewChatOffer? {
            guard usage.tone != .blue else { return nil }
            guard let file, !file.isEmpty else { return NewChatOffer(label: "New chat", prefill: nil) }
            return NewChatOffer(label: "New chat with this file", prefill: "Continue with \(file)")
        }
    }
}
