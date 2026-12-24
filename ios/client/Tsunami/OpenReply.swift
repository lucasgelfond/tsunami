import Foundation

/// A reply that is not finished: all the model needs to go on with it from its last token.
/// Kept with the message, on disk too, until the reply ends or the person stops it.
///
/// The tokens are the model's own. Text turned into tokens again can end in other ones, and
/// a continuation after those would not be the reply that was cut off; the engine would also
/// have to read the whole chat again, as its state belongs to exactly the tokens it made.
struct OpenReply: Codable, Hashable {
    struct Call: Codable, Hashable {
        var id: String, name: String, arguments: String
        /// What the tool said; none while it has not run.
        var result: String? = nil
        /// The question the person said yes to, before the call was all there. One answer is for one call,
        /// also after a launch, and for what was asked: a call that ends up as another one is asked about again.
        var allowed: String? = nil

        /// The arguments are a whole JSON object, as the engine's template requires of a call it is given back.
        var isWhole: Bool { (try? JSONSerialization.jsonObject(with: Data(arguments.utf8))) is [String: Any] }
        static let lostResult = "Not saved: the call was cut off before it was finished, so nothing was done."
        /// What the model is given of the call: itself when whole; else only what is known of it (its action and name), which says
        /// that it was not saved. A call that was cut off, stopped or never saved is never sent as written.
        var sentArguments: String {
            isWhole ? arguments : ToolUse(name: name, arguments: arguments)?.refusedArguments ?? "{}"
        }
    }
    /// One turn of the model that ended in tool calls.
    struct Round: Codable, Hashable {
        var content: String, reasoning: String
        var calls: [Call]
    }

    /// The turns before the one being written.
    var rounds: [Round] = []
    /// The turn being written: its tokens, and what was read from exactly those. A call in it
    /// may be cut off anywhere; it goes on there too.
    var tokens: [UInt32] = []
    var content = ""
    var reasoning = ""
    var calls: [Call] = []

    /// Those turns and their results as the model is given them.
    var messages: [[String: Any]] {
        rounds.flatMap { round in
            [[
                "role": "assistant", "content": round.content,
                "tool_calls": round.calls.map { call in
                    ["id": call.id, "type": "function", "function": ["name": call.name, "arguments": call.sentArguments]] as [String: Any]
                },
            ]] + round.calls.map { ["role": "tool", "tool_call_id": $0.id, "content": $0.result ?? ($0.isWhole ? "" : Call.lostResult)] }
        }
    }

    /// Everything the reply did so far, in order, with the turn being written as it stands.
    func steps(content: String, reasoning: String, calls: [Call]) -> [ReplyStep] {
        (rounds + [Round(content: content, reasoning: reasoning, calls: calls)]).enumerated().flatMap { number, round -> [ReplyStep] in
            (round.reasoning.isEmpty ? [] : [ReplyStep(id: "\(number) thinking", kind: .thinking, text: round.reasoning)])
                + (round.content.isEmpty ? [] : [ReplyStep(id: "\(number) text", kind: .text, text: round.content)])
                + round.calls.filter { !$0.name.isEmpty }.map { ReplyStep(id: $0.id, kind: .tool, text: $0.id) }
        }
    }

    /// All of its words, and all of its thoughts: for Copy, the search and the history.
    func shown(content: String, reasoning: String) -> (content: String, reasoning: String) {
        func joined(_ parts: [String]) -> String { parts.filter { !$0.isEmpty }.joined(separator: "\n\n") }
        return (joined(rounds.map(\.content) + [content]), joined(rounds.map(\.reasoning) + [reasoning]))
    }
}
