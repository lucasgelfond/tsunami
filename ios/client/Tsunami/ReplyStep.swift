import Foundation

/// One thing a reply did. A reply is a list of them in the order they happened: it thinks, writes,
/// uses a tool, thinks again. Steps are only added at the end, and only the last one's text grows:
/// what the person has read stays where it is.
struct ReplyStep: Codable, Hashable, Identifiable {
    enum Kind: String, Codable { case thinking, text, tool }
    /// The same while the step grows, and after a return or a launch.
    let id: String
    let kind: Kind
    /// The thoughts or the words; for a tool, the id of its `ToolEvent`.
    var text: String
}

extension ChatMessage {
    /// What is drawn. Chats from before the steps have one text of each kind, shown as it was then.
    var shownSteps: [ReplyStep] {
        if let steps { return steps }
        var old: [ReplyStep] = []
        if !reasoning.isEmpty { old.append(.init(id: "thinking", kind: .thinking, text: reasoning)) }
        old += toolEvents.map { .init(id: $0.id, kind: .tool, text: $0.id) }
        if !content.isEmpty { old.append(.init(id: "text", kind: .text, text: content)) }
        return old
    }

    /// The tool of a step, as it stands now.
    func tool(_ step: ReplyStep) -> ToolEvent? {
        step.kind == .tool ? toolEvents.first { $0.id == step.text } : nil
    }
}
