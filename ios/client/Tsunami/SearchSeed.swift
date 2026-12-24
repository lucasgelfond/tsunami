#if DEBUG
import Foundation

extension ChatStore {
    /// Simulator only: TSUNAMI_SEED_SEARCH=1 adds chats that mention "read", for the search
    /// with hits: a long title, a long line with the match, an older day. In memory only.
    func seedSearchChatsIfAsked() {
        guard LaunchSwitches.environment["TSUNAMI_SEED_SEARCH"] == "1", !sessions.contains(where: { $0.id.hasPrefix("seed_search") }) else { return }
        func chat(_ id: String, _ title: String, days: Double, _ said: String) -> ChatSession {
            ChatSession(id: "seed_search_\(id)", title: title, updatedAt: Date().addingTimeInterval(-days * 86400), modelId: "", messages: [
                ChatMessage(role: "user", content: said),
                ChatMessage(role: "assistant", content: "Noted."),
            ])
        }
        sessions += [
            chat("long", "The kernel reads each row once, then every expert is read again from storage when the cache misses",
                 days: 40, "Does the kernel read each row once, or does it read the whole table again for every token that it writes, and how would I tell from the trace that the cache is missing?"),
            chat("short", "Reading list", days: 2, "Which paper should I read first?"),
            chat("old", "Sourdough", days: 200, "I read that the starter should double in about six hours at room temperature."),
        ]
    }
}
#endif
