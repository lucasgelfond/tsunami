import Foundation

/// Pure policy deciding whether app launch should open a fresh blank chat or stay on the top saved session.
enum LaunchChatPolicy {
    static func shouldStartFresh(sessionsEmpty: Bool, seededForDebug: Bool, hasInterruptedReply: Bool) -> Bool {
        if sessionsEmpty { return true }
        if seededForDebug { return false }
        if hasInterruptedReply { return false }
        return true
    }
}

/// Pure FIFO per-session queue of unsent follow-up prompts waiting for an active turn to finish.
struct MessageQueue<Item: Identifiable> {
    private(set) var bySession: [String: [Item]] = [:]

    func items(in sessionId: String) -> [Item] {
        bySession[sessionId] ?? []
    }

    mutating func enqueue(_ item: Item, in sessionId: String) {
        bySession[sessionId, default: []].append(item)
    }

    mutating func remove(_ id: Item.ID, in sessionId: String) {
        bySession[sessionId]?.removeAll { $0.id == id }
        if bySession[sessionId]?.isEmpty == true { bySession.removeValue(forKey: sessionId) }
    }

    mutating func popFirst(in sessionId: String) -> Item? {
        guard var list = bySession[sessionId], !list.isEmpty else { return nil }
        let next = list.removeFirst()
        if list.isEmpty { bySession.removeValue(forKey: sessionId) } else { bySession[sessionId] = list }
        return next
    }
}
