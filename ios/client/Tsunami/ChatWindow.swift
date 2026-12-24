import Foundation

/// Which of a chat's messages are laid out: the latest ones, and more of the earlier ones as the person scrolls up.
/// Pure Foundation, so that `run.sh unit` tests it.
///
/// The list measures every row it has (a lazy list works with estimates, and with those the end of a chat with tall, growing
/// rows could not be kept in view: the list went blank, or laid itself out without end), so it must not have hundreds.
struct ChatWindow: Equatable {
    /// Messages laid out when a chat opens, and how many more each time the top comes near.
    static let opening = 24, step = 24

    private(set) var chat: String?
    private var first = 0

    /// A chat was opened: its latest messages.
    mutating func open(_ chat: String?, count: Int) {
        self.chat = chat
        first = max(0, count - Self.opening)
    }

    /// The first message laid out. It stays the same as the chat grows, so that nothing goes away above what is read.
    /// `revealed`: a message a search opened the chat at, which has to be there.
    func start(in chat: String?, count: Int, revealed: Int? = nil) -> Int {
        let start = chat == self.chat ? min(first, max(0, count - 1)) : max(0, count - Self.opening)
        return max(0, min(start, revealed.map { $0 - 2 } ?? start))
    }

    /// The top came near: earlier messages too. False when the chat's first message is already there.
    mutating func showEarlier(from start: Int) -> Bool {
        guard start > 0 else { return false }
        first = max(0, start - Self.step)
        return true
    }
}
