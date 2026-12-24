import Foundation

/// The reply being written. Every token used to be written into the chat store's list of chats, which
/// redrew the chat, the sidebar's data and everything else that watches the store, for each token. The
/// words now go here, and only the row of this reply watches this object. What the person sees is
/// brought up to date at most 20 times a second; what is written (`latest`) is always up to date, for the
/// disk and for a stop.
@MainActor
final class LiveReply: ObservableObject {
    let sessionId: String
    let id: UUID
    /// What is on the screen.
    @Published private(set) var message: ChatMessage
    /// What has been written so far.
    private(set) var latest: ChatMessage
    private var publishing: Task<Void, Never>?

    /// The longest the screen may lag behind the words.
    static let interval = Duration.milliseconds(50)

    /// Stands in for a reply that is not being written.
    static let idle = LiveReply(sessionId: "", message: ChatMessage(role: "assistant", content: ""))

    init(sessionId: String, message: ChatMessage) {
        self.sessionId = sessionId
        self.id = message.id
        self.message = message
        self.latest = message
    }

    func edit(_ mutate: (inout ChatMessage) -> Void) {
        mutate(&latest)
        guard publishing == nil else { return }
        publishing = Task {
            try? await Task.sleep(for: Self.interval)
            publishing = nil
            message = latest
        }
    }

    /// Everything written is on the screen now.
    func show() {
        publishing?.cancel()
        publishing = nil
        if message != latest { message = latest }
    }
}
