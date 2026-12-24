import BackgroundTasks
import UIKit

/// Chat titles made by Apple's on-device model while the phone is charging and idle: a
/// `BGProcessingTask` that needs external power, so iOS picks the moment and may end it.
///
/// - Only chats without a made title (`ChatSession.summarized`), one finished attempt each, ever.
///   A refusal counts as finished and the first words stay; throttling or an unavailable model
///   does not, and the chat waits for the next time.
/// - Each title is saved with its chat as soon as it is made.
/// - It stops at once when the app opens or iOS ends the task, and never loads the chat's model:
///   `ContentView` skips its preload when iOS woke the app in the background (`inBackground`).
@MainActor
enum BackgroundTitles {
    nonisolated static let identifier = (Bundle.main.bundleIdentifier ?? "online.lucasgelfond.ristretto") + ".chat-titles"

    /// iOS started the app without anyone opening it, as it does for a background task.
    static var inBackground: Bool { UIApplication.shared.applicationState == .background }

    private static weak var store: ChatStore?
    private static var holdsModel: () -> Bool = { false }
    private static var running: Task<Void, Never>?
    private static var current: BGProcessingTask?

    /// Call once, while the app starts: iOS wants the handler registered before launch ends.
    static func register(_ store: ChatStore, holdsModel: @escaping () -> Bool) {
        self.store = store
        self.holdsModel = holdsModel
        BGTaskScheduler.shared.register(forTaskWithIdentifier: identifier, using: .main) { task in
            guard let task = task as? BGProcessingTask else { return }
            MainActor.assumeIsolated { begin(task) }
        }
        let center = NotificationCenter.default
        center.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { schedule() }
        }
        for name in [UIApplication.willEnterForegroundNotification, UIApplication.didBecomeActiveNotification] {
            center.addObserver(forName: name, object: nil, queue: .main) { _ in
                MainActor.assumeIsolated { stop("the app opened") }
            }
        }
    }

    /// Ask iOS for a run, some time after the app left the front, if a chat is waiting.
    private static func schedule(after delay: TimeInterval = 15 * 60) {
        guard let store, ChatTitle.mayBeAvailable, !store.chatsAwaitingTitle().isEmpty else { return }
        BGTaskScheduler.shared.getPendingTaskRequests { pending in
            guard !pending.contains(where: { $0.identifier == identifier }) else { return }
            let request = BGProcessingTaskRequest(identifier: identifier)
            request.requiresExternalPower = true
            request.requiresNetworkConnectivity = false
            request.earliestBeginDate = Date(timeIntervalSinceNow: delay)
            do { try BGTaskScheduler.shared.submit(request) } catch {
                fputs("tsunami-swift: title task not scheduled: \(error.localizedDescription)\n", stderr)
            }
        }
    }

    private static func begin(_ task: BGProcessingTask) {
        fputs("tsunami-swift: title task started\n", stderr)
        // Opened meanwhile, or the chat's model is still in memory: not now.
        guard let store, inBackground, !holdsModel() else {
            task.setTaskCompleted(success: false)
            schedule(after: 60 * 60)
            return
        }
        current = task
        task.expirationHandler = {
            Task { @MainActor in stop("iOS ended the task") }
        }
        running = Task {
            let finished = await name(store)
            guard !Task.isCancelled, current === task else { return }
            current = nil
            running = nil
            fputs("tsunami-swift: title task \(finished ? "finished" : "stopped early")\n", stderr)
            task.setTaskCompleted(success: finished)
            if !finished { schedule(after: 6 * 60 * 60) }
        }
    }

    /// Stop now. Whatever was being asked of the model is dropped, and its chat asks again later.
    private static func stop(_ reason: String) {
        running?.cancel()
        running = nil
        guard let task = current else { return }
        current = nil
        fputs("tsunami-swift: title task stopped, \(reason)\n", stderr)
        task.setTaskCompleted(success: false)
        if inBackground { schedule(after: 60 * 60) }
    }

    /// Titles for the chats waiting, one request at a time. False if it had to stop with some
    /// still waiting.
    private static func name(_ store: ChatStore) async -> Bool {
        for id in store.chatsAwaitingTitle() {
            let heat = ProcessInfo.processInfo.thermalState
            guard !Task.isCancelled, heat == .nominal || heat == .fair,
                  let first = store.firstMessage(of: id) else { return false }
            let answer = await ChatTitle.summary(of: first)
            guard !Task.isCancelled else { return false }
            switch answer {
            case .title(let title): store.finishTitle(of: id, with: title)
            case .refused: store.finishTitle(of: id, with: nil)
            case .unavailable: return false
            }
        }
        return true
    }
}

extension ChatStore {
    /// Chats with something to name and no finished attempt, the newest first.
    func chatsAwaitingTitle() -> [String] {
        sessions.filter { $0.summarized != true && firstMessage(of: $0.id) != nil }.map(\.id)
    }

    func firstMessage(of id: String) -> String? {
        sessions.first { $0.id == id }?.messages.first { $0.role == "user" && !$0.content.isEmpty }?.content
    }

    /// The attempt is over: `title`, or none where the model refused (the first words stay).
    func finishTitle(of id: String, with title: String?) {
        guard let index = sessions.firstIndex(where: { $0.id == id }) else { return }
        if let title { sessions[index].title = title }
        sessions[index].summarized = true
        saveToDisk()
    }
}
