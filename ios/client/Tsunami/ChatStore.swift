import Foundation
import UIKit

struct ChatSummary: Identifiable, Hashable {
    let id: String
    let title: String
    let preview: String
    let updatedAt: Date
    let messageCount: Int
    let modelId: String
    let pinned: Bool
}

struct ToolEvent: Identifiable, Codable, Hashable {
    let id: String
    let name: String
    let arguments: String
    var output: String
    var isRunning: Bool
    /// Waiting for the person's word.
    var isAsking: Bool? = nil
    var refused: Bool? = nil
    /// A page that was saved and run once, unseen (PageCheck): how many errors it raised. Nil where it was not run.
    var pageErrors: Int? = nil

    var use: ToolUse? { ToolUse(name: name, arguments: arguments) }
}

struct ChatMessage: Identifiable, Codable, Hashable {
    let id: UUID
    let role: String // "user" or "assistant"
    var content: String
    var reasoning: String
    var toolEvents: [ToolEvent]
    var ttftMs: Double?
    var tokPerSec: Double?
    var tokenCount: Int
    let createdAt: Date
    var attachments: [Attachment]? = nil
    /// The reply ended before the model had finished it.
    var cutOff: Bool? = nil
    /// The app, or the chat, was left while it was written: it goes on when the person is back,
    /// also after iOS ended the app meanwhile. Not so one that was stopped, or that the app
    /// died under in front.
    var left: Bool? = nil
    /// What the model needs to go on with it, while it is not finished.
    var open: OpenReply? = nil
    /// What a reply did, in the order it happened (`shownSteps`). None in chats from before.
    var steps: [ReplyStep]? = nil

    init(
        id: UUID = UUID(),
        role: String,
        content: String,
        reasoning: String = "",
        toolEvents: [ToolEvent] = [],
        ttftMs: Double? = nil,
        tokPerSec: Double? = nil,
        tokenCount: Int = 0,
        createdAt: Date = Date(),
        attachments: [Attachment]? = nil
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolEvents = toolEvents
        self.ttftMs = ttftMs
        self.tokPerSec = tokPerSec
        self.tokenCount = tokenCount
        self.createdAt = createdAt
        self.attachments = attachments
    }
}

struct ChatSession: Identifiable, Codable, Hashable {
    let id: String
    var title: String
    var updatedAt: Date
    var modelId: String
    var messages: [ChatMessage]
    /// Kept above the recent chats.
    var pinned: Bool? = nil
    /// The title is a summary of the first message, not its first words.
    var summarized: Bool? = nil

    var preview: String {
        for msg in messages.reversed() {
            let trimmed = msg.content.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                return trimmed.count > 72 ? String(trimmed.prefix(72)) + "…" : trimmed
            }
        }
        return ""
    }
}

@MainActor
final class ChatStore: ObservableObject {
    static let systemPrompt = "Be brief."

    /// A message waiting to be sent once the current reply finishes.
    struct QueuedMessage: Identifiable, Equatable {
        let id = UUID()
        let content: String
        let attachments: [Attachment]
    }

    @Published var sessions: [ChatSession] = []
    @Published var activeSessionId: String = "" { didSet { if activeSessionId != oldValue { findLatestFiles() } } }
    /// Queued unsent follow-up messages, per chat session.
    @Published private(set) var queued = MessageQueue<QueuedMessage>()
    var activeQueuedMessages: [QueuedMessage] { queued.items(in: activeSessionId) }
    /// Which call last saved each file of the open chat: the file's name, and the id of its `ToolEvent`.
    @Published private(set) var latestFiles: [String: String] = [:]
    @Published var isStreaming: Bool = false
    @Published var errorBanner: String? = nil { didSet { if errorBanner == nil { failedIn = nil } } }
    /// The reply being written: its words are here, not in `sessions`, until it ends.
    @Published private(set) var live: LiveReply?
    /// A tool's question waits for the person's word (its card is at the end of the chat).
    @Published private(set) var questionOpen = false
    /// A reply that waits for its model to be loaded again before it goes on: the person is told, or nothing
    /// would move for as long as a load takes.
    @Published private(set) var goingOnAfterLoad: UUID?
    /// The chat whose last message got no whole reply: the banner offers to try again.
    @Published private(set) var failedIn: String?

    private var streamTask: Task<Void, Never>?
    /// Counts the replies asked for, so that a reply's task that ends late knows it is no longer the latest.
    private var runs = 0
    private let file: ChatFile
    /// The chats on disk were read, or there are none yet. Otherwise what is here is not all of them.
    private var read = true
    /// Where it is kept that the uncensored Qwen's chats went to the original.
    private var movedKey = "tsunami_chats_moved_to_original_qwen"
    /// Which model is in memory for the open chat.
    let models = ChatModels()

    init() {
        var docs = DemoMode.directory ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        #if DEBUG
        // Simulator: TSUNAMI_CHATS_FOLDER=<path> keeps the chats, and that they moved, apart from the app's own.
        if let folder = ProcessInfo.processInfo.environment["TSUNAMI_CHATS_FOLDER"] {
            docs = URL(fileURLWithPath: folder)
            movedKey += "_" + docs.lastPathComponent
        }
        #endif
        let fileURL = docs.appendingPathComponent("tsunami_chats.json")
        file = ChatFile(fileURL)
        #if DEBUG
        // Simulator: TSUNAMI_FRESH_CHATS=1 starts with no chats on disk (the next launch keeps what this one saves).
        if ProcessInfo.processInfo.environment["TSUNAMI_FRESH_CHATS"] == "1" {
            try? FileManager.default.removeItem(at: fileURL)
            UserDefaults.standard.removeObject(forKey: movedKey)
        }
        #endif
        loadFromDisk()
        #if DEBUG
        if let seeded = DebugScreen.chats() { sessions = seeded; seededForDebug = true }
        #endif
        moveQwenChatsOnce()
        let hasInterrupted = sessions.first?.messages.last?.left == true
        if LaunchChatPolicy.shouldStartFresh(
            sessionsEmpty: sessions.isEmpty,
            seededForDebug: seededForDebug,
            hasInterruptedReply: hasInterrupted
        ) {
            startNewChat(modelId: sessions.first?.modelId ?? ModelCatalog.variants.first?.id ?? "")
        } else {
            activeSessionId = sessions[0].id
        }
        // From the start, not from the first chat opened: a model picked before that can fail too.
        models.willUnload = { [weak self] in self?.priming?.cancel(); self?.primed = nil }
        models.problem = { [weak self] in self?.errorBanner = $0 }
        // Last: the new chat begun above clears what was said before it.
        if !read { errorBanner = "Your earlier chats couldn’t be opened. They are kept on this iPhone." }
    }

    var activeSession: ChatSession? {
        sessions.first(where: { $0.id == activeSessionId })
    }

    var activeMessages: [ChatMessage] {
        activeSession?.messages ?? []
    }

    var summaries: [ChatSummary] {
        sessions
            .filter { !$0.messages.isEmpty }
            .sorted { $0.updatedAt > $1.updatedAt }
            .map {
                ChatSummary(
                    id: $0.id,
                    title: $0.title,
                    preview: $0.preview,
                    updatedAt: $0.updatedAt,
                    messageCount: $0.messages.count,
                    modelId: $0.modelId,
                    pinned: $0.pinned ?? false
                )
            }
    }

    func startNewChat(modelId: String) {
        leaveReply()
        errorBanner = nil
        // Reuse existing empty draft session if one already exists
        if let empty = sessions.first(where: { $0.messages.isEmpty }) {
            activeSessionId = empty.id
            return
        }
        let session = ChatSession(
            id: "chat_\(Int(Date().timeIntervalSince1970))_\(UUID().uuidString.prefix(6))",
            title: "New Chat",
            updatedAt: Date(),
            modelId: modelId,
            messages: []
        )
        sessions.insert(session, at: 0)
        activeSessionId = session.id
        saveToDisk()
    }

    func togglePin(id: String) {
        guard let index = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[index].pinned = !(sessions[index].pinned ?? false)
        saveToDisk()
    }

    /// Ask Apple's on-device model, once, for a title that sums up the chat's first message:
    /// two seconds after a reply has ended, and beside nothing, since it shares the memory
    /// and the GPU with the chat's model. Until then its first words are its title.
    private func name(_ id: String, engine: EngineController) async {
        guard Self.summarizesTitles, sessions.first(where: { $0.id == id })?.summarized != true else { return }
        try? await Task.sleep(for: .seconds(2))
        let heat = ProcessInfo.processInfo.thermalState
        guard !Task.isCancelled, !isStreaming, engine.state == "ready", !engine.isWarmingPrefix, heat == .nominal || heat == .fair,
              let first = sessions.first(where: { $0.id == id })?.messages.first(where: { $0.role == "user" })?.content, !first.isEmpty else { return }
        let began = Date()
        let answer = await ChatTitle.summary(of: first)
        let took = String(format: "%.1f s", Date().timeIntervalSince(began))
        guard !Task.isCancelled, let index = sessions.firstIndex(where: { $0.id == id }) else {
            fputs("tsunami-swift: title request cancelled after \(took)\n", stderr)
            return
        }
        switch answer {
        case .title(let title):
            sessions[index].title = title
            sessions[index].summarized = true
        case .refused: sessions[index].summarized = true // Its first words stay.
        case .unavailable: break
        }
        fputs("tsunami-swift: title request took \(took): \({ if case .title = answer { "titled" } else if case .refused = answer { "refused" } else { "unavailable" } }())\n", stderr)
        saveToDisk()
    }
    private var naming: Task<Void, Never>?
    /// Off: a chat keeps its first words as its title.
    private static let summarizesTitles = false

    /// The first words of `message`, cut between words.
    private static func title(from message: String) -> String {
        let line = message.split(whereSeparator: \.isNewline).first.map(String.init) ?? message
        guard line.count > 44 else { return line }
        let start = line.prefix(44)
        return (start.lastIndex(of: " ").map { start[..<$0] } ?? start).trimmingCharacters(in: .punctuationCharacters.union(.whitespaces)) + "…"
    }

    /// Only to measure what it costs beside a load: ask for titles now, keeping none.
    func nameChatsNow() {
        let first = sessions.compactMap { $0.messages.first { $0.role == "user" }?.content }.filter { !$0.isEmpty }
        Task {
            for message in first.prefix(6) {
                let began = Date()
                let answer = await ChatTitle.summary(of: message)
                fputs(String(format: "tsunami-swift: title model answered in %.1f s: %@\n", Date().timeIntervalSince(began), String(describing: answer).prefix(60).description), stderr)
            }
        }
    }

    /// The message a search result opened its chat at; the chat stays there until something
    /// is sent or another chat is opened.
    @Published private(set) var revealed: UUID?

    func selectChat(id: String, at message: UUID? = nil) {
        guard sessions.contains(where: { $0.id == id }) else { return }
        let leaving = activeSessionId
        revealed = message
        leaveReply()
        errorBanner = nil
        activeSessionId = id
        if leaving != id, sessions.contains(where: { $0.id == leaving && !$0.messages.isEmpty }) {
            Task { _ = await Self.askToSaveState(chat: leaving) }
        }
    }

    func deleteChat(id: String, fallbackModelId: String) {
        if isStreaming, answering?.session == id { stopGeneration() }
        sessions.removeAll { $0.id == id }
        if activeSessionId == id {
            if let first = sessions.first {
                activeSessionId = first.id
            } else {
                startNewChat(modelId: fallbackModelId)
            }
        }
        saveToDisk()
        Task { _ = await Self.askToDeleteState(chat: id) }
    }

    /// The model a chat uses: fixed by its first message. Nil where the catalog no longer knows it.
    static func variant(_ id: String) -> ModelVariant? { ModelCatalog.variants.first { $0.id == id } }

    /// The open chat has messages, so its model is fixed.
    var activeChatIsFixed: Bool { activeSession.map { !$0.messages.isEmpty } ?? false }

    /// The model of the open chat: its own once it has messages, before that the one in the engine.
    func activeModel(engine: EngineController) -> ModelVariant? {
        if let session = activeSession, !session.messages.isEmpty { return Self.variant(session.modelId) }
        return engine.chatModel
    }

    /// The chat that is open changed (sidebar, search, new session, delete): its model is
    /// loaded for it if another one is in memory, after it has stayed open a moment.
    func chatOpened(engine: EngineController) {
        prime(engine: engine)
        goOnWhenSettled(engine: engine)
        guard let session = activeSession, !session.messages.isEmpty else { return models.noPreference() }
        guard let variant = Self.variant(session.modelId), ModelCatalog.isDownloaded(variant) else { return models.noPreference() }
        models.want(variant, engine: engine)
    }

    /// A chat is on screen with its model on the phone and nothing in memory: the model is loaded now, so that the first
    /// message finds it ready (or on its way: a message waits for that load and never starts another). Never while a page
    /// holds the memory, never away from the front, never over a model in memory or a switch under way, never where the
    /// last launch decided against loading, and never again after a load that failed.
    func loadForOpenChat(engine: EngineController) {
        guard engine.serverStarted, engine.inFront, UIApplication.shared.applicationState == .active,
              UserDefaults.standard.bool(forKey: "tsunami_measured"), ModelDeaths.allowed,
              engine.state == "idle", engine.loadedVariant == nil, engine.switchingTo == nil, !engine.isBusy,
              !isStreaming, !models.isSettling, let variant = activeModel(engine: engine),
              ModelCatalog.isDownloaded(variant) else { return }
        guard !ArtifactSession.shared.holding() else { return }
        ChatModels.log("chat open with \(variant.id), nothing in memory: loading it")
        models.chosen(variant, engine: engine)
        engine.loadForChat(variant)
        engine.switchingTo = nil
    }

    /// A chat was opened whose reply was left: it goes on, once the chat has stayed open a moment.
    private func goOnWhenSettled(engine: EngineController) {
        opened?.cancel()
        guard openReplyLeft != nil else { return }
        opened = Task {
            try? await Task.sleep(for: ChatModels.settleDelay)
            guard !Task.isCancelled, engine.inFront else { return }
            goOn(engine: engine)
        }
    }
    private var opened: Task<Void, Never>?

    /// The open chat's last message, where it is a reply that leaving cut short.
    private var openReplyLeft: (session: String, message: UUID)? {
        guard let session = activeSession, let last = session.messages.last, last.role == "assistant",
              current(session.id, last.id)?.left == true else { return nil }
        return (session.id, last.id)
    }

    /// Goes on with the open chat's reply where leaving cut it short. The one way back to it:
    /// from the background, from another chat, and at a launch.
    private func goOn(engine: EngineController) {
        guard !isStreaming, let (session, message) = openReplyLeft else { return }
        // A page that is open has the memory: the reply goes on when it is closed.
        guard !ArtifactSession.shared.holding() else { return }
        guard let variant = activeSession.flatMap({ Self.variant($0.modelId) }), ModelCatalog.isDownloaded(variant) else {
            // Its model is not on the phone: nothing will go on with it. It stands as stopped, not as writing for good.
            if let s = sessions.firstIndex(where: { $0.id == session }), let m = sessions[s].messages.firstIndex(where: { $0.id == message }) {
                end(left: m, in: s)
                saveToDisk()
            }
            return
        }
        fputs("tsunami-swift: a reply that was left goes on\n", stderr)
        answer(in: session, message: message, engine: engine)
    }

    /// The model the app opens with: the open chat's, else the last one used.
    func launchModel(engine: EngineController) -> ModelVariant? {
        if let session = activeSession, !session.messages.isEmpty, let variant = Self.variant(session.modelId), ModelCatalog.isDownloaded(variant) {
            return variant
        }
        return engine.chatModel
    }

    /// A download ended: the open chat that was waiting for that model gets it at once.
    func downloaded(_ variant: ModelVariant, engine: EngineController) {
        guard let session = activeSession, !session.messages.isEmpty, session.modelId == variant.id else { return }
        models.want(variant, engine: engine, after: .zero)
    }

    /// Back in front. The one place that acts on it, and in this order: the engine can be
    /// reached, it says what became of its model, the chat's model or the one picked is loaded
    /// where it is not there, and a reply that leaving cut short goes on.
    func returnedToFront(engine: EngineController) {
        // A page that is open has the memory: the model comes back when it is closed.
        guard !ArtifactSession.shared.holding() else { return }
        returning?.cancel()
        returning = Task {
            if await engine.reach() {
                await engine.pollStatus()
                if !reconciledStates {
                    reconciledStates = true
                    let ids = sessions.map(\.id)
                    Task { _ = await Self.askToKeepStates(chats: ids) }
                }
            }
            guard !Task.isCancelled, engine.inFront else { return }
            var variant: ModelVariant?
            if let session = activeSession, !session.messages.isEmpty { variant = Self.variant(session.modelId) }
            if engine.state != "unreachable" { await models.returned(to: variant, engine: engine) }
            guard !Task.isCancelled, engine.inFront else { return }
            goOn(engine: engine)
        }
    }
    private var returning: Task<Void, Never>?

    /// Choose the model of a new session (the pill): the old one is unloaded first.
    func choose(_ variant: ModelVariant, engine: EngineController) {
        leaveReply()
        errorBanner = nil
        models.chosen(variant, engine: engine)
        Task { await models.bring(variant, engine: engine) }
    }

    /// Ends the reply being written, keeping every word of it. Where the model is writing, it is
    /// asked to end in order: the last tokens still come, and the state it reached is kept,
    /// so that going on computes next to nothing.
    func stopGeneration() {
        guard let task = streamTask else { return }
        streamTask = nil
        isStreaming = false
        if modelWrites {
            endingInOrder = true
            let background = UIApplication.shared.beginBackgroundTask()
            cutting = Task {
                let limit = Task {
                    try? await Task.sleep(for: .seconds(2))
                    task.cancel()
                }
                if await !Self.askToStop() { task.cancel() }
                await task.value
                limit.cancel()
                UIApplication.shared.endBackgroundTask(background)
            }
        } else {
            task.cancel()
        }
        // What was written is on disk now, not when the reply's task gets to it: the app may be closed at once.
        saveToDisk()
    }
    /// The model is at work on a reply: its stream is open, or about to be.
    private var modelWrites = false
    /// The end of the stream will be no end of the reply.
    private var endingInOrder = false
    /// A reply's orderly end, which the next request waits for.
    private var cutting: Task<Void, Never>?

    private static func askToStop() async -> Bool {
        var request = URLRequest(url: EngineController.baseURL.appendingPathComponent("api/chat/stop"))
        request.httpMethod = "POST"
        request.timeoutInterval = 4
        return ((try? await URLSession.engine.data(for: request))?.1 as? HTTPURLResponse)?.statusCode == 200
    }

    private static func postChatJSON(_ path: String, body: [String: Any], timeout: TimeInterval = 10) async -> Bool {
        var request = URLRequest(url: EngineController.baseURL.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        return ((try? await URLSession.engine.data(for: request))?.1 as? HTTPURLResponse)?.statusCode == 200
    }

    private static func askToSaveState(chat: String) async -> Bool {
        await postChatJSON("api/chat/save", body: ["chat": chat], timeout: 15)
    }

    private static func askToDeleteState(chat: String?) async -> Bool {
        var body: [String: Any] = [:]
        if let chat { body["chat"] = chat }
        return await postChatJSON("api/chat/delete", body: body)
    }

    private static func askToKeepStates(chats: [String]) async -> Bool {
        await postChatJSON("api/chat/keep", body: ["chats": chats])
    }

    private var stateSaveTask: Task<Void, Never>?
    private var reconciledStates = false

    func scheduleStateSave(for chatId: String) {
        stateSaveTask?.cancel()
        stateSaveTask = Task {
            try? await Task.sleep(for: .seconds(30))
            guard !Task.isCancelled, !isStreaming else { return }
            _ = await Self.askToSaveState(chat: chatId)
        }
    }

    /// The person pressed Stop: what was written stays, and the history, partial reply included, is made ready.
    func stop(engine: EngineController) {
        stoppedByPerson = true
        stopGeneration()
    }
    private var stoppedByPerson = false

    /// The reply being written is left behind, for another chat or app: it goes on when the
    /// person is back with it.
    private func leaveReply() {
        opened?.cancel()
        guard isStreaming, let (session, message) = answering else { return }
        updateMessage(sessionId: session, messageId: message) { $0.left = true }
        stopGeneration()
    }

    /// The app is leaving the front, where iOS refuses it the GPU: end what is running. A
    /// reply under way is taken up again on return.
    func suspend() {
        models.suspend()
        naming?.cancel()
        priming?.cancel()
        stateSaveTask?.cancel()
        let active = activeSessionId
        let hasMessages = activeSession.map { !$0.messages.isEmpty } ?? false
        leaveReply()
        if hasMessages {
            let cut = cutting
            let bg = UIApplication.shared.beginBackgroundTask()
            Task {
                await cut?.value
                _ = await Self.askToSaveState(chat: active)
                UIApplication.shared.endBackgroundTask(bg)
            }
        }
    }

    /// A page is about to run full screen and needs the memory: the reply being written ends in order and is marked to go
    /// on, as when the app is left. True where there was one. Ends when its last tokens are in.
    func pauseForPage() async -> Bool {
        naming?.cancel()
        priming?.cancel()
        let writing = isStreaming
        leaveReply()
        await cutting?.value
        return writing
    }

    /// The app is about to leave the front (the app switcher, a pulled-down screen): iOS may take the GPU at any
    /// moment now, and a model whose work it refuses is lost. A reply the model is writing ends in order already
    /// here, and goes on at the return; a question that stands, or a load, are left as they are.
    func mayLeave() {
        guard modelWrites else { return }
        fputs("tsunami-swift: leaving the front: the reply ends in order\n", stderr)
        leaveReply()
    }

    /// The reply being written.
    private var answering: (session: String, message: UUID)?

    /// The app was started anew: iOS ended it while the open chat's reply waited for the return.
    func goOnAfterLaunch(engine: EngineController) { goOn(engine: engine) }

    /// Process the open chat's history before anything is typed, so the next message pays
    /// only for its own words. The model's state can be taken up only where the engine kept
    /// one: at the start of a request's last message, which here stands where the next will.
    /// Earlier replies go without their thinking, as they will then.
    func prime(engine: EngineController) {
        guard !isStreaming, engine.state == "ready", engine.inFront, let model = engine.loadedVariant else { return }
        let session = activeSessionId
        // Only for the model the chat uses: its history is not meant for another.
        if let owner = activeSession, !owner.messages.isEmpty, owner.modelId != model.id { return }
        // Nor while a reply waits to go on: the engine keeps few states, and that one's must stay.
        if openReplyLeft != nil { return }
        let history = history(of: session, upTo: nil, engine: engine)
        // Under 64 tokens the engine keeps no state: a new chat has nothing to prepare.
        let key = "\(model.id)|\(session)|\(history.count)|\(engine.loadStarted?.timeIntervalSince1970 ?? 0)"
        guard history.count > 1, primed != key else { return }
        primed = key
        priming?.cancel()
        let tools = Self.definitions(of: LocalTool.wanted(for: "", used: usedTools(in: session)))
        priming = Task {
            engine.isWarmingPrefix = true
            defer { engine.isWarmingPrefix = false }
            var body: [String: Any] = [
                "model": model.id, "messages": history + [["role": "user", "content": "Hi"]], "max_tokens": 1, "stream": false,
            ]
            if !tools.isEmpty { body["tools"] = tools }
            if let kwargs = Self.templateSettings(for: history) { body["chat_template_kwargs"] = kwargs }
            let began = Date()
            let usage = try? await Self.complete(body)
            if Task.isCancelled || usage == nil { primed = nil }
            fputs(String(format: "tsunami-swift: history ready in %.1f s, %@\n", Date().timeIntervalSince(began), usage?.description ?? "not finished"), stderr)
        }
    }
    private var priming: Task<Void, Never>?
    /// The history last processed ahead: model, load, chat and length.
    private var primed: String?

    /// What a request's prompt cost.
    private struct Usage: CustomStringConvertible {
        let prompt: Int, cached: Int, output: Int
        init?(_ usage: Any?) {
            guard let usage = usage as? [String: Any], let prompt = usage["prompt_tokens"] as? Int else { return nil }
            self.prompt = prompt
            cached = (usage["prompt_tokens_details"] as? [String: Any])?["cached_tokens"] as? Int ?? 0
            output = usage["completion_tokens"] as? Int ?? 0
        }
        var description: String { "prompt \(prompt): \(cached) cached, \(prompt - cached) new" }
    }

    private static func request(_ body: [String: Any]) throws -> URLRequest {
        var req = URLRequest(url: EngineController.baseURL.appendingPathComponent("v1/chat/completions"))
        req.httpMethod = "POST"
        req.timeoutInterval = 600
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        // In one order: a Swift dictionary has another at every start of the app. The model would
        // be shown its tools differently, and what the engine kept of the chat would not fit.
        req.httpBody = try JSONSerialization.data(withJSONObject: body, options: .sortedKeys)
        return req
    }

    private static func complete(_ body: [String: Any]) async throws -> Usage? {
        let (data, response) = try await URLSession.engine.data(for: request(body))
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return Usage((try JSONSerialization.jsonObject(with: data) as? [String: Any])?["usage"])
    }

    /// The system prompt and the chat's messages as the model is given them, before message
    /// `end` (none: all of them).
    /// `files` and `thoughts` false leave out what was attached and the thoughts that are sent again: only for the context
    /// sheet, which counts what each of them costs.
    private func history(of session: String, upTo end: UUID?, engine: EngineController, files: Bool = true, thoughts: Bool = true) -> [[String: Any]] {
        let messages = sessions.first { $0.id == session }?.messages ?? []
        return [["role": "system", "content": Self.systemPrompt]] + messages.prefix { $0.id != end }
            .map { message -> ChatMessage in
                var shown = message
                if !files { shown.attachments = nil }
                return shown
            }
            .filter { !$0.content.isEmpty || $0.attachments?.isEmpty == false || (thoughts && Self.keepsThoughts($0)) }
            .map { message in
                var entry: [String: Any] = ["role": message.role, "content": Self.content(of: message, seesPictures: engine.holdsProjector)]
                // A reply that was stopped, or lost, goes on as it stands, with what it had thought: the
                // model goes on from there instead of seeing two questions in a row.
                if thoughts, Self.keepsThoughts(message) { entry["reasoning_content"] = message.reasoning }
                return entry
            }
    }

    /// A reply cut short that has thoughts. The finished replies' thoughts are not sent again.
    private static func keepsThoughts(_ message: ChatMessage) -> Bool {
        message.role == "assistant" && message.cutOff == true && !message.reasoning.isEmpty
    }

    /// What the templates need to render those thoughts. Qwen 4 renders every turn's reasoning (preserve_thinking
    /// is on unless said otherwise) and Inkling 2 renders reasoning_content always; LFM 3 drops the reasoning of
    /// every turn before the last question unless told to keep it.
    private static func templateSettings(for messages: [[String: Any]]) -> [String: Any]? {
        messages.contains { $0["reasoning_content"] != nil } ? ["preserve_thinking": true] : nil
    }

    /// The file the open chat wrote or edited last. Files live on in the app's files, so a new chat can use it.
    var latestWrittenFile: String? {
        activeSession?.messages.reversed().lazy.flatMap { $0.toolEvents.reversed() }
            .compactMap { event -> String? in
                guard !event.isRunning, event.refused != true, let use = event.use, use.isFileChange, !use.fileName.isEmpty else { return nil }
                return use.fileName
            }.first
    }

    private func usedTools(in session: String) -> Set<LocalTool> {
        Set(sessions.first { $0.id == session }?.messages.flatMap(\.toolEvents).compactMap { LocalTool(rawValue: $0.name) } ?? [])
    }
    /// In one order, so that the same tools always make the same prompt.
    private static func definitions(of tools: Set<LocalTool>) -> [[String: Any]] {
        LocalTool.allCases.filter(tools.contains).map(\.definition)
    }

    /// Queue a message to send automatically as soon as the active reply in this chat finishes.
    func enqueue(prompt: String, attachments: [Attachment] = []) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !attachments.isEmpty else { return }
        queued.enqueue(QueuedMessage(content: trimmed, attachments: attachments), in: activeSessionId)
    }

    /// Remove a queued message before it is sent.
    func removeQueued(_ id: UUID, in sessionId: String? = nil) {
        queued.remove(id, in: sessionId ?? activeSessionId)
    }

    /// Pop and send the next queued message for `sessionId`, if any.
    private func flushNextQueued(in sessionId: String, engine: EngineController) {
        guard !isStreaming, let next = queued.popFirst(in: sessionId) else { return }
        let previousActive = activeSessionId
        activeSessionId = sessionId
        send(prompt: next.content, attachments: next.attachments, engine: engine)
        if previousActive != sessionId { activeSessionId = previousActive }
    }

    func send(prompt: String, attachments: [Attachment] = [], engine: EngineController) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !attachments.isEmpty else { return }
        errorBanner = nil
        revealed = nil
        // The first message fixes the chat's model; after that it is the chat's own, whatever
        // the engine holds just now.
        let variant: ModelVariant
        if let open = activeSession, !open.messages.isEmpty {
            guard let own = Self.variant(open.modelId), ModelCatalog.isDownloaded(own) else {
                errorBanner = "This chat's model is no longer on the phone."
                return
            }
            variant = own
        } else {
            guard let chosen = engine.chatModel else { return }
            variant = chosen
        }

        if !sessions.contains(where: { $0.id == activeSessionId }) {
            startNewChat(modelId: variant.id)
        }
        guard let sIdx = sessions.firstIndex(where: { $0.id == activeSessionId }) else { return }
        opened?.cancel()
        // A reply that waited to go on does so no longer: it stays as it stands.
        for i in sessions[sIdx].messages.indices where sessions[sIdx].messages[i].open != nil {
            fputs("tsunami-swift: a new message: the reply that waited to go on stays as written\n", stderr)
            sessions[sIdx].messages[i].open = nil
            sessions[sIdx].messages[i].left = nil
            Self.endTools(in: &sessions[sIdx].messages[i])
        }

        let userMsg = ChatMessage(role: "user", content: trimmed, attachments: attachments.isEmpty ? nil : attachments)
        let first = sessions[sIdx].messages.isEmpty
        sessions[sIdx].messages.append(userMsg)
        if sessions[sIdx].title == "New Chat" {
            let first = trimmed.isEmpty ? attachments[0].name : trimmed
            sessions[sIdx].title = Self.title(from: first)
        }
        sessions[sIdx].updatedAt = Date()
        if first { sessions[sIdx].modelId = variant.id }
        ChatModels.log("\(first ? "first message" : "message") for \(variant.id), in memory: \(engine.loadedVariant?.id ?? "none")")
        let assistantId = UUID()
        sessions[sIdx].messages.append(ChatMessage(id: assistantId, role: "assistant", content: ""))
        saveToDisk()

        answer(in: activeSessionId, message: assistantId, engine: engine)
    }

    /// Write the reply `assistantId`, to the messages before it.
    private func answer(in sessionId: String, message assistantId: UUID, engine: EngineController) {
        naming?.cancel()
        // An earlier reply whose task has not finished yet (it can wait for a load or an unload) hands what
        // it wrote over now, and has no say in what follows.
        if let earlier = live { finishLive(earlier.id) }
        runs += 1
        let run = runs
        stoppedByPerson = false
        isStreaming = true
        engine.isStreaming = true
        answering = (sessionId, assistantId)
        UIApplication.shared.isIdleTimerDisabled = true
        if let reply = sessions.first(where: { $0.id == sessionId })?.messages.first(where: { $0.id == assistantId }) {
            live = LiveReply(sessionId: sessionId, message: reply)
        }
        updateMessage(sessionId: sessionId, messageId: assistantId) { $0.cutOff = true; $0.left = nil }

        streamTask = Task {
            // What is written so far outlives the app, should it end in the middle of a reply.
            let saving = Task {
                while !Task.isCancelled {
                    self.saveToDisk()
                    try? await Task.sleep(for: .seconds(5))
                }
            }
            defer {
                saving.cancel()
                // Only the latest reply's task says that nothing is being written any more.
                let latest = run == self.runs
                if latest {
                    self.isStreaming = false
                    engine.isStreaming = false
                    self.answering = nil
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.scheduleStateSave(for: sessionId)
                }
                // A tool the reply ended under did not run.
                // One in a reply that goes on later stays as it is: half written, or waiting to run.
                self.updateMessage(sessionId: sessionId, messageId: assistantId) { message in
                    if message.left != true { Self.endTools(in: &message) } else {
                        for i in message.toolEvents.indices { message.toolEvents[i].isAsking = nil }
                    }
                }
                if latest { self.finishLive(assistantId) }
                if let open = self.current(sessionId, assistantId)?.open {
                    let left = self.current(sessionId, assistantId)?.left == true
                    fputs("tsunami-swift: the reply stops with \(open.tokens.count) tokens and \(open.rounds.count) rounds kept\(left ? ", to go on" : "")\n", stderr)
                }
                self.saveToDisk()
            }
            do {
                try await self.write(in: sessionId, message: assistantId, engine: engine)
                self.updateMessage(sessionId: sessionId, messageId: assistantId) { $0.cutOff = nil; $0.open = nil; $0.left = nil }
                // If the person queued follow-up messages while this turn streamed, send the next one
                // immediately once this turn finishes cleanly.
                if !self.queued.items(in: sessionId).isEmpty {
                    let nextSession = sessionId
                    Task { @MainActor in
                        try? await Task.sleep(for: .milliseconds(120))
                        self.flushNextQueued(in: nextSession, engine: engine)
                    }
                } else {
                    // Only now, with the model at rest: the chat gets its name, and this turn joins
                    // the history that is ready for the next one.
                    self.naming = Task {
                        await self.name(sessionId, engine: engine)
                        if !Task.isCancelled { self.prime(engine: engine) }
                    }
                }
            } catch is CancellationError {
                // Stopped, or the app left the front.
                self.readyAfterStop(sessionId, assistantId, engine: engine)
            } catch let error as URLError where error.code == .cancelled {
                // The same, while the first word was awaited.
                self.readyAfterStop(sessionId, assistantId, engine: engine)
            } catch {
                if let error = error as? EngineController.ChatModelError {
                    self.errorBanner = error.localizedDescription
                } else if error is URLError {
                    self.errorBanner = EngineController.unreachableMessage
                } else {
                    self.errorBanner = "The model stopped before it finished."
                }
                fputs("tsunami-swift: reply failed: \((error as? ModelLost)?.reason ?? error.localizedDescription)\n", stderr)
                self.dropIfEmpty(sessionId, assistantId)
                self.failedIn = sessionId
            }
        }
    }

    /// After a stop (not after leaving the app) the next message should not read the partial reply again.
    private func readyAfterStop(_ session: String, _ message: UUID, engine: EngineController) {
        guard stoppedByPerson else { return }
        stoppedByPerson = false
        fputs("tsunami-swift: stopped: the reply stays as written and does not go on\n", stderr)
        // Nothing goes on with it any more.
        updateMessage(sessionId: session, messageId: message) { $0.open = nil; $0.left = nil; Self.endTools(in: &$0) }
        naming = Task {
            try? await Task.sleep(for: .milliseconds(200)) // the reply's task is over by then
            if !Task.isCancelled { self.prime(engine: engine) }
        }
    }

    /// Calls that were being written, asked about or run when the reply ended: they did not run.
    private static func endTools(in message: inout ChatMessage) {
        for i in message.toolEvents.indices where message.toolEvents[i].isRunning {
            message.toolEvents[i].isRunning = false
            message.toolEvents[i].isAsking = nil
            message.toolEvents[i].refused = true
        }
    }

    /// Ask for the reply that failed once more. The message is the one already there.
    func tryAgain(engine: EngineController) {
        guard !isStreaming, let session = failedIn, let index = sessions.firstIndex(where: { $0.id == session }),
              let last = sessions[index].messages.last else { return }
        errorBanner = nil
        var reply = last.id
        if last.role == "user" {
            reply = UUID()
            sessions[index].messages.append(ChatMessage(id: reply, role: "assistant", content: ""))
        }
        answer(in: session, message: reply, engine: engine)
    }

    private func dropIfEmpty(_ session: String, _ message: UUID) {
        // Whatever was written stays: only a reply with nothing at all in it goes.
        guard let reply = current(session, message) else { return }
        if reply.content.isEmpty, reply.reasoning.isEmpty, reply.toolEvents.isEmpty {
            if live?.id == message { live = nil }
            removeMessage(sessionId: session, messageId: message)
        }
    }

    /// The model was lost under a reply.
    private struct ModelLost: Error { let reason: String }

    private func write(in sessionId: String, message assistantId: UUID, engine: EngineController) async throws {
        // Where it stands: at the beginning, or where it was cut off. Everything below goes on
        // from there, also after a lost model or connection.
        func open() -> OpenReply { current(sessionId, assistantId)?.open ?? OpenReply() }
        func change(_ mutate: (inout OpenReply) -> Void) {
            updateMessage(sessionId: sessionId, messageId: assistantId) { message in
                var open = message.open ?? OpenReply()
                mutate(&open)
                message.open = open
            }
        }
        // The end of a reply that was left gives its last words first.
        await cutting?.value
        // What was asked when it was left is asked at once, not when the model has loaded; and tools
        // that were called before the cut run now.
        if let index = waiting(open().calls) {
            try await ask(about: index, in: sessionId, message: assistantId, open: open, change: change)
        }
        try await runTools(in: sessionId, message: assistantId, open: open, change: change)

        // A model still loading answers as soon as it can.
        var modelId = try await readyToGoOn(sessionId, assistantId, engine: engine)
        // The wait for a first token counts from here: the model is ready.
        var askedAt = CFAbsoluteTimeGetCurrent()
        await priming?.value
        try Task.checkCancellation()
        let asked = sessions.first { $0.id == sessionId }?.messages.last { $0.role == "user" }?.content ?? ""
        let tools = Self.definitions(of: LocalTool.wanted(for: asked, used: usedTools(in: sessionId)))
        let history = history(of: sessionId, upTo: assistantId, engine: engine)

        while open().rounds.count < 6 {
            // A file it has begun to write, or had when it was left, and that no one was asked about yet.
            if let index = waiting(open().calls) {
                try await ask(about: index, in: sessionId, message: assistantId, open: open, change: change)
                askedAt = CFAbsoluteTimeGetCurrent()
                continue
            }
            var turn: RoundResult?
            var tokensBefore = 0
            // iOS ends GPU work that runs long, and takes the GPU from an app that leaves the
            // front; the engine loses its model with it. It is loaded again and goes on from
            // the last token.
            // A request that can't reach the engine says nothing of the model: the engine is
            // made to listen again, and it goes on the same way.
            for attempt in 1...4 where turn == nil {
                do {
                    let open = open()
                    tokensBefore = open.tokens.count
                    turn = try await runOneCompletionRound(
                        modelId: modelId, apiMessages: history + open.messages, tools: open.rounds.count < 5 ? tools : [],
                        askedAt: askedAt, window: engine.loadedContext ?? engine.contextTokens, sessionId: sessionId, assistantId: assistantId)
                } catch let lost as ModelLost {
                    fputs("tsunami-swift: reply lost (try \(attempt)): \(lost.reason)\n", stderr)
                    guard attempt < 4 else { throw lost }
                    try await Task.sleep(for: .milliseconds(400 * attempt))
                    await engine.pollStatus()
                    if attempt > 1, engine.state == "ready" {
                        // It says it is well and has failed twice: not believed again.
                        fputs("tsunami-swift: the model fails though it is ready; loading it again\n", stderr)
                        _ = await engine.unload().value
                    }
                    modelId = try await readyToGoOn(sessionId, assistantId, engine: engine)
                    askedAt = CFAbsoluteTimeGetCurrent()
                } catch let gone as URLError where gone.code != .cancelled {
                    fputs("tsunami-swift: the engine was out of reach (try \(attempt)): \(gone.localizedDescription)\n", stderr)
                    try Task.checkCancellation()
                    guard attempt < 4, await engine.reach() else { throw gone }
                    if attempt > 1 { try await Task.sleep(for: .milliseconds(400 * attempt)) }
                    await engine.pollStatus()
                    modelId = try await readyToGoOn(sessionId, assistantId, engine: engine)
                    askedAt = CFAbsoluteTimeGetCurrent()
                }
            }
            guard let turn else { return }
            if let reply = current(sessionId, assistantId),
               let speed = reply.tokPerSec, reply.tokenCount >= 24 {
                engine.recordChatSpeed(modelId, tokensPerSecond: speed)
            }
            // It paused so that the person can be asked.
            if turn.paused { continue }
            if turn.full {
                // The context is really full: the reply stays as written, a call in it is not saved, and the person is told.
                errorBanner = Self.fullMessage
                return
            }
            if turn.cutByLength {
                // The engine's limit, not the context's: it goes on from its last token, as after any cut.
                if open().tokens.count > tokensBefore { continue }
                errorBanner = Self.fullMessage
                return
            }
            if turn.calls.isEmpty { return }

            change { open in
                open.rounds.append(.init(content: turn.content, reasoning: turn.reasoning, calls: turn.calls))
                (open.tokens, open.content, open.reasoning, open.calls) = ([], "", "", [])
            }
            try await runTools(in: sessionId, message: assistantId, open: open, change: change)
            askedAt = CFAbsoluteTimeGetCurrent()
        }
    }

    /// The call being written that the person has to be asked about before it goes on.
    private func waiting(_ calls: [OpenReply.Call]) -> Int? {
        calls.firstIndex { $0.allowed == nil && ToolUse(name: $0.name, arguments: $0.arguments)?.asksBeforeWriting == true }
    }

    /// Ask about a call that has only begun. After a yes it goes on where it stopped. After a no it ends there: the model is
    /// told, and nothing of it was written.
    private func ask(about index: Int, in sessionId: String, message assistantId: UUID, open: () -> OpenReply, change: ((inout OpenReply) -> Void) -> Void) async throws {
        let call = open().calls[index]
        guard let use = ToolUse(name: call.name, arguments: call.arguments) else { return }
        var event = ToolEvent(id: call.id, name: call.name, arguments: call.arguments, output: "", isRunning: true, isAsking: true)
        upsertToolEvent(sessionId: sessionId, messageId: assistantId, event: event)
        let allowed = await decision(on: use.tool, for: call.id)
        try Task.checkCancellation()
        event.isAsking = nil
        if allowed {
            change { $0.calls[index].allowed = use.question }
        } else {
            event = ToolEvent(id: call.id, name: call.name, arguments: use.refusedArguments, output: "", isRunning: false, refused: true)
            change { open in
                var calls = Array(open.calls[...index])
                calls[index].arguments = use.refusedArguments
                calls[index].result = "The user said no."
                open.rounds.append(.init(content: open.content, reasoning: open.reasoning, calls: calls))
                (open.tokens, open.content, open.reasoning, open.calls) = ([], "", "", [])
            }
        }
        upsertToolEvent(sessionId: sessionId, messageId: assistantId, event: event)
        // Calls that were whole before this one.
        if !allowed { try await runTools(in: sessionId, message: assistantId, open: open, change: change) }
    }

    /// Runs the last turn's calls that have no result yet, and keeps each one's with the reply.
    private func runTools(in sessionId: String, message assistantId: UUID, open: () -> OpenReply, change: ((inout OpenReply) -> Void) -> Void) async throws {
        guard let round = open().rounds.indices.last else { return }
        for (index, call) in open().rounds[round].calls.enumerated() where call.result == nil {
            try Task.checkCancellation()
            var event = ToolEvent(id: call.id, name: call.name, arguments: call.arguments, output: "", isRunning: true)
            func show() { upsertToolEvent(sessionId: sessionId, messageId: assistantId, event: event) }
            let result: String
            if event.use?.isComplete == false {
                // It stayed cut off, as at the length limit: shown, but never run. Half a text would be saved as the whole.
                result = OpenReply.Call.lostResult
                event.refused = true
            } else if let use = event.use, use.tool.level != .never {
                var allowed = true
                if use.asks, !use.isCovered(by: call.allowed) {
                    event.isAsking = true
                    show()
                    allowed = await decision(on: use.tool, for: call.id)
                    event.isAsking = nil
                    try Task.checkCancellation()
                }
                show()
                var answer = allowed ? await use.run() : "The user said no."
                if allowed, use.tool == .files, use.action == "read", !Unfixed.on("readagain"),
                   let again = PageCheck.answerReadAgain(use.resolved.name, text: answer, seen: filesSeen(use.resolved.name, in: open())) { answer = again }
                if allowed, let name = use.saved(answer), ArtifactAccess.isPage(name) {
                    try Task.checkCancellation()
                    (answer, event.pageErrors) = await checkedPage(name, saved: answer, in: assistantId)
                    try Task.checkCancellation()
                }
                result = answer
                event.refused = allowed ? nil : true
            } else {
                result = "There is no such tool."
                event.refused = true
            }
            event.output = event.refused == true ? "" : result
            event.isRunning = false
            show()
            change { $0.rounds[round].calls[index].result = result }
        }
    }

    /// The texts of a file that are already in this reply: what the model wrote, and what it was given to read.
    private func filesSeen(_ name: String, in open: OpenReply) -> [String] {
        open.rounds.flatMap(\.calls).compactMap { call in
            guard let result = call.result, let use = ToolEvent(id: call.id, name: call.name, arguments: call.arguments, output: result, isRunning: false).use,
                  use.tool == .files, use.resolved.name == name else { return nil }
            return use.action == "write" ? use.resolved.text : use.action == "read" ? result : nil
        }
    }

    /// A whole page that the reply wrote as a code block becomes a file of the chat, as if the model had saved it with the
    /// files tool: it gets its card with Play, the page is run once unseen, and what that finds is shown on the card.
    func savePage(_ html: String, in messageId: UUID) {
        guard let sessionId = activeSession?.id, !isStreaming else { return }
        let name = HtmlPage.name { ToolFiles.text(of: $0) != nil }
        let saved = ToolFiles.write(name, html)
        guard saved == ToolFiles.savedAnswer(name) else { errorBanner = saved; return }
        let id = "block_" + UUID().uuidString
        let arguments = (try? JSONSerialization.data(withJSONObject: ["action": "write", "name": name], options: .sortedKeys)).map { String(decoding: $0, as: UTF8.self) } ?? "{}"
        var event = ToolEvent(id: id, name: "files", arguments: arguments, output: saved, isRunning: false)
        updateMessage(sessionId: sessionId, messageId: messageId) { message in
            // Chats from before the steps show their tools before the text: this one stays at the end.
            var steps = message.shownSteps
            steps.append(.init(id: id, kind: .tool, text: id))
            message.steps = steps
        }
        upsertToolEvent(sessionId: sessionId, messageId: messageId, event: event)
        saveToDisk()
        Task {
            let (answer, errors) = await checkedPage(name, saved: saved, in: messageId)
            event.output = answer
            event.pageErrors = errors
            upsertToolEvent(sessionId: sessionId, messageId: messageId, event: event)
            saveToDisk()
        }
    }

    /// Per reply, how often each page it saved had errors when run.
    private var pageRuns: [UUID: PageCheck.Tally] = [:]

    /// A page the model saved is run once, unseen: what the tool answers, and how many errors there were (nil: not run).
    private func checkedPage(_ name: String, saved: String, in reply: UUID) async -> (String, Int?) {
        // Simulator: TSUNAMI_UNFIX=autorun, lowmemory, runcap leave single parts out, to show that the test of each fails without it.
        if Unfixed.on("autorun") { return (saved, nil) }
        guard PageCheck.enoughMemory(free: ArtifactCheck.freeBytes()) || Unfixed.on("lowmemory") else { return (PageCheck.answerLowMemory(saved: saved), nil) }
        guard pageRuns[reply, default: .init()].mayRun(name) || Unfixed.on("runcap") else { return (PageCheck.answerNotRunAgain(saved: saved), nil) }
        guard let html = ToolFiles.text(of: name), let (errors, trial) = await ArtifactCheck.run(html: html) else {
            return (PageCheck.answerCouldNotStart(saved: saved), nil)
        }
        // A page with nothing to see counts like one with an error: the model is told, and it is run again after the fix.
        let problems = errors.count + (trial?.isEmpty == true ? 1 : 0)
        let last = pageRuns[reply, default: .init()].record(name, errors: problems)
        fputs("tsunami-swift: page \(name) run unseen: \(errors.count) errors\n", stderr)
        let canSearch = LocalTool.search.level != .never
        let said = PageCheck.answer(saved: saved, errors: errors, last: last, source: Unfixed.on("errorline") ? "" : html, canSearch: canSearch)
        return (said + (trial.map(PageTrial.answer) ?? ""), problems)
    }

    /// `ready`, for a reply that has begun: while the model is loaded for it, that is shown under it.
    private func readyToGoOn(_ sessionId: String, _ assistantId: UUID, engine: EngineController) async throws -> String {
        let begun = current(sessionId, assistantId)?.open.map { !$0.tokens.isEmpty || !$0.rounds.isEmpty } ?? false
        if begun, engine.state != "ready" { goingOnAfterLoad = assistantId }
        defer { if goingOnAfterLoad == assistantId { goingOnAfterLoad = nil } }
        return try await ready(for: sessionId, engine: engine)
    }

    /// The chat's own model, loaded and ready, loading it first if need be: never another
    /// model's. A message waits here while the model comes.
    private func ready(for sessionId: String, engine: EngineController) async throws -> String {
        guard let session = sessions.first(where: { $0.id == sessionId }), let own = Self.variant(session.modelId),
              ModelCatalog.isDownloaded(own) else {
            throw EngineController.ChatModelError.failed("This chat's model is no longer on the phone.")
        }
        for _ in 0..<3 {
            await models.bring(own, engine: engine)
            try Task.checkCancellation()
            let loaded = try await engine.readyForChat(seeing: hasPictures(sessionId))
            if loaded.id == own.id { return loaded.id }
            // Another chat's model got in between: put it right and ask again.
            fputs("tsunami-swift: \(loaded.id) was loaded for a chat of \(own.id); switching\n", stderr)
        }
        throw EngineController.ChatModelError.failed("\(own.shortTitle) couldn't be loaded.")
    }

    private func hasPictures(_ sessionId: String) -> Bool {
        sessions.first { $0.id == sessionId }?.messages.contains { $0.attachments?.contains(where: \.isImage) == true } ?? false
    }

    /// What the model is given of a message: its attachments' text, then its own, and the
    /// pictures themselves where the loaded model sees them.
    private static func content(of message: ChatMessage, seesPictures: Bool) -> Any {
        let items = message.attachments ?? []
        let pictures = seesPictures ? items.filter(\.isImage) : []
        let texts = items.filter { item in !pictures.contains(item) }.map(\.asText)
        let text = (texts + [message.content]).filter { !$0.isEmpty }.joined(separator: "\n\n")
        guard !pictures.isEmpty else { return text }
        let parts = pictures.compactMap { item -> [String: Any]? in
            guard let url = item.imageURL, let data = try? Data(contentsOf: url) else { return nil }
            return ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64," + data.base64EncodedString()]]
        }
        return parts + [["type": "text", "text": text.isEmpty ? "Describe this." : text]]
    }

    private struct RoundResult {
        let content: String
        let reasoning: String
        let calls: [OpenReply.Call]
        /// It stopped so that the person can be asked about its last call.
        var paused = false
        /// The engine ended it at its limit (finish_reason "length"), perhaps in the middle of a call.
        var cutByLength = false
        /// No room is left in the context for another word.
        var full = false
    }

    static let fullMessage = "The context is full, so the reply stops here. Start a new chat to go on."
    /// Tokens kept free at the end of the context.
    static let contextMargin = 64
    /// Under this many tokens of room a reply is not asked to go on.
    static let leastRoom = 16

    /// What is left of the context for a reply to this request: its window, less the prompt and a margin. The engine counts the prompt
    /// (`/v1/count`); where it cannot, a token is taken as three characters, which is on the safe side.
    private static func room(window: Int, messages: [[String: Any]], tools: [[String: Any]], kwargs: [String: Any]?, model: String) async -> Int {
        var body: [String: Any] = ["model": model, "messages": messages]
        if !tools.isEmpty { body["tools"] = tools }
        if let kwargs { body["chat_template_kwargs"] = kwargs }
        var prompt: Int?
        if var counting = try? request(body) {
            counting.url = EngineController.baseURL.appendingPathComponent("v1/count")
            counting.timeoutInterval = 20
            if let (data, response) = try? await URLSession.engine.data(for: counting), (response as? HTTPURLResponse)?.statusCode == 200 {
                prompt = ((try? JSONSerialization.jsonObject(with: data)) as? [String: Any])?["prompt_tokens"] as? Int
            }
        }
        let used = prompt ?? ((try? JSONSerialization.data(withJSONObject: body))?.count ?? 0) / 3
        return window - used - contextMargin
    }

    private func runOneCompletionRound(
        modelId: String,
        apiMessages: [[String: Any]],
        tools: [[String: Any]],
        askedAt: CFAbsoluteTime,
        window: Int,
        sessionId: String,
        assistantId: UUID
    ) async throws -> RoundResult {
        // The turn as far as it was written before a cut.
        let before = current(sessionId, assistantId)?.open ?? OpenReply()
        // A reply may use what is left of the context, not a fixed number of tokens.
        let kwargs = Self.templateSettings(for: apiMessages)
        let left = await Self.room(window: window, messages: apiMessages, tools: tools, kwargs: kwargs, model: modelId) - before.tokens.count
        guard left >= Self.leastRoom else {
            fputs("tsunami-swift: the context is full (\(window) tokens, \(left) left)\n", stderr)
            return RoundResult(content: before.content, reasoning: before.reasoning, calls: before.calls, full: true)
        }
        var payload: [String: Any] = [
            "model": modelId, "messages": apiMessages, "stream": true, "max_tokens": left, "temperature": 0.7,
            "stream_options": ["include_usage": true], "return_token_ids": true,
        ]
        if !before.tokens.isEmpty {
            payload["continue_token_ids"] = before.tokens
            fputs("tsunami-swift: going on after \(before.tokens.count) tokens\n", stderr)
        }
        if !tools.isEmpty { payload["tools"] = tools }
        if let kwargs { payload["chat_template_kwargs"] = kwargs }
        var firstTokenAt: CFAbsoluteTime? = nil
        var chunkCount = 0
        let countBefore = current(sessionId, assistantId)?.tokenCount ?? 0
        var finished = false
        var cutByLength = false
        var pausing = false
        var usage: Usage?
        modelWrites = true
        endingInOrder = false
        defer { modelWrites = false }

        let (bytes, resp) = try await URLSession.engine.bytes(for: Self.request(payload))
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            var errBody = ""
            for try await line in bytes.lines { errBody += line }
            // 404, 409 and 5xx: the model is no longer there.
            if http.statusCode >= 500 || http.statusCode == 404 || http.statusCode == 409 { throw ModelLost(reason: "HTTP \(http.statusCode) \(errBody.prefix(200))") }
            throw NSError(
                domain: "TsunamiChat",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "Engine error (\(http.statusCode)): \(errBody.prefix(200))"]
            )
        }

        var rawContent = before.content
        var rawReasoning = before.reasoning
        var calls = before.calls
        // When a call's first words came, when there was something for its card, and how long it was: the log shows
        // why a card was late, never what is in it.
        var began: [Int: (at: CFAbsoluteTime, first: String?, card: String?)] = [:]
        func told(_ index: Int, whole: Bool) {
            guard let times = began[index], calls.indices.contains(index) else { return }
            let action = ToolUse(name: calls[index].name, arguments: calls[index].arguments)?.actionForLog ?? ""
            fputs("tsunami-swift: call \(calls[index].name)\(action): first words \(times.first ?? "none"), card \(times.card ?? "none"), \(whole ? "whole" : "cut off") after "
                + "\(Int((CFAbsoluteTimeGetCurrent() - times.at) * 1000)) ms with \(calls[index].arguments.count) characters\n", stderr)
            began[index] = nil
        }
        defer { for index in began.keys.sorted() { told(index, whole: finished && !cutByLength) } }
        // What came since the last tokens did. It counts only with its own: shown or kept
        // without them, it would be written again when the reply goes on.
        var newContent = "", newReasoning = "", newCalls: [(index: Int, id: String?, name: String, arguments: String)] = []
        // A call to the files tool that is written wrongly (a key twice, an `old` that is a whole page): the model is stopped at
        // once, in order, and told why. Half an hour at a slow speed is too long to find out that it was lost.
        var broken: (index: Int, reason: String)?

        func take(_ tokens: [UInt32]) {
            guard !newContent.isEmpty || !newReasoning.isEmpty || !newCalls.isEmpty || !tokens.isEmpty else { return }
            rawContent += newContent
            rawReasoning += newReasoning
            let wrote = !newContent.isEmpty || !newReasoning.isEmpty
            (newContent, newReasoning) = ("", "")
            for new in newCalls {
                while calls.count <= new.index { calls.append(.init(id: "call_\(calls.count)", name: "", arguments: "")) }
                if let id = new.id, !id.isEmpty { calls[new.index].id = id }
                calls[new.index].name += new.name
                calls[new.index].arguments += new.arguments
            }
            let called = Set(newCalls.map(\.index))
            newCalls = []
            let now = CFAbsoluteTimeGetCurrent()
            if wrote {
                if firstTokenAt == nil { firstTokenAt = now }
                chunkCount += 1
            }
            let (visible, inlineThink) = Self.splitInlineThink(rawContent)
            let thoughts = [rawReasoning, inlineThink].filter { !$0.isEmpty }.joined(separator: "\n")
            let ttft = firstTokenAt.map { ($0 - askedAt) * 1000.0 }
            let decodeElapsed = firstTokenAt.map { max(now - $0, 0.001) } ?? 0.001
            let tps = chunkCount > 1 ? Double(chunkCount - 1) / decodeElapsed : nil
            self.updateMessage(sessionId: sessionId, messageId: assistantId) { msg in
                var open = msg.open ?? OpenReply()
                open.tokens += tokens
                open.content = rawContent
                open.reasoning = rawReasoning
                open.calls = calls
                msg.open = open
                msg.steps = open.steps(content: visible, reasoning: thoughts, calls: calls)
                guard wrote else { return }
                (msg.content, msg.reasoning) = open.shown(content: visible, reasoning: thoughts)
                // A reply after a tool call or a cut keeps its first wait.
                if msg.ttftMs == nil { msg.ttftMs = ttft }
                msg.tokPerSec = tps
                msg.tokenCount = countBefore + chunkCount
            }
            // A call is on the screen while it is written.
            for index in called.sorted() where !calls[index].name.isEmpty {
                let call = calls[index]
                var times = began[index] ?? (now, nil, nil)
                let passed = "\(Int((now - times.at) * 1000)) ms, \(call.arguments.count) characters"
                if times.first == nil, !call.arguments.isEmpty { times.first = passed }
                if times.card == nil, ToolUse(name: call.name, arguments: call.arguments)?.writing != nil { times.card = passed }
                began[index] = times
                upsertToolEvent(sessionId: sessionId, messageId: assistantId,
                                event: ToolEvent(id: call.id, name: call.name, arguments: call.arguments, output: "", isRunning: true))
                if broken == nil, call.name == "files", !WritingFix.off("brokenedit"), let reason = ToolWriting.whyBroken(call.arguments) {
                    broken = (index, reason)
                    fputs("tsunami-swift: a files call is written wrongly after \(call.arguments.count) characters; the reply ends in order\n", stderr)
                    Task { _ = await Self.askToStop() }
                }
            }
        }

        ModelDeaths.began()
        defer { ModelDeaths.ended() }
        for try await line in bytes.lines {
            if Task.isCancelled { break }
            guard line.hasPrefix("data: ") else { continue }
            let dataStr = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
            if dataStr == "[DONE]" { break }
            guard let jsonData = dataStr.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else { continue }
            // A failure after the reply began comes inside the stream, which then just ends.
            if let error = obj["error"] { throw ModelLost(reason: String(describing: error).prefix(300).description) }
            if let counted = Usage(obj["usage"]) { usage = counted }
            if let tokens = obj["token_ids"] as? [NSNumber] {
                take(tokens.map(\.uint32Value))
                if !pausing, waiting(calls) != nil {
                    // It ends in order, as when it is left; what is on its way still comes.
                    pausing = true
                    Task { _ = await Self.askToStop() }
                }
            }
            guard let choice = (obj["choices"] as? [[String: Any]])?.first else { continue }
            if let reason = choice["finish_reason"] as? String {
                finished = true
                if reason == "length" { cutByLength = true }
                // The end has no tokens of its own, and nothing goes on after it.
                take([])
            }
            guard let delta = choice["delta"] as? [String: Any] else { continue }
            if let r = delta["reasoning_content"] as? String { newReasoning += r }
            if let c = delta["content"] as? String { newContent += c }
            if let tcs = delta["tool_calls"] as? [[String: Any]] {
                for tc in tcs {
                    let function = tc["function"] as? [String: Any]
                    newCalls.append((tc["index"] as? Int ?? 0, tc["id"] as? String, function?["name"] as? String ?? "", function?["arguments"] as? String ?? ""))
                }
            }
        }

        try Task.checkCancellation()
        // Ended in order because the person left or stopped it; what came is all in.
        if !finished, endingInOrder { throw CancellationError() }
        if let broken, calls.indices.contains(broken.index) {
            // It is shown as it was written, as not saved; the model is told why, and what it is given back of the call is short.
            let call = calls[broken.index]
            upsertToolEvent(sessionId: sessionId, messageId: assistantId,
                            event: ToolEvent(id: call.id, name: call.name, arguments: call.arguments, output: "", isRunning: false, refused: true))
            calls[broken.index].result = broken.reason
            calls[broken.index].arguments = ToolUse(name: call.name, arguments: call.arguments)?.refusedArguments ?? "{}"
            return RoundResult(content: rawContent, reasoning: rawReasoning, calls: calls.filter { !$0.name.isEmpty })
        }
        if !finished, pausing { return RoundResult(content: rawContent, reasoning: rawReasoning, calls: calls, paused: true) }
        guard finished else { throw ModelLost(reason: "the reply ended without its last word") }
        if let usage {
            fputs("tsunami-swift: turn \(usage), \(usage.output) out, TTFT \(firstTokenAt.map { String(format: "%.1f", $0 - askedAt) } ?? "–") s\n", stderr)
        }
        // At the length limit the calls stay as they are, cut off or not: the reply goes on from them.
        return RoundResult(content: rawContent, reasoning: rawReasoning, calls: cutByLength ? calls : calls.filter { !$0.name.isEmpty }, cutByLength: cutByLength)
    }

    // MARK: asking

    enum ToolAnswer { case once, always, no }
    private var asking: (call: String, tool: LocalTool, answer: CheckedContinuation<Bool, Never>)?

    /// Waits for the card's answer. Stopping the reply is a no.
    private func decision(on tool: LocalTool, for call: String) async -> Bool {
        await withTaskCancellationHandler {
            await withCheckedContinuation { answer in
                if Task.isCancelled { answer.resume(returning: false) } else {
                    live?.show() // the card is on the screen before the view goes to it
                    asking = (call, tool, answer)
                    questionOpen = true
                }
            }
        } onCancel: {
            Task { @MainActor in self.answer(call, .no) }
        }
    }

    /// The person's answer to a card. Nothing else grants a tool anything.
    func answer(_ call: String, _ answer: ToolAnswer) {
        guard let asking, asking.call == call else { return }
        self.asking = nil
        questionOpen = false
        if answer == .always { asking.tool.level = .always }
        asking.answer.resume(returning: answer != .no)
    }

    /// The reply being written is changed in its own object; the chat store's list stays as it was until it ends.
    private func updateMessage(sessionId: String, messageId: UUID, mutate: (inout ChatMessage) -> Void) {
        if let live, live.id == messageId, live.sessionId == sessionId {
            let began = CFAbsoluteTimeGetCurrent()
            live.edit(mutate)
            RenderStats.update(CFAbsoluteTimeGetCurrent() - began)
            return
        }
        guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) else { return }
        let began = CFAbsoluteTimeGetCurrent()
        mutate(&sessions[sIdx].messages[mIdx])
        sessions[sIdx].updatedAt = Date()
        RenderStats.update(CFAbsoluteTimeGetCurrent() - began)
    }

    /// The reply ended (or was stopped): what it wrote goes into the chat, and the screen has all of it.
    private func finishLive(_ messageId: UUID) {
        guard let reply = live, reply.id == messageId else { return }
        reply.show()
        if let sIdx = sessions.firstIndex(where: { $0.id == reply.sessionId }),
           let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
            sessions[sIdx].messages[mIdx] = reply.latest
            sessions[sIdx].updatedAt = Date()
        }
        live = nil
        findLatestFiles()
    }

    /// A message as it is now, the reply being written included.
    private func current(_ session: String, _ message: UUID) -> ChatMessage? {
        if let live, live.id == message, live.sessionId == session { return live.latest }
        return sessions.first(where: { $0.id == session })?.messages.first(where: { $0.id == message })
    }

    private func removeMessage(sessionId: String, messageId: UUID) {
        guard let index = sessions.firstIndex(where: { $0.id == sessionId }) else { return }
        sessions[index].messages.removeAll { $0.id == messageId }
    }

    private func upsertToolEvent(sessionId: String, messageId: UUID, event: ToolEvent) {
        updateMessage(sessionId: sessionId, messageId: messageId) { msg in
            if let idx = msg.toolEvents.firstIndex(where: { $0.id == event.id }) {
                msg.toolEvents[idx] = event
            } else {
                msg.toolEvents.append(event)
            }
        }
        if !event.isRunning, event.use?.saved(event.output) != nil { findLatestFiles() }
    }

    /// Only when a file was saved or another chat is open: it reads every call of the chat.
    private func findLatestFiles() {
        var latest: [String: String] = [:]
        for message in activeSession?.messages ?? [] {
            let now = live?.id == message.id ? live?.latest ?? message : message
            for event in now.toolEvents where !event.isRunning {
                if let name = event.use?.saved(event.output) { latest[name] = event.id }
            }
        }
        if latest != latestFiles { latestFiles = latest }
    }

    private static func splitInlineThink(_ raw: String) -> (visible: String, think: String) {
        guard let open = raw.range(of: "<think>") else {
            return (raw, "")
        }
        let before = String(raw[..<open.lowerBound])
        let afterOpen = raw[open.upperBound...]
        if let close = afterOpen.range(of: "</think>") {
            let think = String(afterOpen[..<close.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let after = String(afterOpen[close.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            let visible = [before.trimmingCharacters(in: .whitespacesAndNewlines), after]
                .filter { !$0.isEmpty }
                .joined(separator: "\n\n")
            return (visible, think)
        } else {
            let think = String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines)
            return (before.trimmingCharacters(in: .whitespacesAndNewlines), think)
        }
    }

    private func loadFromDisk() {
        guard let chats = file.read() else {
            read = false
            return
        }
        sessions = chats.sorted { $0.updatedAt > $1.updatedAt }
        for s in sessions.indices {
            // The app was ended under a reply (iOS taking its memory, a crash, a swipe away): it was in progress, and has what
            // the model needs to go on from its last token. It is taken up like a reply that was left, at the launch or when
            // its chat is opened. (TSUNAMI_UNFIX=launch brings back the old way: only a reply left in order went on.)
            if !WritingFix.off("launch"), let last = sessions[s].messages.indices.last, sessions[s].messages[last].role == "assistant",
               sessions[s].messages[last].open != nil, sessions[s].messages[last].left != true {
                fputs("tsunami-swift: a reply the app was ended under is taken up again\n", stderr)
                sessions[s].messages[last].left = true
            }
            // A tool the app died under did not run, and nothing goes on with it by itself.
            for m in sessions[s].messages.indices where sessions[s].messages[m].left != true { Self.endTools(in: &sessions[s].messages[m]) }
        }
    }

    /// The launch has no way to go on with the replies that were in progress (the model may not be loaded, the phone has had
    /// trouble with it): they stand as stopped, with what was written. A call that was being written did not run: it says so.
    func endRepliesLeftAtLaunch() {
        var changed = false
        for s in sessions.indices {
            for m in sessions[s].messages.indices where sessions[s].messages[m].left == true {
                end(left: m, in: s)
                changed = true
            }
        }
        if changed { saveToDisk() }
    }

    private func end(left message: Int, in session: Int) {
        fputs("tsunami-swift: a reply that was left cannot go on: it stays as written\n", stderr)
        sessions[session].messages[message].left = nil
        sessions[session].messages[message].open = nil
        Self.endTools(in: &sessions[session].messages[message])
    }

    /// The uncensored Qwen of earlier builds (AtomicChat's quants) gave way to the original. Its chats
    /// go on with the original, once: they are not left to a model that is no longer offered.
    static let uncensoredQwen: Set<String> = ["qwen4-35b-a3b-uncensored-iq2_xs", "qwen4-35b-a3b-uncensored-iq3_s"]

    /// `sessions` with the chats of the models in `old` moved to `new`; chats of other models are untouched.
    static func moving(_ sessions: [ChatSession], from old: Set<String>, to new: String) -> [ChatSession] {
        sessions.map { session in
            guard old.contains(session.modelId) else { return session }
            var moved = session
            moved.modelId = new
            return moved
        }
    }

    private func moveQwenChatsOnce() {
        // The original, once it is the one to go on with (in the personal build: whole on the phone and no
        // uncensored one left). Not before: the move is then still to come, and the key stays unset.
        var target = ModelCatalog.qwenToMoveTo
        #if DEBUG
        // Simulator: TSUNAMI_MOVE_QWEN=1 does it in any build, as often as asked.
        if ProcessInfo.processInfo.environment["TSUNAMI_MOVE_QWEN"] == "1" { target = ModelCatalog.originalQwen; UserDefaults.standard.removeObject(forKey: movedKey) }
        #endif
        // A run that saves no chats (TSUNAMI_PRIVATE) moves nothing and marks nothing: the move would be in
        // memory only, and no later start would make it again. (Chats seeded in the simulator for a test are
        // the same, but the tests hold the mark back themselves.)
        var forced = false
        #if DEBUG
        forced = ProcessInfo.processInfo.environment["TSUNAMI_MOVE_QWEN"] == "1"
        #endif
        guard forced || !writesNothing else { return }
        guard !UserDefaults.standard.bool(forKey: movedKey), let target else { return }
        // It happens once, so it counts only when it is on the disk: else the next start tries again.
        guard read else {
            fputs("tsunami-swift: the uncensored Qwen's chats are not moved yet: the chats were not read\n", stderr)
            return
        }
        let moved = Self.moving(sessions, from: Self.uncensoredQwen, to: target.id)
        if moved != sessions {
            sessions = moved
            guard saveToDisk() || seededForDebug else {
                fputs("tsunami-swift: the uncensored Qwen's chats are not moved yet: they were not saved\n", stderr)
                return
            }
        }
        UserDefaults.standard.set(true, forKey: movedKey)
    }

    /// Simulator only: chats made by TSUNAMI_CHATS stay out of the chats on disk.
    private var seededForDebug = false

    /// TSUNAMI_PRIVATE=1 (development builds; the App Store build has no launch switches): this run
    /// writes no chats to disk, so that test messages sent from the command line leave no chat behind.
    private let writesNothing = LaunchSwitches.environment["TSUNAMI_PRIVATE"] == "1"

    /// Whether the chats are on the disk now.
    @discardableResult
    func saveToDisk() -> Bool {
        if seededForDebug || writesNothing { return false }
        var all = sessions
        // What the reply being written has so far goes to the disk, without touching what the screen watches.
        if let live, let sIdx = all.firstIndex(where: { $0.id == live.sessionId }),
           let mIdx = all[sIdx].messages.firstIndex(where: { $0.id == live.id }) {
            all[sIdx].messages[mIdx] = live.latest
        }
        let nonEmptyAndDraft = Array(all.prefix(80))
        return file.write(nonEmptyAndDraft)
    }
}

// MARK: the context sheet

/// What the next request to the model carries for the open chat, in the parts the context sheet counts.
struct ContextPayload {
    let model: String
    let system: [String: Any]
    /// The chat's messages as they are sent, and the same without what was attached, and without the thoughts sent again
    /// (only where there are any).
    let history: [[String: Any]]
    let historyWithoutFiles: [[String: Any]]?
    let historyWithoutThoughts: [[String: Any]]?
    /// The turns of the reply being written that ended in tool calls, with their results.
    let rounds: [[String: Any]]
    let tools: [[String: Any]]
    let kwargs: [String: Any]?
    /// The tokens of the turn being written, as the engine gave them.
    let liveTokens: Int
}

extension ChatStore {
    /// What changes the counts of the open chat, apart from the words of the turn being written: when it is the same as it was,
    /// only `liveTokens` moved.
    struct ContextSignature: Equatable {
        var session: String, messages: Int, last: UUID?, lastLength: Int, rounds: Int, results: Int, model: String
    }

    func contextSignature(engine: EngineController) -> ContextSignature? {
        guard let model = engine.loadedVariant, let session = activeSession else { return nil }
        let last = session.messages.last
        let open = last.flatMap { current(session.id, $0.id)?.open }
        let message = last.flatMap { current(session.id, $0.id) }
        return ContextSignature(
            session: session.id, messages: session.messages.count, last: last?.id,
            lastLength: (message?.content.utf8.count ?? 0) + (open == nil ? (message?.reasoning.utf8.count ?? 0) : 0),
            rounds: open?.rounds.count ?? 0, results: open?.rounds.reduce(0) { $0 + $1.calls.filter { $0.result != nil }.count } ?? 0, model: model.id)
    }

    /// The open chat as the next request sends it. The last reply, if it is still being written (or waits to go on), is not
    /// in the history: its finished turns come as tool calls and results, and the turn under way as its tokens.
    func contextPayload(engine: EngineController) -> ContextPayload? {
        guard let model = engine.loadedVariant, let session = activeSession else { return nil }
        let last = session.messages.last
        let unfinished = last.flatMap { $0.role == "assistant" && current(session.id, $0.id)?.open != nil ? $0 : nil }
        let end = unfinished?.id
        let open = unfinished.flatMap { current(session.id, $0.id)?.open }
        let full = history(of: session.id, upTo: end, engine: engine)
        guard let system = full.first else { return nil }
        let asked = session.messages.last { $0.role == "user" }?.content ?? ""
        let tools = Self.definitions(of: LocalTool.wanted(for: asked, used: usedTools(in: session.id)))
        let hasFiles = session.messages.contains { $0.attachments?.isEmpty == false }
        let hasThoughts = full.contains { $0["reasoning_content"] != nil }
        return ContextPayload(
            model: model.id, system: system, history: Array(full.dropFirst()),
            historyWithoutFiles: hasFiles ? Array(history(of: session.id, upTo: end, engine: engine, files: false).dropFirst()) : nil,
            historyWithoutThoughts: hasThoughts ? Array(history(of: session.id, upTo: end, engine: engine, thoughts: false).dropFirst()) : nil,
            rounds: open?.messages ?? [], tools: tools, kwargs: Self.templateSettings(for: full),
            liveTokens: open?.tokens.count ?? 0)
    }
}
