import Combine
import Foundation

/// Counts what fills the model's context for the open chat, for the ring and its sheet.
///
/// The engine's own tokenizer does the counting (`POST /v1/count`: the chat template and the tokenizer, with no model bound, so it
/// does not wait for a reply being written). Counted are exactly the messages, tools and template settings a request carries. The
/// parts are got by differences between counts: the system prompt is a request of its own with an empty message, the tools what
/// they add to it, what was attached and the thoughts sent again what taking them out saves, the tool turns of the reply being
/// written what its request is without them, and the messages the rest. A count is kept for as long as what it counted is
/// unchanged, so a refresh after a turn costs one or two requests, and the turn being written is added from the tokens the engine
/// gave for it, with no request at all. It refreshes after a change of the chat, and about once a second while a reply is written.
///
/// Where the engine cannot count, there is no figure: the ring stays away.
@MainActor
final class ContextMeter: ObservableObject {
    @Published private(set) var usage: ContextUsage?

    private weak var chat: ChatStore?
    private weak var engine: EngineController?
    private var watching: Set<AnyCancellable> = []
    private var ticking: Task<Void, Never>?
    private var counting: Task<Void, Never>?
    /// What was counted last, without the turn being written.
    private var counted: (signature: ChatStore.ContextSignature, window: Int, usage: ContextUsage)?
    /// Counts by what they counted.
    private var kept: [Int: Int] = [:]

    func attach(chat: ChatStore, engine: EngineController) {
        guard self.chat == nil else { return }
        self.chat = chat
        self.engine = engine
        // After a change of the chat, or of what is loaded; one second at most between two.
        Publishers.Merge4(chat.objectWillChange.map { _ in () }, engine.$state.map { _ in () }, engine.$loadedContext.map { _ in () }, engine.$loadedVariant.map { _ in () })
            .throttle(for: .seconds(1), scheduler: DispatchQueue.main, latest: true)
            // After the change itself: these publishers speak before it is made.
            .sink { [weak self] in Task { @MainActor in self?.refresh() } }
            .store(in: &watching)
        chat.$isStreaming.removeDuplicates().sink { [weak self] streaming in Task { @MainActor in self?.streaming(streaming) } }.store(in: &watching)
        refresh()
    }

    /// While a reply is written: the turn's tokens grow, and a tool's result may come.
    private func streaming(_ on: Bool) {
        ticking?.cancel()
        refresh()
        guard on else { return }
        ticking = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                refresh()
            }
        }
    }

    func refresh() {
        guard let chat, let engine, engine.state == "ready", let window = engine.loadedContext, window > 0,
              let signature = chat.contextSignature(engine: engine) else {
            counting?.cancel()
            counted = nil
            if usage != nil { usage = nil }
            return
        }
        // Only the turn being written moved: no request.
        if let counted, counted.signature == signature, counted.window == window {
            publish(counted.usage, live: chat.contextPayload(engine: engine)?.liveTokens ?? 0)
            return
        }
        guard let payload = chat.contextPayload(engine: engine) else { return }
        counting?.cancel()
        counting = Task {
            guard let base = await count(payload, window: window), !Task.isCancelled else { return }
            counted = (signature, window, base)
            publish(base, live: payload.liveTokens)
        }
    }

    private func publish(_ base: ContextUsage, live: Int) {
        var shown = base
        shown.messages += live
        if shown != usage { usage = shown }
    }

    // MARK: counting

    private func count(_ payload: ContextPayload, window: Int) async -> ContextUsage? {
        let empty: [String: Any] = ["role": "user", "content": ""]
        func asked(_ messages: [[String: Any]], tools: [[String: Any]]) async -> Int? {
            await self.count(model: payload.model, messages: messages, tools: tools, kwargs: payload.kwargs)
        }
        // A request with nothing said: the system prompt, and what the template puts round any request.
        guard let bare = await asked([payload.system, empty], tools: []) else { return nil }
        var tools = 0
        if !payload.tools.isEmpty {
            guard let withTools = await asked([payload.system, empty], tools: payload.tools) else { return nil }
            tools = max(withTools - bare, 0)
        }
        let said = payload.history + payload.rounds
        var total = bare + tools
        if !said.isEmpty {
            guard let whole = await asked([payload.system] + said, tools: payload.tools) else { return nil }
            total = whole
        }
        var smallerWithoutFiles: Int?, smallerWithoutThoughts: Int?, smallerWithoutRounds: Int?
        if let without = payload.historyWithoutFiles {
            guard let smaller = await asked([payload.system] + without + payload.rounds, tools: payload.tools) else { return nil }
            smallerWithoutFiles = smaller
        }
        if let without = payload.historyWithoutThoughts {
            guard let smaller = await asked([payload.system] + without + payload.rounds, tools: payload.tools) else { return nil }
            smallerWithoutThoughts = smaller
        }
        if !payload.rounds.isEmpty {
            guard let smaller = await asked([payload.system] + payload.history, tools: payload.tools) else { return nil }
            smallerWithoutRounds = smaller
        }
        return ContextUsage.breakdown(window: window, bare: bare, tools: tools, total: total,
                                      withoutFiles: smallerWithoutFiles, withoutThoughts: smallerWithoutThoughts, withoutRounds: smallerWithoutRounds)
    }

    /// One request's tokens, by the engine; nil where it cannot say.
    private func count(model: String, messages: [[String: Any]], tools: [[String: Any]], kwargs: [String: Any]?) async -> Int? {
        var made: [String: Any] = ["model": model, "messages": messages]
        if !tools.isEmpty { made["tools"] = tools }
        if let kwargs { made["chat_template_kwargs"] = kwargs }
        let body = made
        // Away from the main thread: a chat with a file in it is large.
        guard let data = await Task.detached(priority: .utility, operation: { try? JSONSerialization.data(withJSONObject: body, options: .sortedKeys) }).value else { return nil }
        let key = data.hashValue ^ data.count
        if let known = kept[key] { return known }
        var request = URLRequest(url: EngineController.baseURL.appendingPathComponent("v1/count"))
        request.httpMethod = "POST"
        request.timeoutInterval = 20
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = data
        guard let (answer, response) = try? await URLSession.engine.data(for: request), (response as? HTTPURLResponse)?.statusCode == 200,
              let tokens = (try? JSONSerialization.jsonObject(with: answer) as? [String: Any])?["prompt_tokens"] as? Int else { return nil }
        if kept.count > 200 { kept.removeAll() }
        kept[key] = tokens
        return tokens
    }
}
