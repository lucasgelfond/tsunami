import Foundation

/// The plans of every quant of the models on the phone, made in the background and kept for good. The quant someone looks
/// at comes first, then those nearest to it in size; with no page open, those nearest to the one the chats use.
@MainActor
final class QuantPlanner: ObservableObject {
    /// What each quant's settings take, by quant.
    @Published var tables: [String: SettingsTable] = [:]
    /// Every quant of a repository, smallest first.
    @Published private(set) var quants: [String: [ModelVariant]] = [:]
    /// The quant on the open page's controls.
    private var looked: ModelVariant?
    /// The setting on the controls is being planned: no other quant is begun.
    var isHeld = false

    private let engine: EngineController
    private unowned let speeds: SpeedEstimates
    private var lanes: [Task<Void, Never>] = []
    private var taken: Set<String> = []
    /// Not planned for a reason that may pass, such as no network: asked for again the next time planning starts.
    private var skipped: Set<String> = []
    private var listed: Set<String> = []
    /// Headers arrive side by side; the engine plans them one after another.
    private static let laneCount = 3

    init(engine: EngineController, speeds: SpeedEstimates) {
        self.engine = engine
        self.speeds = speeds
    }

    // MARK: what is known

    func isTooBig(_ quant: ModelVariant) -> Bool { speeds.estimates[quant.id].map { !$0.fits || $0.unsupported != nil } ?? false }
    func isPlanned(_ quant: ModelVariant) -> Bool { tables[quant.id] != nil || isTooBig(quant) }
    private func isLeft(_ quant: ModelVariant) -> Bool { !isPlanned(quant) && !speeds.failed.contains(quant.id) && !skipped.contains(quant.id) }
    func isWorking(on repository: String) -> Bool { !lanes.isEmpty && quants[repository]?.contains(where: isLeft) == true }

    /// Those known on the phone; the rest of the repository's as soon as its list is here.
    func quants(of model: ModelVariant) -> [ModelVariant] { quants[model.repository] ?? Self.known(model.repository) }
    private static func known(_ repository: String) -> [ModelVariant] {
        ModelCatalog.variants.filter { $0.repository == repository }.sorted { $0.approxBytes < $1.approxBytes }
    }

    // MARK: what is next

    /// A page shows `model`: its quants come before every other model's, the nearest first.
    func look(at model: ModelVariant) {
        looked = model
        start()
    }
    func lookAway() {
        looked = nil
        isHeld = false
    }

    /// Plan what is not planned yet, unless that is already under way.
    func start() {
        #if DEBUG && targetEnvironment(simulator)
        // The stand-in engine's tests ask Hugging Face nothing.
        if looked == nil, ProcessInfo.processInfo.environment["TSUNAMI_HUB"] == nil { return }
        #endif
        guard lanes.isEmpty else { return }
        (skipped, listed) = ([], [])
        lanes = (0..<Self.laneCount).map { _ in Task { await run() } }
        Task {
            for lane in lanes { await lane.value }
            lanes = []
            // Another model was opened as the last of them ended.
            if let looked, next() != nil || !listed.contains(looked.repository) { start() }
        }
    }

    private func run() async {
        while !Task.isCancelled {
            guard mayWork else {
                try? await Task.sleep(for: .seconds(1))
                continue
            }
            for model in models where listed.insert(model.repository).inserted { await list(model) }
            guard let quant = next() else {
                // Another lane may still bring a list.
                if taken.isEmpty { return }
                try? await Task.sleep(for: .milliseconds(200))
                continue
            }
            taken.insert(quant.id)
            let table = await makeTable(of: quant)
            taken.remove(quant.id)
            if tables[quant.id] == nil, let table { tables[quant.id] = table }
            if !isPlanned(quant) { skipped.insert(quant.id) }
        }
    }

    /// The model on the page, then each one on the phone, at the quant to start from.
    private var models: [ModelVariant] {
        var here: [ModelVariant] = looked.map { [$0] } ?? []
        for model in [engine.chatModel].compactMap({ $0 }) + ModelCatalog.variants where ModelCatalog.isDownloaded(model) {
            if !here.contains(where: { $0.repository == model.repository }) { here.append(model) }
        }
        return here
    }

    private func next() -> ModelVariant? {
        for model in models {
            if let quant = Self.nearest(to: model, in: quants(of: model)).first(where: { isLeft($0) && !taken.contains($0.id) }) { return quant }
        }
        return nil
    }

    /// The place of a quant that is planned in the background; 0 for one that someone asked for.
    func rank(of quant: ModelVariant) -> Int {
        guard taken.contains(quant.id) else { return 0 }
        let order = models.flatMap { Self.nearest(to: $0, in: quants(of: $0)) }
        return (order.firstIndex { $0.id == quant.id } ?? order.count) + 1
    }

    /// `model` first, then its neighbours in the list, each side in turn.
    static func nearest(to model: ModelVariant, in quants: [ModelVariant]) -> [ModelVariant] {
        guard let at = quants.firstIndex(where: { $0.id == model.id }) else { return quants }
        return NearestFirst.order(count: quants.count, from: at).map { quants[$0] }
    }

    /// Behind loads and replies always; with no page open also not on a low battery, a hot phone, or mobile data that was not allowed.
    private var mayWork: Bool {
        guard engine.inFront, !isHeld else { return false }
        if looked != nil { return true }
        let phone = ProcessInfo.processInfo
        return !phone.isLowPowerModeEnabled && phone.thermalState.rawValue < ProcessInfo.ThermalState.serious.rawValue
            && (NetworkCost.shared.isFree || DownloadPolicy.allowsCellular()) && engine.state != "loading" && !engine.isStreaming
    }

    // MARK: the lists

    private func list(_ model: ModelVariant) async {
        let repository = model.repository, file = folder.appendingPathComponent("list-\(Self.name(repository)).json"), known = Self.known(repository)
        func show(_ all: [ModelVariant]) {
            let all = all.map { quant in known.first { $0.id == quant.id } ?? quant }
            quants[repository] = (all + known.filter { own in !all.contains { $0.id == own.id } }).sorted { $0.approxBytes < $1.approxBytes }
        }
        let kept = (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode([ModelVariant].self, from: $0) }
        if let kept { show(kept) }
        let fresh = Task {
            guard let all = try? await HuggingFace.siblings(of: known.isEmpty ? [model] : known), !all.isEmpty else { return }
            show(all)
            try? JSONEncoder().encode(all).write(to: file)
        }
        // A list from before will do to begin with.
        if kept == nil { _ = await fresh.value }
    }

    // MARK: the tables

    /// Everything here is kept in Application Support, which iOS never empties, for as long as the planning code stays the same.
    static let store = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("TsunamiCache/quant-tables", isDirectory: true)
    private var folder: URL {
        try? FileManager.default.createDirectory(at: Self.store, withIntermediateDirectories: true)
        return Self.store
    }
    private static func name(_ id: String) -> String { id.replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: ":", with: "_") }
    private func file(of quant: ModelVariant) -> URL { folder.appendingPathComponent("table-\(speeds.planner)-\(Self.name(quant.id)).json") }

    /// Other planning code: its tables are made again. The lists stay.
    func forgetTables() {
        tables = [:]
        for file in (try? FileManager.default.contentsOfDirectory(at: Self.store, includingPropertiesForKeys: nil)) ?? [] where file.lastPathComponent.hasPrefix("table-") {
            try? FileManager.default.removeItem(at: file)
        }
    }

    private nonisolated static func table(_ data: Data) -> SettingsTable? {
        (try? JSONDecoder().decode(SettingsTable.Answer.self, from: data)).flatMap { SettingsTable($0) }
    }

    /// The table of `quant`, planning it first where it never was. `urgent`: someone looks at a page that waits for it.
    func makeTable(of quant: ModelVariant, urgent: Bool = false) async -> SettingsTable? {
        if let made = tables[quant.id] { return made }
        // Reading one from Hugging Face again would fetch its header again.
        if !ModelCatalog.isDownloaded(quant), let data = try? Data(contentsOf: file(of: quant)), let kept = Self.table(data) { return kept }
        if let read = await readTable(of: quant) { return read }
        guard !Task.isCancelled, let estimate = await speeds.settle(quant, urgent: urgent), estimate.unsupported == nil else { return nil }
        if let read = await readTable(of: quant) { return read }
        // Its speed was known, but the engine has let go of the plan.
        guard !Task.isCancelled, await engine.plan(of: quant, context: estimate.context_tokens, kv: .k8v4, weightCap: nil, background: !urgent) != nil else { return nil }
        return await readTable(of: quant)
    }

    /// The plans already made for `quant`, and the table they give; none where it was never planned.
    func readTable(of quant: ModelVariant) async -> SettingsTable? {
        guard let source = try? await quant.planningSource() else { return nil }
        var req = URLRequest(url: EngineController.baseURL.appendingPathComponent("api/model/table"))
        req.httpMethod = "POST"
        req.timeoutInterval = 300
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: source)
        let request = req
        let kept = ModelCatalog.isDownloaded(quant) ? nil : file(of: quant)
        let table = await Task.detached(priority: .userInitiated) { () -> SettingsTable? in
            guard let (data, _) = try? await URLSession.engine.data(for: request), let table = Self.table(data) else { return nil }
            if let kept { try? data.write(to: kept) }
            return table
        }.value
        if let table, let base = table.automatic {
            speeds.keep(.init(fits: table.fits(base.context, base.kv), context_tokens: base.context, decode_tokens_per_second: table.automaticSpeed, streamed: table.experts > 0, unsupported: nil), of: quant)
        }
        return table
    }
}
