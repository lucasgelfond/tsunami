import Foundation

/// The decode speed Magnitude predicts on this phone for a model, one at a time: our own at
/// the first launch, any other with a tap on its clock, and never by itself. The engine reads
/// the model's header, on the phone or on Hugging Face, and plans it. It keeps that plan for
/// the model's loads, so a model worked out here loads without planning.
@MainActor
final class SpeedEstimates: ObservableObject {
    struct Estimate: Codable, Hashable {
        let fits: Bool
        let context_tokens: Int
        let decode_tokens_per_second: Double?
        let streamed: Bool
        let unsupported: String?
    }

    @Published private(set) var estimates: [String: Estimate] = [:]
    @Published private(set) var failed: Set<String> = []
    /// Asked for and not answered yet.
    @Published private(set) var running: Set<String> = []
    /// The architectures the engine runs: this list until the engine has said.
    private(set) var architectures: Set<String> = [
        "qwen35", "qwen35moe", "qwen4exp", "llama", "gemma4", "lfm2", "lfm2moe", "lfm3",
        "nemotron_h_moe", "muse-glimmer", "inkling2", "inkling2_loop", "deepseek41", "glm5-next",
    ]

    private let engine: EngineController
    private var waiting: [(variant: ModelVariant, commit: String?, urgent: Bool)] = []
    /// The plans of the other quants of the models on the phone.
    private(set) lazy var quants = QuantPlanner(engine: engine, speeds: self)
    var planner: String { UserDefaults.standard.string(forKey: Self.plannerKey) ?? "none" }
    private var workers = 0
    /// As many plans as the engine makes at once.
    private static let workerCount = 3
    private static let key = "tsunami_speed_estimates"
    private static let failedKey = "tsunami_failed_estimates"
    /// The planning code they came from: another one asks again, another app build does not.
    private static let plannerKey = "tsunami_estimates_planner"

    init(engine: EngineController) {
        self.engine = engine
        if let data = UserDefaults.standard.data(forKey: Self.key),
           let saved = try? JSONDecoder().decode([String: Estimate].self, from: data) {
            estimates = saved
        }
        failed = Set(UserDefaults.standard.stringArray(forKey: Self.failedKey) ?? [])
        engine.estimateOf = { [weak self] in self?.estimates[$0] }
        Task { await refreshArchitectures() }
    }

    /// Ask for the models' headers now, several at once: reading one takes seconds to
    /// minutes, and planning needs it.
    func fetchHeaders(of models: [ModelVariant]) {
        for model in models where estimates[model.id] == nil && headers[model.id] == nil && !ModelCatalog.isDownloaded(model) {
            headers[model.id] = Task {
                guard let source = try? await model.planningSource(), let body = try? JSONSerialization.data(withJSONObject: source) else { return false }
                var req = URLRequest(url: EngineController.baseURL.appendingPathComponent("api/model/header"))
                req.httpMethod = "POST"
                req.timeoutInterval = 300
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.httpBody = body
                let response = try? await URLSession.engine.data(for: req).1 as? HTTPURLResponse
                return response?.statusCode == 200
            }
        }
        if headersAsked == nil { headersAsked = Date() }
    }
    private var headers: [String: Task<Bool, Never>] = [:]
    private var headersAsked: Date?

    /// One model's estimate now, for the first launch; none if its header is not here within
    /// 15 s of asking, and then it is worked out later.
    func settle(_ variant: ModelVariant, urgent: Bool = false) async -> Estimate? {
        if let known = estimates[variant.id] { return known }
        if let header = headers[variant.id] {
            let left = 15 - Date().timeIntervalSince(headersAsked ?? Date())
            let here = await withTaskGroup(of: Bool.self) { group in
                group.addTask { await header.value }
                group.addTask {
                    try? await Task.sleep(for: .seconds(max(left, 0)))
                    return false
                }
                let first = await group.next() ?? false
                group.cancelAll()
                return first
            }
            guard here else { return nil }
        }
        request(variant, commit: nil, urgent: urgent)
        while running.contains(variant.id), !Task.isCancelled { try? await Task.sleep(for: .milliseconds(200)) }
        return estimates[variant.id]
    }

    /// For the first launch, which shows our models with their speeds: those not known yet.
    func workOut(_ models: [ModelVariant]) {
        for model in models where estimates[model.id] == nil && !failed.contains(model.id) { request(model, commit: nil) }
    }

    /// Whether the model's default is a profile whose speed is not known: its row shows that
    /// one, not the automatic setting's.
    private func lacksProfileSpeed(_ model: ModelVariant) -> Bool {
        engine.defaultProfile(of: model).map { engine.figures(of: $0, model: model).speed == nil } ?? false
    }

    private func refreshArchitectures() async {
        struct Answer: Decodable { let architectures: [String], planner: String? }
        for _ in 0..<20 {
            if let (data, _) = try? await URLSession.engine.data(from: EngineController.baseURL.appendingPathComponent("api/model/architectures")),
               let answer = try? JSONDecoder().decode(Answer.self, from: data) {
                architectures = Set(answer.architectures)
                if let planner = answer.planner, planner != UserDefaults.standard.string(forKey: Self.plannerKey) {
                    UserDefaults.standard.set(planner, forKey: Self.plannerKey)
                    UserDefaults.standard.removeObject(forKey: Self.key)
                    UserDefaults.standard.removeObject(forKey: Self.failedKey)
                    estimates = [:]
                    failed = []
                    quants.forgetTables()
                }
                return
            }
            try? await Task.sleep(for: .seconds(1))
        }
    }

    /// `urgent`: someone looks at a page that waits for it, so it goes before the others.
    func request(_ variant: ModelVariant, commit: String?, urgent: Bool = false) {
        guard running.insert(variant.id).inserted else {
            if urgent, let at = waiting.firstIndex(where: { $0.variant.id == variant.id }) {
                waiting.insert((variant, waiting.remove(at: at).commit, true), at: 0)
            }
            return
        }
        failed.remove(variant.id)
        waiting.insert((variant, commit, urgent), at: urgent ? 0 : waiting.count)
        if workers < Self.workerCount {
            workers += 1
            Task { await work() }
        }
    }

    private func work() async {
        defer { workers -= 1 }
        while !waiting.isEmpty {
            // Planning beside a load, a reply or its warm-up slows both and takes memory they
            // need, whoever asked for it.
            if engine.isStreaming || engine.isWarmingPrefix || engine.isPlanning || engine.isBenchmarking || engine.labBusy
                || engine.state == "loading" || !engine.inFront {
                try? await Task.sleep(for: .milliseconds(300))
                continue
            }
            // Headers arrive in any order: of the quants planned in the background, the nearest goes next.
            let ranks = waiting.map { $0.urgent ? -1 : quants.rank(of: $0.variant) }
            let (variant, commit, urgent) = waiting.remove(at: ranks.firstIndex(of: ranks.min()!)!)
            do {
                if lacksProfileSpeed(variant), let profile = engine.defaultProfile(of: variant) {
                    _ = await engine.plan(of: variant, context: profile.contextTokens, kv: KVPrecision(rawValue: profile.kvCodec) ?? .k8v4, weightCap: profile.weightCapBytes)
                }
                if estimates[variant.id] == nil { keep(try await estimate(variant, commit: commit, urgent: urgent), of: variant) }
            } catch {
                fputs("tsunami-swift: estimate of \(variant.id) failed: \(error.localizedDescription)\n", stderr)
                failed.insert(variant.id)
                // The engine's answer, not a lost connection: it stays the same until the
                // planning code changes, so later launches do not ask again by themselves.
                if (error as NSError).domain == "TsunamiEstimate" {
                    UserDefaults.standard.set(Array(Set((UserDefaults.standard.stringArray(forKey: Self.failedKey) ?? []) + [variant.id])), forKey: Self.failedKey)
                }
            }
            running.remove(variant.id)
        }
    }

    /// A quant's automatic setting, from an estimate or from the plans its profile page read.
    func keep(_ estimate: Estimate, of variant: ModelVariant) {
        guard estimates[variant.id] == nil else { return }
        estimates[variant.id] = estimate
        // A speed that is still unknown is asked for again next time.
        let known = estimates.filter { !$0.value.fits || $0.value.decode_tokens_per_second != nil }
        UserDefaults.standard.set(try? JSONEncoder().encode(known), forKey: Self.key)
    }

    private func estimate(_ variant: ModelVariant, commit: String?, urgent: Bool) async throws -> Estimate {
        var req = URLRequest(url: EngineController.baseURL.appendingPathComponent("api/model/estimate"))
        req.httpMethod = "POST"
        req.timeoutInterval = 300
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: try await variant.planningSource(commit: commit).merging(["urgent": urgent]) { $1 })
        let (data, response) = try await URLSession.engine.data(for: req)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw NSError(domain: "TsunamiEstimate", code: 1, userInfo: [
                NSLocalizedDescriptionKey: String(decoding: data.prefix(300), as: UTF8.self),
            ])
        }
        return try JSONDecoder().decode(Estimate.self, from: data)
    }
}
