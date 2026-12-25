import Foundation
import UIKit

struct ServerStatusResponse: Decodable {
    let state: String
    let model_id: String?
    let model_name: String?
    let stage: String?
    let progress: Double?
    let calibration_records: Int?
    let error: String?
    let context_tokens: Int?
    let drafting: String?
    let available_memory_bytes: UInt64?
    let phases: [LoadPhase]?
    let log: [String]?
    let load_seconds: Double?
    let plan: LoadPlanInfo?
    let plan_options: PlanOptionsPayload?
    let vision: Bool?
    let kv_codec: String?
    /// The profile asked for does not fit this phone; the automatic setting was loaded.
    let setting_refused: Bool?
    /// How many of the loaded setting's kernels have no stored tuning.
    let untuned: Int?
}

/// Every setting a load's plan considered, as the plan step sends it.
struct PlanOptionsPayload: Codable, Hashable {
    let choices: [PlanChoice]
    let options: [PlanChoice]
}

/// Magnitude's plan for a load, made before anything loads.
struct LoadPlanInfo: Decodable, Hashable {
    let fits: Bool
    let context_tokens: Int
    let requested_context_tokens: Int
    let budget_bytes: UInt64
    let required_bytes: UInt64
    let deficit_bytes: UInt64
    let weights_bytes: UInt64
    let context_bytes: UInt64
    let overhead_bytes: UInt64
    let resident_weight_bytes: UInt64
    let ssd_weight_bytes: UInt64
    let expert_slots: UInt64?
    let streamed: Bool
    let expert_share: Double?
    let decode_tokens_per_second: Double?
    let method: String
    let model_context_limit: Int?
    let kv_codec: String?
    let options: [PlanOptionInfo]?
}

/// Magnitude's assessment at one context size.
struct PlanOptionInfo: Decodable, Hashable, Identifiable {
    let context_tokens: Int
    let fits: Bool
    let required_bytes: UInt64
    let deficit_bytes: UInt64
    let context_bytes: UInt64
    let resident_weight_bytes: UInt64
    let expert_slots: UInt64?
    let expert_share: Double?
    let decode_tokens_per_second: Double?
    var id: Int { context_tokens }
}

/// One of the three settings the plan offers.
struct PlanChoice: Codable, Hashable, Identifiable {
    let key: String
    let context_tokens: Int
    let kv_codec: String
    let decode_tokens_per_second: Double?
    let expert_share: Double?
    let expert_slots: UInt64?
    let required_bytes: UInt64
    let context_bytes: UInt64
    let budget_bytes: UInt64
    let fits: Bool?
    let deficit_bytes: UInt64?
    let slot_bytes: UInt64?
    let fixed_bytes: UInt64?
    let weights_outside_bank_bytes: UInt64?
    let floor_slots: UInt64?
    let max_slots: UInt64?
    let experts_per_layer: UInt64?
    let decode_curve: [[Double]]?
    /// none | mtp | dflash2
    let drafter: String?
    var id: String { key }
    var drafterName: String { drafter?.isEmpty == false ? drafter! : "none" }

    /// Memory at `slots` expert slots (the slot-independent bytes plus the slots).
    func memory(slots: Int) -> UInt64 {
        guard let fixed = fixed_bytes, let per = slot_bytes, per > 0 else { return required_bytes }
        return fixed + UInt64(max(slots, 0)) * per
    }

    /// Decode speed at `slots`, interpolated along Magnitude's estimates.
    func decode(slots: Int) -> Double? {
        let curve = (decode_curve ?? []).compactMap { $0.count == 2 ? ($0[0], $0[1]) : nil }.sorted { $0.0 < $1.0 }
        guard let first = curve.first else { return decode_tokens_per_second }
        let x = Double(slots)
        if x <= first.0 { return first.1 }
        for (a, b) in zip(curve, curve.dropFirst()) where x <= b.0 {
            let f = (x - a.0) / max(b.0 - a.0, 1)
            return a.1 + f * (b.1 - a.1)
        }
        return curve.last?.1
    }

    var title: String {
        switch key {
        case "most-context": return "Most context"
        case "fastest": return "Fastest"
        default: return "Balanced"
        }
    }
    var precision: KVPrecision { KVPrecision(rawValue: kv_codec) ?? .k8v4 }
}

/// Magnitude's prefill estimate at the recommended setting: the whole prompt's
/// seconds split into the expert-independent part and the expert (routed) part.
struct PrefillEstimate: Codable, Hashable {
    let tokens_per_second: Double
    let non_routed_seconds: Double
    let routed_seconds: Double
    let prompt_tokens: UInt64
    let slots: UInt64

    /// Prefill at `slots` of `experts` per layer: the routed part scales with the
    /// experts a pass must still read from SSD.
    func tokensPerSecond(slots s: Int, experts: Int) -> Double {
        guard experts > 0 else { return tokens_per_second }
        let missAt = { (x: Double) in max(1 - x / Double(experts), 0.02) }
        let routed = routed_seconds * missAt(Double(s)) / missAt(Double(slots))
        return Double(prompt_tokens) / max(non_routed_seconds + routed, 1e-9)
    }
}

/// Prefill and decode speed measured on this phone for one setting.
struct MeasuredSpeed: Codable, Hashable {
    let prefillTokensPerSecond: Double
    let decodeTokensPerSecond: Double
    let promptTokens: Int
    let measuredAt: Date
}

/// KV cache precisions the engine offers (`--kv-codec`): bits for keys and for values,
/// chosen apart. 16-bit is one storage layout for both, so 16 on one side means both.
enum KVPrecision: String, CaseIterable, Identifiable {
    case k2v2 = "affine-k2v2", k2v4 = "affine-k2v4", k2v8 = "affine-k2v8"
    case k4v2 = "affine-k4v2", k4v4 = "affine-k4v4", k4v8 = "affine-k4v8"
    case k8v2 = "affine-k8v2", k8v4 = "affine-k8v4", k8v8 = "affine-k8v8"
    case dense = "dense"

    static let bitChoices = [2, 4, 8, 16]

    /// None for a pair the engine has no layout for: 16-bit on one side only.
    init?(key: Int, value: Int) {
        if key == 16, value == 16 { self = .dense } else { self.init(rawValue: "affine-k\(key)v\(value)") }
    }

    var id: String { rawValue }
    var keyBits: Int { self == .dense ? 16 : Int(String(rawValue.dropFirst(8).prefix(1))) ?? 8 }
    var valueBits: Int { self == .dense ? 16 : Int(String(rawValue.suffix(1))) ?? 4 }
    var title: String { "\(keyBits)-bit keys · \(valueBits)-bit values" }
    var short: String { self == .dense ? "FP16" : "K\(keyBits)V\(valueBits)" }
    var label: String { "\(keyBits) / \(valueBits) bit" }
}

/// One step of a model load as the engine reports it (`/api/model/status`).
struct LoadPhase: Identifiable, Decodable, Hashable {
    let key: String
    let title: String
    /// pending | running | done | cached | failed
    let state: String
    let detail: String
    let progress: Double?
    let seconds: Double
    let steps: [String]?
    var id: String { key }
}

/// Readable view of the engine's kernel cache (`/api/calibration/summary`).
struct CacheSummary: Decodable {
    struct Day: Decodable, Hashable { let day_unix: UInt64; let records: Int }
    struct TunedKernel: Decodable, Hashable { let entry: String; let shape: String; let disposition: String; let modified_unix: UInt64 }
    struct MachineFigure: Decodable, Hashable { let kind: String; let gb_per_s: Double }
    struct LoadRecord: Decodable, Hashable {
        let model_id: String
        let method: String
        let unix: UInt64
        let outcome: String
        let total_seconds: Double
        let phases: [LoadPhase]
        let records_before: Int
        let records_after: Int
    }
    let measurement_records: Int
    let measurement_days: [Day]
    let tuned_kernels: [TunedKernel]
    let machine_figures: [MachineFigure]
    let loads: [LoadRecord]
}

struct CalibrationRecordItem: Identifiable, Decodable {
    let id: String
    let modified_unix: UInt64
    let raw: String
}

struct CalibrationRecordsResponse: Decodable {
    let total_records: Int
    let cache_bytes: UInt64
    let records: [CalibrationRecordItem]
}

extension URLSession {
    /// For the engine's own server only: it answers no request without this launch's word.
    static var engine: URLSession { EngineSession.shared.current }
    /// Go on with fresh connections: kept ones may have died while the app was suspended.
    /// What is under way on the old ones still ends.
    static func renewEngine() { EngineSession.shared.renew() }
}

private final class EngineSession: @unchecked Sendable {
    static let shared = EngineSession()
    private let lock = NSLock()
    private var session = EngineSession.make()

    var current: URLSession { lock.withLock { session } }
    func renew() {
        let old = lock.withLock { () -> URLSession in
            defer { session = Self.make() }
            return session
        }
        old.finishTasksAndInvalidate()
    }
    private static func make() -> URLSession {
        let setup = URLSessionConfiguration.ephemeral
        setup.httpAdditionalHeaders = ["X-Tsunami": String(cString: tsunami_token())]
        return URLSession(configuration: setup)
    }
}

@MainActor
final class EngineController: ObservableObject {
    nonisolated static let port: UInt16 = DemoMode.enginePort ?? 18421
    /// Where the engine's server answers: the bridge says, as it takes another port where ours is taken.
    nonisolated static var baseURL: URL {
        let now = tsunami_port()
        return URL(string: "http://127.0.0.1:\(now == 0 ? port : now)")!
    }

    @Published var serverStarted = false
    @Published var state: String = "idle" // idle, loading, ready, losing, stuck, unreachable, error
    @Published var stage: String = ""
    @Published var loadProgress: Double? = nil
    @Published var calibrationRecordCount: Int = 0
    @Published var calibrationCacheBytes: UInt64 = 0
    @Published var calibrationRecords: [CalibrationRecordItem] = []
    @Published var loadedVariant: ModelVariant?
    @Published var draftingMethod: String = ""
    @Published var errorMessage: String?
    @Published var isWarmingPrefix = false
    @Published var isStreaming = false
    @Published var availableMemoryBytes: UInt64 = 0
    /// Off by default: the 0.75 GB drafter does not fit beside a 35B MoE in the
    /// iPhone app's memory with a useful expert cache.
    @Published var enableDFlash2: Bool = false
    /// Draft with the model's own MTP head when it has one instead of loading the
    /// separate DFlash2 drafter (~0.75 GB resident saved inside the ~6 GB app limit).
    /// Off for now: Magnitude cannot yet build Qwen4's 4-stream MTP head on Metal
    /// ("native head program … attention_project"), and a failed attempt does not
    /// return all of its memory before the plain retry.
    @Published var preferEmbeddedMTP: Bool = false
    @Published var preferANEDrafter: Bool = true
    @Published var aneDrafterNote: String = "Uses Core ML ANE when .mlmodelc drafter is present; Metal DFlash2 fallback"
    /// The largest context to serve; the plan serves the largest size up to this that fits.
    @Published var contextTokens: Int = UserDefaults.standard.object(forKey: "tsunami_context_tokens") as? Int ?? (1 << 20) {
        didSet { UserDefaults.standard.set(contextTokens, forKey: "tsunami_context_tokens") }
    }
    @Published var kvPrecision: KVPrecision = KVPrecision(rawValue: UserDefaults.standard.string(forKey: "tsunami_kv_codec") ?? "") ?? .k8v4 {
        didSet { UserDefaults.standard.set(kvPrecision.rawValue, forKey: "tsunami_kv_codec") }
    }
    @Published var isPlanning = false
    @Published var planError: String?
    @Published var choices: [PlanChoice] = []
    /// Every setting planned, largest context first.
    @Published var allOptions: [PlanChoice] = []
    @Published var plannedVariantID: String?
    @Published var prefillEstimate: PrefillEstimate?

    /// The last plan made for `variant` on this phone, if any (shown before re-planning).
    func restorePlan(for variant: ModelVariant) {
        guard plannedVariantID != variant.id else { return }
        let modelID = Self.modelFileID(variant)
        profiles = TsunamiStore.shared.profiles(modelFileID: modelID)
        guard let saved = TsunamiStore.shared.loadPlan(modelFileID: modelID) else {
            // Another model's plan must not show under this one.
            if plannedVariantID != nil {
                choices = []
                allOptions = []
                prefillEstimate = nil
                plannedVariantID = nil
            }
            return
        }
        choices = saved.choices
        allOptions = saved.options
        prefillEstimate = saved.prefill
        planIsStale = saved.stale
        plannedVariantID = variant.id
    }

    /// This model file's row in the store.
    static func modelFileID(_ variant: ModelVariant) -> Int64 {
        let url = ModelCatalog.localURL(for: variant.fileName)
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? nil
        return TsunamiStore.shared.localModelFileID(
            fileName: variant.fileName,
            sizeBytes: size,
            contextLimit: nil,
            hasMTPHead: variant.hasEmbeddedMTP
        )
    }

    private func persistPlan(_ variant: ModelVariant) {
        plans[variant.id] = allOptions
        TsunamiStore.shared.savePlan(
            modelFileID: Self.modelFileID(variant),
            options: allOptions,
            choices: choices,
            prefill: prefillEstimate,
            reserveBytes: 1536 << 20
        )
        planIsStale = false
    }

    // MARK: profiles

    @Published var profiles: [TsunamiStore.Profile] = []
    @Published var planIsStale = false
    /// The profile the next load uses (nil: the current context/KV/expert settings).
    @Published var activeProfileID: Int64?
    private var currentRunID: Int64?

    /// Save the current settings for `variant` as a named profile (default for its model).
    func saveProfile(name: String, variant: ModelVariant, makeDefault: Bool = true) {
        let modelID = Self.modelFileID(variant)
        let id = TsunamiStore.shared.saveProfile(
            name: name,
            modelFileID: modelID,
            kvCodec: kvPrecision.rawValue,
            contextTokens: contextTokens,
            expertSlots: expertSlots,
            weightCapBytes: weightCapBytes,
            drafter: enableDFlash2 ? "dflash2" : (preferEmbeddedMTP && variant.hasEmbeddedMTP ? "mtp" : "none"),
            makeDefault: makeDefault
        )
        activeProfileID = id
        profiles = TsunamiStore.shared.profiles(modelFileID: modelID)
    }

    /// Use a saved profile's settings for the next load.
    func use(_ profile: TsunamiStore.Profile) {
        contextTokens = profile.contextTokens
        kvPrecision = KVPrecision(rawValue: profile.kvCodec) ?? .k8v4
        expertSlots = profile.expertSlots
        weightCapBytes = profile.weightCapBytes
        enableDFlash2 = profile.drafter == "dflash2"
        activeProfileID = profile.id
    }

    /// Before a load: the model's default profile, if one is saved.
    private func applyDefaultProfile(_ variant: ModelVariant) {
        let saved = TsunamiStore.shared.profiles(modelFileID: Self.modelFileID(variant))
        profiles = saved
        if activeProfileID == nil, let preferred = saved.first(where: \.isDefault) {
            use(preferred)
        }
    }
    /// Set by Metal Lab while one of its probes or loops runs.
    @Published var labBusy = false

    /// Anything running that a second check would disturb (or be disturbed by):
    /// a load, a plan, a speed test, or a Metal Lab probe. Buttons that start
    /// another one are disabled while this is true.
    var isBusy: Bool { state == "loading" || isPlanning || isBenchmarking || labBusy }
    @Published var isBenchmarking = false
    @Published var measuredSpeeds: [String: MeasuredSpeed] = {
        guard let data = UserDefaults.standard.data(forKey: "tsunami_measured_speeds"),
              let decoded = try? JSONDecoder().decode([String: MeasuredSpeed].self, from: data) else { return [:] }
        return decoded
    }() {
        didSet {
            if let data = try? JSONEncoder().encode(measuredSpeeds) {
                UserDefaults.standard.set(data, forKey: "tsunami_measured_speeds")
            }
        }
    }

    static func speedKey(variant: String, context: Int, kv: String) -> String { "\(variant)|\(context)|\(kv)" }

    /// The measured speed for `choice` on `variant`, if a run at that setting was timed.
    func measured(_ variant: ModelVariant, _ choice: PlanChoice) -> MeasuredSpeed? {
        measuredSpeeds[Self.speedKey(variant: variant.id, context: choice.context_tokens, kv: choice.kv_codec)]
    }

    /// Experts per layer to hold in RAM (nil: as many as fit) and the weight cap that realizes it.
    @Published var expertSlots: Int? = nil
    @Published var weightCapBytes: UInt64? = nil

    // MARK: sweeps

    @Published var sweepProgress: (done: Int, total: Int)?
    @Published var sweepResults: [TsunamiStore.Run] = []
    private var currentSweepID: Int64?
    private var sweepTask: Task<Void, Never>?

    /// Load each setting in turn, time a generation, record it, and unload.
    func runSweep(variant: ModelVariant, options: [PlanChoice]) {
        guard !isBusy, !options.isEmpty else { return }
        let grid = options.map { "\($0.context_tokens)/\($0.kv_codec)/\($0.drafterName)" }.joined(separator: ",")
        guard let sweepID = TsunamiStore.shared.startSweep(name: "\(variant.quantLabel) × \(options.count)", gridJSON: grid) else { return }
        currentSweepID = sweepID
        sweepResults = []
        sweepProgress = (0, options.count)
        labBusy = true
        sweepTask = Task {
            defer {
                self.activeProfileID = nil
                self.currentSweepID = nil
                self.sweepProgress = nil
                self.labBusy = false
                TsunamiStore.shared.finishSweep(sweepID)
            }
            for (index, option) in options.enumerated() {
                if Task.isCancelled { break }
                if self.state == "ready" { self.unload(); try? await Task.sleep(for: .seconds(2)) }
                self.apply(option, slots: option.expert_slots.map(Int.init))
                // A sweep's settings, not the model's default profile, decide this load.
                self.activeProfileID = -1
                self.load(variant: variant)
                while self.state == "loading" {
                    try? await Task.sleep(for: .seconds(2))
                    if Task.isCancelled { return }
                }
                if self.state == "ready" {
                    let run = self.currentRunID
                    self.labBusy = false
                    self.benchmark()
                    self.labBusy = true
                    try? await Task.sleep(for: .seconds(1))
                    while self.isBenchmarking {
                        try? await Task.sleep(for: .seconds(2))
                        if Task.isCancelled { return }
                    }
                    if Task.isCancelled { return }
                    let quality = await self.qualityCheck(model: variant.id, context: option.context_tokens)
                    if let run, let quality {
                        let reference = TsunamiStore.shared.sweepReferenceReply(sweepID)
                        TsunamiStore.shared.recordQuality(
                            runID: run, needleHits: quality.hits, needleTotal: quality.total, reply: quality.reply,
                            agreement: reference.map { Self.agreement($0, quality.reply) })
                    }
                }
                self.sweepProgress = (index + 1, options.count)
                self.sweepResults = TsunamiStore.shared.sweepRuns(sweepID)
            }
            if self.state == "ready" { self.unload() }
        }
    }

    /// Sweep quality: a 6-digit code hidden at three depths of a ~2K-token prompt
    /// (found or not), and the greedy reply to a fixed prompt, which the sweep
    /// compares with its 16-bit KV run. Greedy and deterministic, so two settings
    /// differ only where their arithmetic does.
    func qualityCheck(model: String, context: Int) async -> (hits: Int, total: Int, reply: String)? {
        var generator = SeededGenerator(seed: 7)
        let words = "the river bends past old stone walls where merchants once traded salt and copper under a pale sky while children counted boats and the bells of the harbor rang twice".split(separator: " ")
        let fillerWords = min(1500, max(200, context / 4))
        var hits = 0
        let depths = [0.15, 0.5, 0.85]
        for depth in depths {
            let code = String(Int.random(in: 100_000...999_999, using: &generator))
            let at = Int(Double(fillerWords) * depth)
            let before = (0..<at).map { _ in String(words.randomElement(using: &generator)!) }.joined(separator: " ")
            let after = (at..<fillerWords).map { _ in String(words.randomElement(using: &generator)!) }.joined(separator: " ")
            let prompt = before + " The secret access code is \(code). " + after
                + "\n\nWhat is the secret access code mentioned above? Answer with only the 6-digit code."
            guard let reply = await complete(model: model, prompt: prompt, maxTokens: 200) else { return nil }
            if reply.contains(code) { hits += 1 }
        }
        guard let reply = await complete(model: model, prompt: "Explain how a refrigerator works in one detailed paragraph.", maxTokens: 96) else { return nil }
        return (hits, depths.count, reply)
    }

    /// One greedy, non-streamed completion: its reasoning and content joined.
    private func complete(model: String, prompt: String, maxTokens: Int) async -> String? {
        var req = URLRequest(url: Self.baseURL.appendingPathComponent("v1/chat/completions"))
        req.httpMethod = "POST"
        req.timeoutInterval = 900
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: [
            "model": model, "stream": false, "max_tokens": maxTokens, "temperature": 0,
            "enable_thinking": false, "chat_template_kwargs": ["enable_thinking": false],
            "messages": [["role": "user", "content": prompt]],
        ] as [String: Any])
        guard let (data, _) = try? await URLSession.engine.data(for: req),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let message = (obj["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any] else { return nil }
        return [(message["reasoning_content"] as? String) ?? "", (message["content"] as? String) ?? ""]
            .filter { !$0.isEmpty }.joined(separator: "\n")
    }

    /// The share of the reference reply a reply reproduces before first diverging.
    static func agreement(_ reference: String, _ reply: String) -> Double {
        let a = Array(reference), b = Array(reply)
        guard !a.isEmpty else { return b.isEmpty ? 1 : 0 }
        var n = 0
        while n < min(a.count, b.count), a[n] == b[n] { n += 1 }
        return Double(n) / Double(max(a.count, b.count))
    }

    func stopSweep() {
        sweepTask?.cancel()
    }

    // MARK: planning a model that is not on the phone

    struct RemotePlan {
        let file: String
        let sizeBytes: UInt64
        let headerBytes: Int
        let options: [PlanChoice]
        let choices: [PlanChoice]
    }
    @Published var remotePlan: RemotePlan?
    @Published var remotePlanning = false
    @Published var remotePlanError: String?

    /// Plan a GGUF from its link (e.g. a Hugging Face `resolve/main/…gguf` URL) by
    /// fetching only its header: no download, no load.
    func planRemote(url: String) {
        guard !isBusy, !remotePlanning, let target = URL(string: url.trimmingCharacters(in: .whitespaces)) else { return }
        remotePlanning = true
        remotePlanError = nil
        Task {
            defer { self.remotePlanning = false }
            do {
                var req = URLRequest(url: Self.baseURL.appendingPathComponent("api/model/remote"))
                req.httpMethod = "POST"
                req.timeoutInterval = 900
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.httpBody = try JSONSerialization.data(withJSONObject: ["url": target.absoluteString, "method": "plain"])
                let (data, resp) = try await URLSession.engine.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let body = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["error"] as? String
                    self.remotePlanError = body ?? "Planning failed (HTTP \(http.statusCode))"
                    return
                }
                struct Remote: Decodable {
                    let choices: [PlanChoice]; let options: [PlanChoice]
                    let file: String; let size_bytes: UInt64; let header_bytes: Int
                }
                let r = try JSONDecoder().decode(Remote.self, from: data)
                self.remotePlan = RemotePlan(file: r.file, sizeBytes: r.size_bytes, headerBytes: r.header_bytes, options: r.options, choices: r.choices)
            } catch {
                self.remotePlanError = error.localizedDescription
            }
        }
    }

    /// Use a plan choice for the next load.
    func apply(_ choice: PlanChoice, slots: Int? = nil) {
        contextTokens = choice.context_tokens
        kvPrecision = choice.precision
        if choice.drafter != nil {
            preferEmbeddedMTP = choice.drafterName == "mtp"
            enableDFlash2 = choice.drafterName == "dflash2"
        }
        if let slots, let fit = choice.expert_slots, slots < Int(fit),
           let outside = choice.weights_outside_bank_bytes, let per = choice.slot_bytes {
            expertSlots = slots
            weightCapBytes = outside + UInt64(slots) * per
        } else {
            expertSlots = nil
            weightCapBytes = nil
        }
    }

    private var planning: Task<Void, Never>?

    /// Plan every setting the profile editor offers, `first`'s precision before the rest,
    /// each shown and kept as it comes. Loads and replies go ahead of it.
    func planChoices(variant: ModelVariant, first: KVPrecision = .k8v4) {
        planning?.cancel()
        let known = plannedVariantID == variant.id && !planIsStale ? Set(allOptions.map(\.kv_codec)) : []
        let wanted = ([first] + KVPrecision.allCases.filter { $0 != first }).filter { !known.contains($0.rawValue) }
        planError = nil
        guard !wanted.isEmpty else { return }
        isPlanning = true
        planning = Task {
            defer { if !Task.isCancelled { self.isPlanning = false } }
            do {
                let source = try await variant.planningSource()
                for precision in wanted {
                    var req = URLRequest(url: Self.baseURL.appendingPathComponent("api/model/choices"))
                    req.httpMethod = "POST"
                    req.timeoutInterval = 1800
                    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    req.httpBody = try JSONSerialization.data(withJSONObject: [
                        "source": source, "method": "plain", "drafters": ["none"], "kv_codecs": [precision.rawValue],
                    ])
                    let (data, resp) = try await URLSession.engine.data(for: req)
                    guard !Task.isCancelled else { return }
                    guard (resp as? HTTPURLResponse)?.statusCode == 200 else {
                        // This precision cannot be planned for this model: it stays greyed out.
                        let reason = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["error"] as? String
                        fputs("tsunami-swift: no plan at \(precision.rawValue): \(reason ?? "")\n", stderr)
                        if precision == wanted.last, self.plannedVariantID != variant.id { self.planError = reason ?? "Planning failed." }
                        continue
                    }
                    struct Choices: Decodable { let options: [PlanChoice]; let prefill: PrefillEstimate? }
                    let decoded = try JSONDecoder().decode(Choices.self, from: data)
                    let kept = self.plannedVariantID == variant.id ? self.allOptions.filter { $0.kv_codec != precision.rawValue } : []
                    self.allOptions = kept + decoded.options
                    if let prefill = decoded.prefill { self.prefillEstimate = prefill }
                    self.plannedVariantID = variant.id
                    self.persistPlan(variant)
                }
            } catch {
                if !Task.isCancelled, self.plannedVariantID != variant.id { self.planError = error.localizedDescription }
            }
        }
    }

    /// The editor closed: what is planned is kept, the rest waits until it opens again.
    func stopPlanning() {
        planning?.cancel()
        planning = nil
        isPlanning = false
    }

    /// The engine's checked plan of exactly this setting, worked out now if it is new and
    /// kept for the loads that use it. None when it could not be made, or gave way to one
    /// asked for after it.
    func plan(of variant: ModelVariant, context: Int, kv: KVPrecision, weightCap: UInt64?, background: Bool = false) async -> LoadPlanInfo? {
        guard let source = try? await variant.planningSource() else { return nil }
        var payload: [String: Any] = ["source": source, "method": "plain", "context_tokens": context, "kv_codec": kv.rawValue, "background": background]
        if let weightCap { payload["weight_cap_bytes"] = weightCap }
        var req = URLRequest(url: Self.baseURL.appendingPathComponent("api/model/plan"))
        req.httpMethod = "POST"
        req.timeoutInterval = 1800
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
        guard let (data, _) = try? await URLSession.engine.data(for: req),
              let plan = try? JSONDecoder().decode(LoadPlanInfo.self, from: data) else { return nil }
        if let speed = plan.decode_tokens_per_second {
            plannedSpeeds["\(variant.id)|\(context)|\(kv.rawValue)|\(weightCap ?? 0)"] = PlannedSpeed(speed: speed, streamed: plan.streamed)
        }
        return plan
    }

    struct PlannedSpeed: Codable { let speed: Double, streamed: Bool }

    /// Profiles that do not fit this phone give way to the automatic default, and the rest
    /// have their plans ready. Once per build, behind loads and replies.
    func checkProfiles(of variant: ModelVariant) {
        let key = "tsunami_profiles_checked_\(variant.id)"
        guard UserDefaults.standard.string(forKey: key) != AppBuild.id else { return }
        Task {
            for profile in savedProfiles(of: variant) {
                guard let plan = await plan(
                    of: variant, context: profile.contextTokens, kv: KVPrecision(rawValue: profile.kvCodec) ?? .k8v4,
                    weightCap: profile.weightCapBytes, background: true) else { return }
                if !plan.fits { deleteProfile(profile) }
            }
            UserDefaults.standard.set(AppBuild.id, forKey: key)
        }
    }

    /// Time prefill (a ~500-token prompt) and decode (64 tokens) on the loaded model,
    /// and remember them for its setting.
    func benchmark() {
        guard state == "ready", let variant = loadedVariant, !isBusy else { return }
        isBenchmarking = true
        let context = loadPlan?.context_tokens ?? contextTokens
        let kv = kvPrecision.rawValue
        let prompt = String(repeating: "The quick brown fox jumps over the lazy dog near the riverbank at dawn. ", count: 34)
            + "Summarize that in one sentence."
        Task {
            defer { self.isBenchmarking = false }
            var req = URLRequest(url: Self.baseURL.appendingPathComponent("v1/chat/completions"))
            req.httpMethod = "POST"
            req.timeoutInterval = 600
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: [
                "model": variant.id, "stream": true, "max_tokens": 64, "enable_thinking": false,
                "stream_options": ["include_usage": true],
                "messages": [["role": "user", "content": prompt]],
            ] as [String: Any])
            guard let (bytes, _) = try? await URLSession.engine.bytes(for: req) else { return }
            let start = Date()
            var first: Date?
            var chunks = 0
            var promptTokens = 0
            var completionTokens = 0
            do {
                for try await line in bytes.lines {
                    guard line.hasPrefix("data: "), line != "data: [DONE]",
                          let obj = try? JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any] else { continue }
                    if let usage = obj["usage"] as? [String: Any] {
                        promptTokens = usage["prompt_tokens"] as? Int ?? promptTokens
                        completionTokens = usage["completion_tokens"] as? Int ?? completionTokens
                    }
                    if let delta = (obj["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any],
                       (delta["content"] as? String).map({ !$0.isEmpty }) == true || (delta["reasoning_content"] as? String).map({ !$0.isEmpty }) == true {
                        if first == nil { first = Date() }
                        chunks += 1
                    }
                }
            } catch { return }
            guard let first else { return }
            let end = Date()
            let ttft = first.timeIntervalSince(start)
            let decoded = max(completionTokens, chunks) - 1
            let prompt = promptTokens > 0 ? promptTokens : 520
            let speed = MeasuredSpeed(
                prefillTokensPerSecond: Double(prompt) / max(ttft, 0.001),
                decodeTokensPerSecond: Double(max(decoded, 1)) / max(end.timeIntervalSince(first), 0.001),
                promptTokens: prompt,
                measuredAt: Date()
            )
            self.measuredSpeeds[Self.speedKey(variant: variant.id, context: context, kv: kv)] = speed
            if let run = self.currentRunID {
                TsunamiStore.shared.recordSpeed(
                    runID: run,
                    ttftMs: ttft * 1000,
                    prefillTPS: speed.prefillTokensPerSecond,
                    decodeTPS: speed.decodeTokensPerSecond,
                    promptTokens: prompt,
                    outputTokens: max(decoded, 1)
                )
            }
        }
    }
    @Published var phases: [LoadPhase] = []
    @Published var engineLog: [String] = []
    @Published var loadSeconds: Double?
    @Published var loadPlan: LoadPlanInfo?
    /// When each phase was first seen running, back-dated by the seconds the engine
    /// reported then, so the view can tick a smooth local clock instead of jumping
    /// with every status poll.
    @Published var phaseStarted: [String: Date] = [:]
    @Published var loadStarted: Date?
    @Published var cacheSummary: CacheSummary?

    private let aneDrafter = ANEDrafter()

    /// Bumped when a model's profiles change, so views read them again.
    @Published var profilesRevision = 0
    /// What saved profiles should decode at, from their plans.
    @Published var plannedSpeeds: [String: PlannedSpeed] = UserDefaults.standard.data(forKey: "tsunami_planned_speeds")
        .flatMap { try? JSONDecoder().decode([String: PlannedSpeed].self, from: $0) } ?? [:] {
        didSet { UserDefaults.standard.set(try? JSONEncoder().encode(plannedSpeeds), forKey: "tsunami_planned_speeds") }
    }
    /// The planner's figures for a model, once worked out (`SpeedEstimates`).
    var estimateOf: ((String) -> SpeedEstimates.Estimate?)?
    /// The app is in front, where iOS lets it use the GPU.
    var inFront = true {
        didSet {
            // Before anything else asks it something: iOS may have taken the engine's socket away.
            if inFront, !oldValue { _ = reachingNow() }
            // iOS stops GPU work of an app that is not in front: a load tuning kernels ends in an
            // error then, and goes on from the units it stored once the app is back.
            if !inFront, oldValue, let id = tuningVariantID { tuneInterrupted = id }
            if inFront, !oldValue { resumeInterruptedTuning() }
        }
    }

    private var reaching: Task<Bool, Never>?

    /// Whether the engine's server answers, making it listen again where it does not. It says
    /// nothing of the model, which stays as it is. Gives up after a few seconds.
    @discardableResult
    func reach() async -> Bool { await reachingNow().value }

    /// The one check under way, begun now where there is none. Status and replies wait for it.
    private func reachingNow() -> Task<Bool, Never> {
        if let reaching { return reaching }
        let task = Task {
            defer { self.reaching = nil }
            return await self.connect()
        }
        reaching = task
        return task
    }

    private func connect() async -> Bool {
        guard serverStarted else { return false }
        URLSession.renewEngine()
        for attempt in 1...20 {
            var request = URLRequest(url: Self.baseURL.appendingPathComponent("api/model/status"))
            request.timeoutInterval = 0.5
            do {
                _ = try await URLSession.engine.data(for: request)
                fputs("tsunami-swift: the engine answers \(attempt > 1 ? "again (try \(attempt))" : "at once") on port \(tsunami_port())\n", stderr)
                return true
            } catch {
                // Refused at once, or silent: a busy engine may only be slow, so that counts later.
                // With no port it is being bound already.
                let refused = (error as? URLError)?.code != .timedOut
                if tsunami_port() != 0, refused ? attempt % 6 == 1 : attempt % 4 == 0 {
                    fputs("tsunami-swift: the engine does not answer (\(error.localizedDescription)); listening again\n", stderr)
                    tsunami_listen_again()
                    URLSession.renewEngine()
                }
            }
            try? await Task.sleep(for: .milliseconds(attempt < 5 ? 50 : 250))
        }
        fputs("tsunami-swift: the engine can't be reached\n", stderr)
        if ["ready", "loading", "losing"].contains(state) { state = "unreachable" }
        return false
    }
    private var plans: [String: [PlanChoice]] = [:]

    /// Every setting planned for `variant` on this phone, from the store.
    func savedPlan(of variant: ModelVariant) -> [PlanChoice]? {
        if let known = plans[variant.id] { return known }
        let saved = TsunamiStore.shared.loadPlan(modelFileID: Self.modelFileID(variant))?.options
        if let saved { plans[variant.id] = saved }
        return saved
    }

    /// The loaded model takes pictures themselves, not only the text in them.
    @Published private(set) var holdsProjector = false
    /// The context, in tokens, of the setting that is loaded: the engine's own account, while a model is ready.
    @Published private(set) var loadedContext: Int?
    /// The chat's model can be given pictures: loaded with its projector, or able to be.
    var seesPictures: Bool {
        holdsProjector || (chatModel.map { ModelCatalog.hasVision($0) && !blind.contains($0.id) } ?? false)
    }
    /// Models that did not load with their projector on this run of the app.
    private var blind: Set<String> = []

    // MARK: the chat's model

    private static let selectedKey = "tsunami_selected_model"
    /// The model to have in memory: what a lost one, or a return to the app, brings back.
    /// Kept across launches; none where it is no longer on the phone.
    var wantedModel: ModelVariant? {
        get { ModelCatalog.variants.first { $0.id == wantedID && ModelCatalog.isDownloaded($0) } }
        set {
            wantedID = newValue?.id
            UserDefaults.standard.set(wantedID, forKey: Self.selectedKey)
        }
    }
    /// Held here too: a launch argument, as the tests give, hides what is stored after it.
    private var wantedID = UserDefaults.standard.string(forKey: selectedKey)
    /// The model a switch is under way to: the choice counts from the tap, while the one
    /// before is still being let go.
    @Published var switchingTo: ModelVariant?

    /// The model the chat uses: the one being switched to, else the loaded one, else the last
    /// one used that is still on the phone, else any that is.
    var chatModel: ModelVariant? {
        if let switchingTo { return switchingTo }
        if let loadedVariant { return loadedVariant }
        return wantedModel ?? ModelCatalog.variants.first(where: ModelCatalog.isDownloaded)
    }

    /// Whether `variant` is in memory, or on its way there. The app may still count one as its
    /// model that is not: the engine is stuck, can't be reached, or let go of it.
    func holds(_ variant: ModelVariant) -> Bool {
        loadedVariant?.id == variant.id && ["ready", "loading", "losing"].contains(state)
    }

    /// Whether `variant` was picked or asked for and is not ready yet.
    func isBringing(_ variant: ModelVariant) -> Bool {
        switchingTo?.id == variant.id || loadedVariant?.id == variant.id && state == "loading"
    }

    /// Load `variant` for the chat with nothing to choose: its saved default profile if
    /// it has one, else the setting the engine picks for this phone.
    func loadForChat(_ variant: ModelVariant, seeing: Bool = false) {
        // A page that is open has the memory (launch, recovery and checks of the model's state wait for its close).
        guard !ArtifactSession.shared.holding() else { return }
        wantedModel = variant
        activeProfileID = nil
        // The projector's load comes after one that has loaded: no tuning of its own.
        load(variant: variant, tuneKernels: !seeing && needsFirstTuning(variant), forChat: true, seeing: seeing)
    }

    /// The chat's model once it can answer, loading it first if it is not in memory.
    /// `seeing`: the message has pictures. Text is answered without the projector, whose
    /// memory holds experts instead; the first picture loads the model again with it.
    func readyForChat(seeing: Bool = false) async throws -> ModelVariant {
        if let reaching { _ = await reaching.value }
        if state == "unreachable" {
            guard await reach() else { throw ChatModelError.failed(Self.unreachableMessage) }
            await pollStatus()
        }
        if seeing, let variant = chatModel, ModelCatalog.hasVision(variant), !holdsProjector, !blind.contains(variant.id) {
            while state == "loading" { try await Task.sleep(for: .milliseconds(200)) }
            if !holdsProjector {
                loadForChat(variant, seeing: true)
                while state == "loading" { try await Task.sleep(for: .milliseconds(200)) }
                // No room for both: answer from the text in the pictures.
                if state == "error" { blind.insert(variant.id) }
            }
        }
        // The engine lets go of a model whose GPU was lost, or says that it can't.
        while state == "losing" { try await Task.sleep(for: .milliseconds(200)) }
        if state == "stuck" { throw ChatModelError.failed(Self.stuckMessage) }
        if state != "ready", state != "loading" {
            guard let variant = chatModel else { throw ChatModelError.none }
            loadForChat(variant)
        }
        while state == "loading" { try await Task.sleep(for: .milliseconds(200)) }
        guard state == "ready", let variant = loadedVariant else {
            throw ChatModelError.failed(loadFailure ?? "The model couldn’t be loaded.")
        }
        return variant
    }

    static let unreachableMessage = "Tsunami can’t reach its engine."
    private static let stuckMessage = "The model stopped and its memory can't be freed. Close Tsunami in the app switcher and open it again."

    enum ChatModelError: LocalizedError {
        case none, failed(String)
        var errorDescription: String? {
            switch self {
            case .none: return "Choose a model first."
            case .failed(let reason): return reason
            }
        }
    }

    /// The last load's failure in a sentence; the engine's own text stays in the log.
    var loadFailure: String? {
        if state == "stuck" { return Self.stuckMessage }
        if state == "unreachable" { return Self.unreachableMessage }
        guard state == "error" else { return nil }
        let name = loadedVariant?.shortTitle ?? "The model"
        if errorMessage?.localizedCaseInsensitiveContains("memory") == true {
            return "\(name) needs more memory than this iPhone can give it. Try a smaller quant."
        }
        return "\(name) couldn’t be loaded. \((errorMessage ?? "").prefix(140))"
    }

    /// Decode speed of the latest long enough reply per model, as measured in chat.
    @Published private(set) var chatSpeeds: [String: Double] =
        UserDefaults.standard.dictionary(forKey: "tsunami_chat_speeds") as? [String: Double] ?? [:]

    /// Measured over predicted speed on this phone, for models read from the SSD as they
    /// answer ("streamed") and models held in memory ("resident"). Magnitude's costs are
    /// the hardware's; what iOS adds shows only in real replies, and it scales the
    /// estimates of models not tried yet.
    @Published private(set) var speedCorrection: [String: Double] =
        UserDefaults.standard.dictionary(forKey: "tsunami_speed_correction") as? [String: Double] ?? [:]

    func corrected(_ predicted: Double, streamed: Bool) -> Double {
        predicted * (speedCorrection[streamed ? "streamed" : "resident"] ?? 1)
    }

    func recordChatSpeed(_ variantID: String, tokensPerSecond: Double) {
        let profile = activeProfileID.flatMap { id in loadedVariant.flatMap { savedProfiles(of: $0).first { $0.id == id } } }
        chatSpeeds[Self.speedKey(variantID, profile: profile?.name)] = tokensPerSecond
        UserDefaults.standard.set(chatSpeeds, forKey: "tsunami_chat_speeds")
        guard loadedVariant?.id == variantID, let plan = loadPlan, let predicted = plan.decode_tokens_per_second, predicted > 0 else { return }
        speedCorrection[plan.streamed ? "streamed" : "resident"] = min(max(tokensPerSecond / predicted, 0.05), 2)
        UserDefaults.standard.set(speedCorrection, forKey: "tsunami_speed_correction")
    }

    /// Set from asking for a load until the engine has taken it. Status read in between
    /// is the previous model's and is ignored.
    private var loadRequested = false
    /// When the engine lost its model, lately.
    private var losses: [Date] = []

    var onModelReady: ((ModelVariant, Int) -> Void)?
    /// Switches the chat to another model.
    var useForChat: ((ModelVariant) -> Void)?

    private var pollTimer: Timer?

    func bootServer() {
        guard !serverStarted else { return }
        let fm = FileManager.default
        // Store one-time hardware calibration in Application Support (excluded from iCloud backup)
        // so iOS never purges it across reboots or low-storage sweeps.
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        var persistentCache = appSupport.appendingPathComponent("TsunamiCache", isDirectory: true)
        let legacyCache = fm.urls(for: .cachesDirectory, in: .userDomainMask)
            .first!.appendingPathComponent("TsunamiCache", isDirectory: true)

        try? fm.createDirectory(at: appSupport, withIntermediateDirectories: true)
        if !fm.fileExists(atPath: persistentCache.path), fm.fileExists(atPath: legacyCache.path) {
            try? fm.moveItem(at: legacyCache, to: persistentCache)
        }
        try? fm.createDirectory(at: persistentCache, withIntermediateDirectories: true)
        var resVals = URLResourceValues()
        resVals.isExcludedFromBackup = true
        try? persistentCache.setResourceValues(resVals)

        let cacheDir = DemoMode.engineCacheDirectory?.path ?? persistentCache.path

        // The GPU programs the engine compiles are kept beside the measurements, not in Library/Caches (iOS empties that when
        // the phone is short of space), and start from the programs shipped in the app for this chip and OS, if it has them.
        let caches = fm.urls(for: .cachesDirectory, in: .userDomainMask).first!
        let seeded = ProgramSeed.prepare(support: appSupport, caches: caches, seed: Bundle.main.url(forResource: "ProgramSeed", withExtension: nil), fm: fm)
        setenv("XDG_CACHE_HOME", ProgramSeed.cacheHome(in: appSupport).path, 1)
        fputs("tsunami-swift: program store \(seeded)\n", stderr)

        let rc = cacheDir.withCString { tsunami_start_server(Self.port, $0) }
        serverStarted = (rc == 0)
        fputs("tsunami-swift: tsunami_start_server rc=\(rc) cache=\(cacheDir)\n", stderr)
        refreshMemory()
        startPolling()
        // Heat and Low Power Mode slow a reply more than anything the app does: the log says when.
        let note = {
            let info = ProcessInfo.processInfo
            let heat = ["nominal", "fair", "serious", "critical"][min(max(info.thermalState.rawValue, 0), 3)]
            let phone = UIDevice.current
            phone.isBatteryMonitoringEnabled = true
            let power = phone.batteryState == .unplugged ? "on battery" : phone.batteryState == .unknown ? "unknown" : "charging"
            fputs("tsunami-swift: heat \(heat)\(info.isLowPowerModeEnabled ? ", low power mode" : "")\n", stderr)
            fputs("tsunami-swift: battery \(Int((phone.batteryLevel * 100).rounded()))% \(power)\n", stderr)
        }
        note()
        for name in [ProcessInfo.thermalStateDidChangeNotification, .NSProcessInfoPowerStateDidChange] {
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { _ in note() }
        }
        Task { await refreshCalibrationRecords() }
    }

    /// To the nearest 64 MB: it moves by a few pages at every look.
    func refreshMemory() {
        let step: UInt64 = 64 << 20
        let now = tsunami_available_memory_bytes() / step * step
        if availableMemoryBytes != now { availableMemoryBytes = now }
    }

    func refreshCalibrationRecords() async {
        guard serverStarted else { return }
        do {
            let (data, resp) = try await URLSession.engine.data(
                from: Self.baseURL.appendingPathComponent("api/calibration/records")
            )
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
            let decoded = try JSONDecoder().decode(CalibrationRecordsResponse.self, from: data)
            self.calibrationRecordCount = decoded.total_records
            self.calibrationCacheBytes = decoded.cache_bytes
            self.calibrationRecords = decoded.records
        } catch {
            // Server still starting
        }
        await refreshCacheSummary()
    }

    func refreshCacheSummary() async {
        guard serverStarted else { return }
        guard let (data, resp) = try? await URLSession.engine.data(
            from: Self.baseURL.appendingPathComponent("api/calibration/summary")
        ), (resp as? HTTPURLResponse)?.statusCode == 200 else { return }
        if let decoded = try? JSONDecoder().decode(CacheSummary.self, from: data) {
            cacheSummary = decoded
        }
    }

    /// Load `variant` at exactly this setting with the one-time kernel tuning switched on
    /// (about a minute, then stored).
    func tuneKernels(variant: ModelVariant, context: Int, kv: KVPrecision, weightCap: UInt64?) {
        activeProfileID = nil
        tuning = (context, kv, weightCap)
        load(variant: variant, tuneKernels: true)
        tuning = nil
    }
    /// The setting the load being started tunes, in place of the model's default.
    private var tuning: (context: Int, kv: KVPrecision, weightCap: UInt64?)?

    /// The model whose load is tuning kernels; marked tuned in the store when it is ready.
    private var tuningVariantID: String?
    /// The model whose tuning load the app left the foreground in.
    private var tuneInterrupted: String?
    /// Tuning loads of this run by model: after `KernelTuning.maxAttempts` without all kernels tuned
    /// the model loads at canonical defaults, and the profile's Tune button is left to ask again.
    private var tuningAttempts: [String: Int] = [:]
    /// A load of this model is tuning its kernels for the first time.
    @Published private(set) var tuningFirstTime = false

    /// Whether the next load of `variant` for the chat tunes its kernels first: once per model and
    /// phone (`KernelTuning`). The chat's own load is that tuning load, at the setting the loads
    /// after it have, so what it stores is what they find.
    func needsFirstTuning(_ variant: ModelVariant) -> Bool {
        KernelTuning.tunesOnLoad(inFront: inFront, tuned: kernelsTuned(variant), attempts: tuningAttempts[variant.id, default: 0])
    }

    private func resumeInterruptedTuning() {
        guard let id = tuneInterrupted else { return }
        tuneInterrupted = nil
        guard ["error", "idle"].contains(state), let variant = ModelCatalog.variants.first(where: { $0.id == id }),
              wantedModel?.id == id || chatModel?.id == id else { return }
        fputs("tsunami-swift: tuning of \(id) stopped in the background; going on\n", stderr)
        loadForChat(variant)
    }
    /// Bumped when a model's kernels are marked tuned, so views re-read the store.
    @Published var tunedRevision = 0

    /// Whether every kernel of `variant` at this setting has stored tuning, as the latest load
    /// of it found. Its attention kernels depend on the context and the KV precision.
    func isTuned(_ variant: ModelVariant, context: Int, kv: KVPrecision) -> Bool {
        (UserDefaults.standard.dictionary(forKey: Self.tuningKey(variant)) as? [String: Int])?["\(context)|\(kv.rawValue)"] == 0
    }
    private static func tuningKey(_ variant: ModelVariant) -> String { "tsunami_untuned_\(variant.fileName)" }

    /// Whether this phone has tuned `variant`'s GPU kernels (stored once per device and model).
    /// Loads from before the store kept this count when their tune phase found tuning stored.
    func kernelsTuned(_ variant: ModelVariant) -> Bool {
        let fileID = Self.modelFileID(variant)
        if TsunamiStore.shared.kernelsTunedAt(modelFileID: fileID) != nil { return true }
        let stored = cacheSummary?.loads.contains { load in
            load.model_id == variant.id && load.outcome == "ready"
                && load.phases.contains { $0.key == "tune" && $0.detail.contains("tuning already stored") }
        } ?? false
        if stored { TsunamiStore.shared.markKernelsTuned(modelFileID: fileID) }
        return stored
    }

    /// Development builds: TSUNAMI_LOAD=65536:affine-k8v4 loads every model that way.
    private static let launchSetting: (context: Int, kv: KVPrecision)? = {
        let parts = (LaunchSwitches.environment["TSUNAMI_LOAD"] ?? "").split(separator: ":")
        guard parts.count == 2, let context = Int(parts[0]), let kv = KVPrecision(rawValue: String(parts[1])) else { return nil }
        return (context, kv)
    }()

    func load(variant: ModelVariant, tuneKernels: Bool = false, forChat: Bool = false, seeing: Bool = false) {
        guard ModelCatalog.isDownloaded(variant) else {
            errorMessage = "Download \(variant.title) first."
            return
        }
        // Kernel tuning takes minutes: the first load of a model after its download asks for it
        // (`loadForChat`), and the profile's Tune button after a setting changed.
        tuningVariantID = tuneKernels ? variant.id : nil
        tuningFirstTime = tuneKernels && !kernelsTuned(variant)
        if tuneKernels { tuningAttempts[variant.id, default: 0] += 1 }
        fputs("tsunami-swift: load \(variant.id) tune_kernels=\(tuneKernels ? "on" : "off")\(tuningFirstTime ? " (first time)" : "")\n", stderr)
        errorMessage = nil
        state = "loading"
        stage = "Reading model & planning memory…"
        loadProgress = nil
        phases = []
        phaseStarted = [:]
        loadStarted = Date()
        loadedVariant = variant
        ModelDeaths.began()
        if let tuning {
            (contextTokens, kvPrecision, weightCapBytes) = (tuning.context, tuning.kv, tuning.weightCap)
        } else if let set = Self.launchSetting {
            (contextTokens, kvPrecision, weightCapBytes) = (set.context, set.kv, nil)
        } else {
            applyDefaultProfile(variant)
        }
        let engineChooses = forChat && activeProfileID == nil && Self.launchSetting == nil
        currentRunID = nil
        loadRequested = true
        UIApplication.shared.isIdleTimerDisabled = true

        let modelPath = ModelCatalog.localURL(for: variant.fileName).path
        if preferANEDrafter {
            switch aneDrafter.prepare(for: variant) {
            case .ready(let note), .unavailable(let note):
                aneDrafterNote = note
            }
        }
        let useEmbeddedMTP = preferEmbeddedMTP && variant.hasEmbeddedMTP && !engineChooses
        var draftPath: String? = nil
        if !engineChooses, !useEmbeddedMTP, enableDFlash2, let draft = variant.draft, ModelCatalog.isDraftDownloaded(draft) {
            draftPath = ModelCatalog.localURL(for: draft.fileName).path
        }

        var payload: [String: Any] = [
            "model_id": variant.id,
            "model_name": "\(variant.title) (\(variant.quantLabel))",
            "model_path": modelPath,
            "context_tokens": contextTokens,
            "kv_codec": kvPrecision.rawValue,
            "lookahead": true,
            "method": useEmbeddedMTP ? "mtp" : (enableDFlash2 && !engineChooses ? "auto" : "plain"),
            "tune_kernels": tuneKernels,
            // The engine then picks the context and KV precision and ignores those above.
            "auto": engineChooses,
        ]
        if let draftPath {
            payload["draft_path"] = draftPath
        }
        if seeing, let projector = variant.projector {
            payload["projector_path"] = ModelCatalog.localURL(for: projector.fileName).path
        }
        if let weightCapBytes, !engineChooses {
            payload["weight_cap_bytes"] = weightCapBytes
        }

        let asked = loadStarted
        Task {
            // A load asked for after this one has its own answer and its own state.
            defer { if asked == self.loadStarted { self.loadRequested = false } }
            do {
                var req = URLRequest(url: Self.baseURL.appendingPathComponent("api/model/load"))
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.httpBody = try JSONSerialization.data(withJSONObject: payload, options: .sortedKeys)
                var (data, resp) = try await self.sendOnceListening(req)
                for _ in 0..<3 where (resp as? HTTPURLResponse)?.statusCode == 409 {
                    // The engine is loading already. If it is this very load, that one will do;
                    // any other gives way, as it would answer in this model's place.
                    guard asked == self.loadStarted else { return }
                    if self.loadTaken == req.httpBody, await self.engineModel() == variant.id { return }
                    fputs("tsunami-swift: another load is under way: it gives way to \(variant.id)\n", stderr)
                    var stop = URLRequest(url: Self.baseURL.appendingPathComponent("api/model/unload"))
                    stop.httpMethod = "POST"
                    stop.timeoutInterval = 120
                    _ = try await self.sendOnceListening(stop)
                    guard asked == self.loadStarted else { return }
                    (data, resp) = try await self.sendOnceListening(req)
                }
                if (resp as? HTTPURLResponse)?.statusCode == 200 { self.loadTaken = req.httpBody }
                guard asked == self.loadStarted else { return }
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let body = String(data: data, encoding: .utf8) ?? "Load error"
                    fputs("tsunami-swift: load HTTP \(http.statusCode): \(body)\n", stderr)
                    self.state = "error"
                    self.errorMessage = body
                    self.loadProgress = nil
                }
            } catch {
                fputs("tsunami-swift: load request failed: \(error)\n", stderr)
                guard asked == self.loadStarted else { return }
                self.state = "error"
                self.errorMessage = error.localizedDescription
                self.loadProgress = nil
            }
        }
    }

    /// What the engine was asked to load when it last took a load from here.
    private var loadTaken: Data?
    /// The model the engine has, or is loading, as it says itself.
    private func engineModel() async -> String? {
        guard let (data, _) = try? await URLSession.engine.data(from: Self.baseURL.appendingPathComponent("api/model/status")) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["model_id"] as? String
    }

    /// Send `req`, waiting a few seconds for the in-process server if it is still starting, or
    /// must listen again.
    private func sendOnceListening(_ req: URLRequest) async throws -> (Data, URLResponse) {
        var req = req
        for _ in 0..<2 {
            do {
                return try await URLSession.engine.data(for: req)
            } catch let error as URLError where error.code == .cannotConnectToHost {
                await reach()
                // It may answer on another port from now on.
                if let path = req.url?.path { req.url = Self.baseURL.appendingPathComponent(path) }
            }
        }
        return try await URLSession.engine.data(for: req)
    }

    private var unloading = false

    /// Let go of the model, loaded or still loading. The task ends once its memory is free:
    /// true, or false where the engine could not, and then `state` is "stuck" and
    /// `loadFailure` says what to do.
    @discardableResult
    func unload() -> Task<Bool, Never> {
        unloading = true
        let loadAtStart = loadStarted, began = Date()
        return Task {
            defer { self.unloading = false }
            var req = URLRequest(url: Self.baseURL.appendingPathComponent("api/model/unload"))
            req.httpMethod = "POST"
            // A load under way ends first, and the engine says itself when it gives up.
            req.timeoutInterval = 120
            let gone: Bool
            do {
                gone = (try await self.sendOnceListening(req).1 as? HTTPURLResponse)?.statusCode == 200
            } catch let error as URLError where error.code != .timedOut {
                // It was never asked, so it holds what it held.
                fputs("tsunami-swift: unload could not reach the engine: \(error.localizedDescription)\n", stderr)
                self.state = "unreachable"
                return false
            } catch { gone = false }
            fputs("tsunami-swift: unload \(gone ? "done" : "failed") after \(Int(Date().timeIntervalSince(began))) s\n", stderr)
            // A load asked for while this was out (the app came back and loaded the model it wants)
            // has its own state: this answer is about the model before it.
            if gone, self.loadStarted != loadAtStart { return true }
            self.state = gone ? "idle" : "stuck"
            self.stage = ""
            self.loadProgress = nil
            self.loadedVariant = nil
            self.draftingMethod = ""
            self.isWarmingPrefix = false
            self.refreshMemory()
            UIApplication.shared.isIdleTimerDisabled = false
            return gone
        }
    }

    private func startPolling() {
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] _ in
            Task { @MainActor in
                await self?.pollStatus()
            }
        }
    }

    func pollStatus() async {
        refreshMemory()
        guard serverStarted, !loadRequested else { return }
        if let reaching, await !reaching.value { return }
        let asked = loadStarted
        do {
            let (data, resp) = try await URLSession.engine.data(
                from: Self.baseURL.appendingPathComponent("api/model/status")
            )
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
            // A load asked for while this was in flight makes it out of date.
            guard !loadRequested, asked == loadStarted else { return }
            let status = try JSONDecoder().decode(ServerStatusResponse.self, from: data)
            // A published value redraws every view that watches the engine, so only
            // changes are published.
            func publish<T: Equatable>(_ path: ReferenceWritableKeyPath<EngineController, T>, _ value: T) {
                if self[keyPath: path] != value { self[keyPath: path] = value }
            }
            let prevState = self.state
            publish(\.state, status.state)
            if ["ready", "losing", "unreachable"].contains(prevState), status.state == "idle", !self.unloading {
                // The engine lost its model, which no one asked for: load it again.
                self.loadedVariant = nil
                let recent = self.losses.filter { Date().timeIntervalSince($0) < 300 }
                self.losses = recent + [Date()]
                fputs("tsunami-swift: the model was lost (\(recent.count + 1) in 5 minutes)\n", stderr)
                if self.inFront, recent.count < 3, let variant = self.wantedModel ?? self.chatModel { self.loadForChat(variant) }
            }
            // Keep the screen awake while the engine loads (also loads started
            // over the local API, which bypass `load`), and while a model is
            // loaded on a plugged-in phone: iOS suspends a locked app and the
            // engine with it.
            UIDevice.current.isBatteryMonitoringEnabled = true
            let plugged = [.charging, .full].contains(UIDevice.current.batteryState)
            let awake = status.state == "loading" || (status.state == "ready" && plugged) || isStreaming
            if awake != UIApplication.shared.isIdleTimerDisabled {
                UIApplication.shared.isIdleTimerDisabled = awake
            }
            publish(\.stage, KernelTuning.status(tuningFirstTime: tuningFirstTime, loading: status.state == "loading", engine: status.stage))
            publish(\.loadProgress, status.progress)
            if let cal = status.calibration_records { publish(\.calibrationRecordCount, cal) }
            publish(\.draftingMethod, status.drafting ?? "")
            publish(\.holdsProjector, status.state == "ready" && status.vision == true)
            publish(\.loadedContext, status.state == "ready" ? status.context_tokens : nil)
            if let phases = status.phases, !phases.isEmpty || status.state == "idle" {
                for phase in phases where phase.state == "running" && self.phaseStarted[phase.key] == nil {
                    self.phaseStarted[phase.key] = Date().addingTimeInterval(-phase.seconds)
                }
                if status.state == "loading", self.loadStarted == nil, let secs = status.load_seconds {
                    self.loadStarted = Date().addingTimeInterval(-secs)
                }
                publish(\.phases, phases)
            }
            if let log = status.log { publish(\.engineLog, log) }
            publish(\.loadSeconds, status.load_seconds)
            if status.state == "loading" || status.plan != nil { publish(\.loadPlan, status.plan) }
            // The load's plan step considered every setting: offer them in Plan.
            // Only while that load runs: afterwards Plan may be showing another model.
            if status.state == "loading" || prevState == "loading",
               let offered = status.plan_options, offered.options != self.allOptions, let variant = self.loadedVariant {
                self.choices = offered.choices
                self.allOptions = offered.options
                self.plannedVariantID = variant.id
                self.persistPlan(variant)
            }
            if let err = status.error, !err.isEmpty { publish(\.errorMessage, err) }
            if prevState == "loading", status.state == "ready" || status.state == "error", let variant = self.loadedVariant {
                let memoryLimit = UInt64(tsunami_available_memory_bytes())
                self.currentRunID = TsunamiStore.shared.recordRun(
                    modelFileID: Self.modelFileID(variant),
                    profileID: self.activeProfileID,
                    sweepID: self.currentSweepID,
                    kvCodec: self.kvPrecision.rawValue,
                    contextTokens: status.context_tokens ?? self.contextTokens,
                    expertSlots: self.expertSlots ?? self.loadPlan?.expert_slots.map(Int.init),
                    drafter: status.drafting ?? "plain",
                    outcome: status.state == "ready" ? "ready" : ((status.error ?? "").contains("memory") ? "short_memory" : "error"),
                    loadSeconds: status.load_seconds,
                    plannedBytes: self.loadPlan?.required_bytes,
                    peakFootprintBytes: nil,
                    error: status.error
                )
                _ = memoryLimit
            }
            if prevState != "ready" && status.state == "ready", let variant = self.loadedVariant {
                ModelDeaths.ended()
                // A saved profile this phone has no room for is replaced by the automatic one.
                if status.setting_refused == true, let id = self.activeProfileID,
                   let profile = self.savedProfiles(of: variant).first(where: { $0.id == id }) {
                    fputs("tsunami-swift: profile \(profile.name) (\(profile.contextTokens) tokens) does not fit; now Default\n", stderr)
                    self.deleteProfile(profile)
                    self.activeProfileID = nil
                }
                self.checkProfiles(of: variant)
                if let context = status.context_tokens, let codec = status.kv_codec, let untuned = status.untuned {
                    var known = UserDefaults.standard.dictionary(forKey: Self.tuningKey(variant)) as? [String: Int] ?? [:]
                    known["\(context)|\(codec)"] = untuned
                    UserDefaults.standard.set(known, forKey: Self.tuningKey(variant))
                    if untuned == 0 { TsunamiStore.shared.markKernelsTuned(modelFileID: Self.modelFileID(variant)); self.tuningAttempts[variant.id] = nil }
                    self.tunedRevision += 1
                    fputs("tsunami-swift: \(variant.id) ready at \(context) tokens, \(codec): \(untuned) kernel units at canonical defaults\n", stderr)
                }
                self.tuningVariantID = nil
                self.tuningFirstTime = false
                let ctx = status.context_tokens ?? variant.defaultContextTokens
                self.onModelReady?(variant, ctx)
                await self.refreshCalibrationRecords()
            } else if status.state == "error" || status.state == "idle" {
                ModelDeaths.ended()
                if status.state == "error" { self.tuningVariantID = nil; self.tuningFirstTime = false }
                if prevState == "loading" { await self.refreshCacheSummary() }
            }
        } catch let error as URLError where error.code != .cancelled && inFront {
            // Still starting, or iOS took its socket: what it last said of the model no longer
            // counts until it answers.
            if await reach() { await pollStatus() }
        } catch {}
    }
}

/// A small deterministic generator (SplitMix64), so every sweep run asks the same questions.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// Whether loading or answering took the app down, by a mark that outlives it.
enum ModelDeaths {
    private static let mark = "tsunami_loading_in_progress"
    private static let count = "tsunami_load_deaths"
    /// The build whose faster way of holding memory was on when the app died.
    private static let cautious = "tsunami_declared_residency"

    private static var working = false
    /// Only an end in front counts: closed in the app switcher, or ended behind another app,
    /// says nothing of the model.
    static var inFront = true { didSet { note() } }

    static func began() { working = true; note() }
    static func ended() { working = false; note() }
    /// Marked with the build: an update ends the app too.
    private static func note() {
        if working, inFront { UserDefaults.standard.set(AppBuild.id, forKey: mark) } else { UserDefaults.standard.removeObject(forKey: mark) }
    }

    /// At launch, before the engine starts: whether the model may be loaded, which it may
    /// not after two deaths in a row. One death is enough to go back to the engine's
    /// slower way of holding memory, for as long as this build is installed.
    static func mayLoad() -> Bool {
        let ok = decide()
        allowed = ok
        return ok
    }
    /// What the last `mayLoad` said: nothing else loads the model of its own accord while this is false.
    static private(set) var allowed = true

    private static func decide() -> Bool {
        let defaults = UserDefaults.standard
        let died = defaults.string(forKey: mark) == AppBuild.id
        let inARow = died ? defaults.integer(forKey: count) + 1 : 0
        defaults.removeObject(forKey: mark)
        defaults.set(inARow, forKey: count)
        if died { defaults.set(AppBuild.id, forKey: cautious) }
        if defaults.string(forKey: cautious) == AppBuild.id { setenv("TSUNAMI_RESIDENCY", "declared", 0) }
        let set = LaunchSwitches.environment
        fputs("tsunami-swift: residency \(getenv("TSUNAMI_RESIDENCY").map { String(cString: $0) } ?? "default"), planning \(set["TSUNAMI_PLANNING"] ?? "default"), titles \(set["TSUNAMI_TITLES"] ?? "off"), build \(Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "?") (\(AppBuild.id))\n", stderr)
        return inARow < 2
    }
}

/// This build of the app, and of the engine inside it.
enum AppBuild {
    static let id: String = {
        let values = Bundle.main.executableURL.flatMap { try? $0.resourceValues(forKeys: [.contentModificationDateKey]) }
        return values?.contentModificationDate.map { String(Int($0.timeIntervalSince1970)) } ?? "0"
    }()
}
