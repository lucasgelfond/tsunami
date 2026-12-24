import Foundation

enum OptimLoopPhase: String {
    case idle = "Idle"
    case probingANE = "Probing ANE"
    case probingFlash = "Probing NVMe"
    case baselining = "Baselining"
    case thinking = "Thinking"
    case writingCode = "Writing MSL"
    case compiling = "Compiling Metal"
    case verifying = "Verifying Math"
    case benchmarking = "GPU Bench"
    case done = "Done"
}

struct OptimLogEvent: Identifiable, Hashable {
    enum Kind { case info, success, warning, error }
    let id = UUID()
    let time: String
    let message: String
    let kind: Kind
}

struct RoundMetric: Identifiable, Hashable {
    let id = UUID()
    let round: Int
    let specName: String
    let baselineUs: Double
    let candidateUs: Double
    let bandwidthGBs: Double
    let verified: Bool
    let compileMs: Double
    let maxAbsError: Float
    let mslSource: String

    var speedup: Double {
        candidateUs > 0 ? baselineUs / candidateUs : 0
    }
}

/// Autonomous on-device megakernel optimization loop (`engine/optim`).
/// Streams live thinking, live Metal shader code, live compile/verify/GPU telemetry,
/// and ANE + NVMe hardware probes into Metal Lab.
@MainActor
final class MegakernelOptimizer: ObservableObject {
    @Published var isRunning = false
    @Published var phase: OptimLoopPhase = .idle
    @Published var currentRound = 0
    @Published var currentSpecName = ""
    @Published var liveThinking = ""
    @Published var liveShaderCode = ""
    @Published var liveModelOutput = ""
    @Published var liveTokenCount = 0
    @Published var liveTokensPerSec: Double = 0
    @Published var roundElapsedSec: Double = 0
    @Published var statusText = "Ready to profile A18 Pro GPU, ANE & NVMe flash."
    @Published var lastError: String?
    @Published var flashPoints: [FlashProbePoint] = [] {
        didSet { Self.persist(flashPoints, key: Self.flashKey) }
    }
    @Published var aneResult: ANEBenchResult? {
        didSet { Self.persist(aneResult, key: Self.aneKey) }
    }
    @Published var flashMeasuredAt: Date? = UserDefaults.standard.object(forKey: "tsunami_flash_measured_at") as? Date
    /// (completed, total) runs of the ANE probe while it runs.
    @Published var aneProgress: (Int, Int)?
    @Published var isProbingFlash = false
    @Published var isProbingANE = false
    @Published var eventLog: [OptimLogEvent] = []
    @Published var roundHistory: [RoundMetric] = []

    private var activeTask: Task<Void, Never>?

    // One-time hardware probes are stored, so the lab shows them instead of re-running.
    private static let flashKey = "tsunami_flash_points_v2"
    private static let aneKey = "tsunami_ane_result_v2"

    private static func persist<T: Encodable>(_ value: T, key: String) {
        if let data = try? JSONEncoder().encode(value) {
            UserDefaults.standard.set(data, forKey: key)
        }
    }

    private static func restore<T: Decodable>(_ type: T.Type, key: String) -> T? {
        UserDefaults.standard.data(forKey: key).flatMap { try? JSONDecoder().decode(T.self, from: $0) }
    }

    init() {
        flashPoints = Self.restore([FlashProbePoint].self, key: Self.flashKey) ?? []
        aneResult = Self.restore(ANEBenchResult.self, key: Self.aneKey)
    }

    /// Measure the NVMe read curve once (re-run only on request).
    func runFlashProbe(variant: ModelVariant, profiler: MetalProfiler) {
        guard !isProbingFlash else { return }
        isProbingFlash = true
        log("Measuring NVMe read speed at queue depth 1, 2, 4, 8 (3 passes each)…")
        let sampleFile = ModelCatalog.localURL(for: variant.fileName)
        Task {
            let flash = await Task.detached(priority: .userInitiated) {
                profiler.probeFlashCurve(sampleFileURL: sampleFile)
            }.value
            self.flashPoints = flash
            self.flashMeasuredAt = Date()
            UserDefaults.standard.set(self.flashMeasuredAt, forKey: "tsunami_flash_measured_at")
            let peak = flash.map(\.throughputGBs).max() ?? 0
            self.log(String(format: "NVMe peak %.2f GB/s", peak), kind: .success)
            let single = flash.first { $0.queueDepth == 1 }
            TsunamiStore.shared.saveHardwareProfile(
                ssdReadGBs: peak > 0 ? peak : nil,
                ssdSingleReadGBs: single?.throughputGBs,
                ssdReadLatencyMs: single?.avgLatencyMs,
                engineMeasurements: nil
            )
            self.isProbingFlash = false
        }
    }
    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()

    private func log(_ msg: String, kind: OptimLogEvent.Kind = .info) {
        let entry = OptimLogEvent(
            time: Self.timeFormatter.string(from: Date()),
            message: msg,
            kind: kind
        )
        eventLog.append(entry)
        if eventLog.count > 80 {
            eventLog.removeFirst(eventLog.count - 80)
        }
    }

    func stop() {
        activeTask?.cancel()
        isRunning = false
        phase = .idle
        statusText = "Stopped optimization loop."
        log("Stopped by user.", kind: .warning)
    }

    func runANEProbe(runs: Int = 10) {
        guard !isProbingANE else { return }
        isProbingANE = true
        aneProgress = (0, 2 * runs)
        lastError = nil
        log("Neural Engine probe: \(runs) runs on ANE, \(runs) on CPU (Core ML FP16)…")

        Task {
            do {
                let res = try await Task.detached(priority: .userInitiated) {
                    try ANEProfiler.benchmark(runs: runs) { done, total in
                        Task { @MainActor in self.aneProgress = (done, total) }
                    }
                }.value
                self.aneResult = res
                self.statusText = String(
                    format: "ANE %.0f µs (%.1f× vs CPU · %.1f GFLOP/s · est DFlash2 %.2f ms/step).",
                    res.aneMedianUs,
                    res.speedupVsCPU,
                    res.aneGflops,
                    res.estDFlashDraftMs
                )
                self.log(
                    String(format: "ANE ready: %.0f µs vs CPU %.0f µs (%.1f× faster, %.1f GFLOP/s)", res.aneMedianUs, res.cpuMedianUs, res.speedupVsCPU, res.aneGflops),
                    kind: .success
                )
            } catch {
                self.lastError = error.localizedDescription
                self.log("ANE probe failed: \(error.localizedDescription)", kind: .error)
            }
            self.aneProgress = nil
            self.isProbingANE = false
        }
    }

    /// Profiles ANE + NVMe flash curve + all selected Metal kernel specs in one pass.
    func runBaselineAll(
        specs: [MegakernelSpec] = FusedMegakernelSpecs.all,
        variant: ModelVariant,
        profiler: MetalProfiler,
        profileStore: ProfileStore
    ) {
        isRunning = true
        lastError = nil
        statusText = "Benchmarking \(specs.count) Metal kernel(s)…"
        log("Benchmarking \(specs.count) kernel(s)…")
        let sampleFile = ModelCatalog.localURL(for: variant.fileName)

        activeTask = Task {
            // The NVMe curve is a one-time measurement: reuse it once stored.
            if self.flashPoints.isEmpty {
                self.phase = .probingFlash
                self.statusText = "Measuring NVMe read speed (one time)…"
                let flash = await Task.detached(priority: .userInitiated) {
                    profiler.probeFlashCurve(sampleFileURL: sampleFile)
                }.value
                self.flashPoints = flash
            }
            let peakFlash = self.flashPoints.map(\.throughputGBs).max() ?? 1.2

            // 3. All Selected Metal Kernels
            self.phase = .baselining
            var savedCount = 0
            for (idx, spec) in specs.enumerated() {
                if Task.isCancelled { break }
                self.currentSpecName = spec.displayName
                self.liveShaderCode = spec.baselineMSL
                self.statusText = "Profiling \(idx + 1)/\(specs.count): \(spec.displayName)…"
                self.log("Compiling & timing baseline: \(spec.displayName)…")
                do {
                    let bench = try await Task.detached(priority: .userInitiated) {
                        try profiler.benchmarkKernel(
                            label: "Baseline (\(spec.id))",
                            source: spec.baselineMSL,
                            functionName: spec.functionName,
                            variant: variant,
                            peakFlashGBs: peakFlash,
                            isBaseline: true
                        )
                    }.value
                    let saved = SavedMetalProfile(
                        id: UUID(),
                        deviceIdentifier: profileStore.deviceIdentifier,
                        modelId: variant.id,
                        quantLabel: variant.quantLabel,
                        name: "Baseline · \(spec.displayName)",
                        createdAt: Date(),
                        attemptIndex: 0,
                        decodeMedianUs: bench.decodeMedianUs,
                        decodeBandwidthGBs: bench.decodeBandwidthGBs,
                        prefillMedianUs: bench.prefillMedianUs,
                        estDecodeTokPerSec: bench.estDecodeTokPerSec,
                        estPrefillTokPerSec: bench.estPrefillTokPerSec,
                        maxAbsError: bench.maxAbsError,
                        verified: true,
                        compileMs: bench.compileMs,
                        mslSource: spec.baselineMSL,
                        notes: String(format: "%@ | flash peak %.2f GB/s", spec.id, peakFlash)
                    )
                    profileStore.record(saved, autoSelectIfFastestDecode: true)
                    savedCount += 1
                    self.log(
                        String(format: "✓ %@: %.0f µs decode (%.1f GB/s, compiled %.0f ms)", spec.displayName, bench.decodeMedianUs, bench.decodeBandwidthGBs, bench.compileMs),
                        kind: .success
                    )
                } catch {
                    self.lastError = "\(spec.displayName): \(error.localizedDescription)"
                    self.log("✗ \(spec.displayName): \(error.localizedDescription)", kind: .error)
                }
            }

            if let best = profileStore.fastestDecode(for: variant) {
                self.statusText = String(
                    format: "Profiled %d kernels · fastest: %@ (%.0f µs, ~%.1f tok/s, flash %.2f GB/s).",
                    savedCount,
                    best.name,
                    best.decodeMedianUs,
                    best.estDecodeTokPerSec,
                    peakFlash
                )
            }
            self.phase = .done
            self.isRunning = false
        }
    }

    /// Autonomous multi-round optimization loop with full live streaming of thinking, MSL code, and GPU telemetry.
    func runLoop(
        rounds: Int,
        specs: [MegakernelSpec] = FusedMegakernelSpecs.all,
        variant: ModelVariant,
        activeModelId: String,
        endpointBase: URL,
        profiler: MetalProfiler,
        profileStore: ProfileStore
    ) {
        guard !specs.isEmpty else { return }
        isRunning = true
        lastError = nil
        liveThinking = ""
        liveShaderCode = ""
        liveModelOutput = ""
        liveTokenCount = 0
        liveTokensPerSec = 0
        log("Starting \(rounds)-round Autonomous Megakernel Loop across \(specs.count) kernel(s)…")

        activeTask = Task {
            var peakFlash = flashPoints.map(\.throughputGBs).max() ?? 1.3
            if flashPoints.isEmpty {
                self.phase = .probingFlash
                self.statusText = "Probing NVMe flash curve…"
                let flash = await Task.detached {
                    profiler.probeFlashCurve(sampleFileURL: ModelCatalog.localURL(for: variant.fileName))
                }.value
                self.flashPoints = flash
                peakFlash = flash.map(\.throughputGBs).max() ?? 1.3
                self.log(String(format: "NVMe flash peak: %.2f GB/s", peakFlash), kind: .success)
            }

            // Ensure every selected kernel has a verified baseline on this device first.
            var baselineUsBySpec: [String: Double] = [:]
            for spec in specs {
                if let existing = profileStore
                    .profiles(for: variant)
                    .first(where: { $0.verified && $0.attemptIndex == 0 && $0.notes.contains(spec.id) }) {
                    baselineUsBySpec[spec.id] = existing.decodeMedianUs
                    continue
                }
                if Task.isCancelled { break }
                self.phase = .baselining
                self.currentSpecName = spec.displayName
                self.statusText = "Baselining \(spec.displayName)…"
                self.log("Establishing baseline for \(spec.displayName)…")
                if let base = try? await Task.detached(operation: {
                    try profiler.benchmarkKernel(
                        label: "Baseline",
                        source: spec.baselineMSL,
                        functionName: spec.functionName,
                        variant: variant,
                        peakFlashGBs: peakFlash,
                        isBaseline: true
                    )
                }).value {
                    baselineUsBySpec[spec.id] = base.decodeMedianUs
                    profileStore.record(SavedMetalProfile(
                        id: UUID(),
                        deviceIdentifier: profileStore.deviceIdentifier,
                        modelId: variant.id,
                        quantLabel: variant.quantLabel,
                        name: "Baseline · \(spec.displayName)",
                        createdAt: Date(),
                        attemptIndex: 0,
                        decodeMedianUs: base.decodeMedianUs,
                        decodeBandwidthGBs: base.decodeBandwidthGBs,
                        prefillMedianUs: base.prefillMedianUs,
                        estDecodeTokPerSec: base.estDecodeTokPerSec,
                        estPrefillTokPerSec: base.estPrefillTokPerSec,
                        maxAbsError: base.maxAbsError,
                        verified: true,
                        compileMs: base.compileMs,
                        mslSource: spec.baselineMSL,
                        notes: "Auto baseline (\(spec.id))"
                    ), autoSelectIfFastestDecode: true)
                    self.log(String(format: "Baseline %@: %.0f µs (%.1f GB/s)", spec.displayName, base.decodeMedianUs, base.decodeBandwidthGBs), kind: .success)
                }
            }

            var feedbackBySpec: [String: String] = [:]
            for round in 1...rounds {
                if Task.isCancelled { break }
                let spec = specs[(round - 1) % specs.count]
                self.currentRound = round
                self.currentSpecName = spec.displayName
                self.liveThinking = ""
                self.liveShaderCode = ""
                self.liveModelOutput = ""
                self.liveTokenCount = 0
                self.liveTokensPerSec = 0
                self.roundElapsedSec = 0
                self.phase = .thinking
                self.statusText = "Round \(round)/\(rounds): prompting \(activeModelId) for \(spec.displayName)…"
                self.log("Round \(round)/\(rounds) → Target: \(spec.displayName)")

                // Establish reference output buffer for this spec before testing candidate
                _ = try? await Task.detached {
                    try profiler.benchmarkKernel(
                        label: "Ref",
                        source: spec.baselineMSL,
                        functionName: spec.functionName,
                        variant: variant,
                        peakFlashGBs: peakFlash,
                        isBaseline: true
                    )
                }.value

                let bestForSpec = profileStore
                    .profiles(for: variant)
                    .filter { $0.verified && $0.notes.contains(spec.id) }
                    .min(by: { $0.decodeMedianUs < $1.decodeMedianUs })
                let currentMSL = bestForSpec?.mslSource ?? spec.baselineMSL
                let currentUs = bestForSpec?.decodeMedianUs ?? (baselineUsBySpec[spec.id] ?? 0)
                let currentGBs = bestForSpec?.decodeBandwidthGBs ?? 0
                let baseUs = baselineUsBySpec[spec.id] ?? currentUs
                let feedback = feedbackBySpec[spec.id] ?? ""

                let prompt = """
                Optimize `\(spec.displayName)` (`\(spec.functionName)`, N=2048, K=2048) in Metal Shading Language for Apple \(profiler.gpuName) (\(profileStore.deviceIdentifier)).
                Current fastest verified kernel: \(String(format: "%.1f", currentUs)) µs decode (\(String(format: "%.1f", currentGBs)) GB/s).
                Optimization focus: \(spec.optimizationHints)
                \(feedback.isEmpty ? "" : "Previous round error/feedback: \(feedback)\nFix this carefully.")
                Current kernel:
                ```metal
                \(currentMSL)
                ```
                Keep exact buffer bindings 0..5 and kernel name `\(spec.functionName)`.
                Be concise and output ONE complete compilable ```metal ... ``` block.
                """

                do {
                    let text = try await streamCompletion(
                        endpointBase: endpointBase,
                        modelId: activeModelId,
                        prompt: prompt
                    )
                    var candidateMSL = Self.extractMetalCode(from: text)
                    if candidateMSL.isEmpty {
                        // Output hit max_tokens before the closing fence: try the open block anyway;
                        // a compile error is fed back to the model next round.
                        candidateMSL = Self.extractLiveMetalCode(from: text)
                    }
                    if candidateMSL.isEmpty {
                        feedbackBySpec[spec.id] = "No ```metal ... ``` block found. Output complete Metal code inside ```metal ... ```."
                        self.log("Round \(round): model returned no ```metal block — retrying next round", kind: .warning)
                        continue
                    }

                    let lineCount = candidateMSL.components(separatedBy: "\n").count
                    self.liveShaderCode = candidateMSL
                    self.phase = .compiling
                    self.statusText = "Round \(round)/\(rounds): compiling \(lineCount)-line Metal kernel on GPU…"
                    self.log("Extracted \(lineCount) lines of MSL — compiling via MTLDevice.makeLibrary…")

                    let bench = try await Task.detached {
                        try profiler.benchmarkKernel(
                            label: "Round #\(round)",
                            source: candidateMSL,
                            functionName: spec.functionName,
                            variant: variant,
                            peakFlashGBs: peakFlash,
                            isBaseline: false
                        )
                    }.value

                    self.phase = .benchmarking
                    let speedup = bench.decodeMedianUs > 0 ? baseUs / bench.decodeMedianUs : 0
                    self.roundHistory.append(
                        RoundMetric(
                            round: round,
                            specName: spec.displayName,
                            baselineUs: baseUs,
                            candidateUs: bench.decodeMedianUs,
                            bandwidthGBs: bench.decodeBandwidthGBs,
                            verified: bench.verified,
                            compileMs: bench.compileMs,
                            maxAbsError: bench.maxAbsError,
                            mslSource: candidateMSL
                        )
                    )

                    let attemptNum = profileStore.profiles(for: variant).count
                    let saved = SavedMetalProfile(
                        id: UUID(),
                        deviceIdentifier: profileStore.deviceIdentifier,
                        modelId: variant.id,
                        quantLabel: variant.quantLabel,
                        name: "R\(round) · \(spec.displayName)",
                        createdAt: Date(),
                        attemptIndex: attemptNum,
                        decodeMedianUs: bench.decodeMedianUs,
                        decodeBandwidthGBs: bench.decodeBandwidthGBs,
                        prefillMedianUs: bench.prefillMedianUs,
                        estDecodeTokPerSec: bench.estDecodeTokPerSec,
                        estPrefillTokPerSec: bench.estPrefillTokPerSec,
                        maxAbsError: bench.maxAbsError,
                        verified: bench.verified,
                        compileMs: bench.compileMs,
                        mslSource: candidateMSL,
                        notes: bench.verified
                            ? String(format: "%@ verified (err=%.4f, %.2fx)", spec.id, bench.maxAbsError, speedup)
                            : String(format: "%@ mismatch err=%.4f", spec.id, bench.maxAbsError)
                    )
                    profileStore.record(saved, autoSelectIfFastestDecode: true)

                    if bench.verified {
                        self.log(
                            String(format: "✓ Round %d PASS (compiled %.0f ms, err=%.4f): %.0f µs → %.0f µs (%.2f× speedup, %.1f GB/s)", round, bench.compileMs, bench.maxAbsError, baseUs, bench.decodeMedianUs, speedup, bench.decodeBandwidthGBs),
                            kind: .success
                        )
                        feedbackBySpec[spec.id] = ""
                    } else {
                        self.log(
                            String(format: "✗ Round %d math mismatch (max_abs_err=%.4f) — feeding error back to model", round, bench.maxAbsError),
                            kind: .warning
                        )
                        feedbackBySpec[spec.id] = "Output numerical mismatch (max_abs_err=\(bench.maxAbsError)). Verify RMSNorm/SiLU/nibble math."
                    }
                } catch is CancellationError {
                    break
                } catch {
                    feedbackBySpec[spec.id] = error.localizedDescription
                    self.lastError = "Round \(round): \(error.localizedDescription)"
                    self.log("✗ Round \(round) compile/runtime error: \(error.localizedDescription)", kind: .error)
                }
            }

            self.phase = .done
            self.isRunning = false
            if let winner = profileStore.fastestDecode(for: variant) {
                self.statusText = String(
                    format: "Done! Fastest decode: %@ (%.0f µs, ~%.1f tok/s).",
                    winner.name,
                    winner.decodeMedianUs,
                    winner.estDecodeTokPerSec
                )
            }
        }
    }

    private func streamCompletion(endpointBase: URL, modelId: String, prompt: String, disableThinking: Bool = true) async throws -> String {
        var req = URLRequest(url: endpointBase.appendingPathComponent("v1/chat/completions"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let systemPlaybook = """
        You are a world-class Apple Silicon (A18 Pro / Apple9 GPU) Metal Shading Language kernel engineer.
        Apply proven high-throughput Apple GPU optimization techniques:
        1. Cooperative tiling: use `threadgroup_position_in_grid` (1 threadgroup per row, or 2-4 output rows per threadgroup) so multiple SIMD-groups cooperatively reduce across K with `simd_sum` + minimal `threadgroup float` reduction.
        2. Shared-memory fusion: compute RMSNorm once cooperatively into `threadgroup` memory and cache normalized `x` in `threadgroup half` so every output row reuses L1/threadgroup instead of rereading DRAM.
        3. Vectorized coalesced loads: read packed Q4 nibbles via `uchar4`/`uint` and activations via `half4`/`float4`, keeping 32-lane SIMD accesses contiguous.
        4. Scale hoisting: accumulate the 32 int4 dot-product terms in registers BEFORE multiplying by the group `scale` once per 32-element block (`acc += group_dot * sc`) — cuts FP multiplies by 32x!
        5. Register/occupancy discipline: keep threadgroup size a multiple of 32 (64 or 128), unroll inner 4-byte nibble loops, and use `fma` / `fast::exp` / `rsqrt` while staying within max_abs_err < 0.05.
        6. Always preserve exact buffer indices 0..5 and kernel function name. Output ONE complete compilable ```metal ... ``` block.
        """
        var body: [String: Any] = [
            "model": modelId,
            "messages": [
                ["role": "system", "content": systemPlaybook],
                ["role": "user", "content": prompt],
            ],
            "stream": true,
            "max_tokens": 2400,
            "temperature": 0.25,
        ]
        // Reasoning models (Qwen4 / Inkling 2) otherwise spend the whole budget
        // inside <think> and never emit a ```metal block, so every round fails.
        // The streamed answer itself is shown live, so nothing is lost visually.
        if disableThinking {
            body["enable_thinking"] = false
        }
        req.httpBody = try JSONSerialization.data(withJSONObject: body)

        let started = CFAbsoluteTimeGetCurrent()
        let (bytes, resp) = try await URLSession.engine.bytes(for: req)
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            // A chat template with no "no reasoning" mapping refuses enable_thinking=false;
            // fall back to the model's default reasoning mode rather than failing the round.
            if disableThinking, (400..<500).contains(http.statusCode) {
                self.log("Model can't disable reasoning — retrying with its default mode", kind: .warning)
                return try await streamCompletion(endpointBase: endpointBase, modelId: modelId, prompt: prompt, disableThinking: false)
            }
            throw NSError(
                domain: "TsunamiOptim",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "Engine returned HTTP \(http.statusCode)"]
            )
        }

        var fullContent = ""
        var fullReasoning = ""
        var firstTokAt: CFAbsoluteTime? = nil
        var tokens = 0

        for try await line in bytes.lines {
            if Task.isCancelled { break }
            guard line.hasPrefix("data: ") else { continue }
            let payload = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let data = payload.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let choices = obj["choices"] as? [[String: Any]],
                  let delta = choices.first?["delta"] as? [String: Any] else { continue }

            var gotToken = false
            if let r = delta["reasoning_content"] as? String, !r.isEmpty {
                fullReasoning += r
                gotToken = true
            }
            if let c = delta["content"] as? String, !c.isEmpty {
                fullContent += c
                gotToken = true
            }

            if gotToken {
                let now = CFAbsoluteTimeGetCurrent()
                if firstTokAt == nil { firstTokAt = now }
                tokens += 1
                self.liveTokenCount = tokens
                self.roundElapsedSec = now - started
                let genSec = max(now - (firstTokAt ?? started), 0.01)
                self.liveTokensPerSec = Double(tokens) / genSec

                // Split inline <think>...</think> if present in content
                let (visible, inlineThink) = Self.splitThink(fullContent)
                let combinedThink = [fullReasoning, inlineThink]
                    .filter { !$0.isEmpty }
                    .joined(separator: "\n")
                self.liveThinking = combinedThink
                self.liveModelOutput = visible.isEmpty ? combinedThink : visible

                let partialCode = Self.extractLiveMetalCode(from: visible)
                if !partialCode.isEmpty {
                    self.liveShaderCode = partialCode
                    self.phase = .writingCode
                    self.statusText = "Round \(self.currentRound): writing Metal kernel (\(partialCode.components(separatedBy: "\n").count) lines)…"
                } else if !combinedThink.isEmpty {
                    self.phase = .thinking
                    self.statusText = "Round \(self.currentRound): reasoning about \(self.currentSpecName) (\(tokens) tok · \(String(format: "%.1f", self.liveTokensPerSec)) tok/s)…"
                }
            }
        }
        return fullContent
    }

    private static func splitThink(_ raw: String) -> (visible: String, think: String) {
        guard let open = raw.range(of: "<think>") else { return (raw, "") }
        let before = String(raw[..<open.lowerBound])
        let afterOpen = raw[open.upperBound...]
        if let close = afterOpen.range(of: "</think>") {
            let think = String(afterOpen[..<close.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let after = String(afterOpen[close.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            return ([before, after].filter { !$0.isEmpty }.joined(separator: "\n"), think)
        }
        return (before, String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// Extracts even an in-progress (not yet closed) ```metal block so the user watches the shader being written live!
    static func extractLiveMetalCode(from text: String) -> String {
        for fence in ["```metal", "```msl", "```cpp", "```c", "```"] {
            if let startRange = text.range(of: fence) {
                let rest = text[startRange.upperBound...]
                if let nl = rest.firstIndex(of: "\n") {
                    let body = rest[rest.index(after: nl)...]
                    if let endRange = body.range(of: "```") {
                        return String(body[..<endRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    return String(body)
                }
            }
        }
        return ""
    }

    static func extractMetalCode(from text: String) -> String {
        for fence in ["```metal", "```msl", "```cpp", "```c", "```"] {
            if let startRange = text.range(of: fence) {
                let rest = text[startRange.upperBound...]
                if let nl = rest.firstIndex(of: "\n") {
                    let body = rest[rest.index(after: nl)...]
                    if let endRange = body.range(of: "```") {
                        return String(body[..<endRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                }
            }
        }
        return ""
    }
}
