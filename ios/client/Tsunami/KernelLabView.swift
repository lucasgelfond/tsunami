import SwiftUI

/// Metal Lab: Hardware (SSD reads, and GPU kernels tuned once for the chosen
/// model), the target model, then its plan. A finished step collapses to one line.
struct KernelLabView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var profileStore: ProfileStore
    @ObservedObject var downloads: DownloadManager
    @Environment(\.dismiss) private var dismiss

    @StateObject private var optimizer = MegakernelOptimizer()
    @State private var selectedVariant: ModelVariant = ModelCatalog.variants[0]
    @State private var selectedSpecIDs: Set<String> = Set(FusedMegakernelSpecs.all.map(\.id))
    @State private var profiler = MetalProfiler()
    @State private var loopRounds: Int = 4
    @State private var inspectedProfile: SavedMetalProfile?

    @State private var hardwareExpanded = true
    @State private var planExpanded = false
    @State private var analysisExpanded = false
    @State private var kernelsExpanded = false
    @State private var loopExpanded = false
    @State private var profilePages = 1
    /// The chosen model's kernels are tuned on this phone (from the store).
    @State private var tuned = false

    private var selectedSpecs: [MegakernelSpec] {
        FusedMegakernelSpecs.all.filter { selectedSpecIDs.contains($0.id) }
    }

    private var savedProfiles: [SavedMetalProfile] {
        profileStore.profiles(for: selectedVariant)
    }

    // MARK: step status

    /// Anything running anywhere: buttons that would start another check are off.
    private var anyBusy: Bool {
        engine.isBusy || engine.remotePlanning || optimizer.isRunning || optimizer.isProbingFlash || optimizer.isProbingANE
    }

    private var engineMeasured: Bool {
        (engine.cacheSummary?.measurement_records ?? engine.calibrationRecordCount) > 0
    }

    private var hardwareStatus: StepStatus {
        if optimizer.isProbingFlash || tuning { return .running }
        if engine.state == "loading", engine.phases.contains(where: { $0.key == "measure" && $0.state == "running" }) {
            return .running
        }
        if engineMeasured && !optimizer.flashPoints.isEmpty && tuned { return .done }
        return .pending
    }

    /// A load is tuning the chosen model's kernels right now.
    private var tuning: Bool {
        engine.state == "loading" && engine.loadedVariant?.id == selectedVariant.id
            && engine.phases.contains { $0.key == "tune" && $0.state == "running" }
    }

    private func refreshTuned() {
        tuned = ModelCatalog.isDownloaded(selectedVariant) && engine.kernelsTuned(selectedVariant)
    }

    private var kernelsStatus: StepStatus {
        if optimizer.isRunning && optimizer.phase == .baselining { return .running }
        let baselined = FusedMegakernelSpecs.all.allSatisfy { spec in
            savedProfiles.contains { $0.verified && $0.attemptIndex == 0 && $0.notes.contains(spec.id) }
        }
        return baselined ? .done : .pending
    }

    private var loopStatus: StepStatus {
        if optimizer.isRunning && optimizer.phase != .baselining { return .running }
        return optimizer.roundHistory.isEmpty ? .pending : .done
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    hardwareStep
                    targetModelCard
                    planStep
                }
                .padding(16)
            }
            .background(Theme.ground)
            .navigationTitle("Metal Lab")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") {
                        optimizer.stop()
                        dismiss()
                    }
                    .fontWeight(.semibold)
                }
            }
            .sheet(item: $inspectedProfile) { prof in
                ShaderInspectorSheet(profile: prof)
            }
            .onAppear {
                if let loaded = engine.loadedVariant {
                    selectedVariant = loaded
                } else if let downloaded = ModelCatalog.variants.first(where: ModelCatalog.isDownloaded) {
                    selectedVariant = downloaded
                }
                refreshTuned()
                hardwareExpanded = hardwareStatus != .done
                planExpanded = hardwareStatus == .done
                kernelsExpanded = false
                loopExpanded = false
                Task {
                    await engine.refreshCalibrationRecords()
                    refreshTuned()
                }
            }
            .onChange(of: selectedVariant.id) { _, _ in refreshTuned() }
            .onChange(of: engine.tunedRevision) { _, _ in refreshTuned() }
            .onChange(of: engine.cacheSummary?.loads.count) { _, _ in refreshTuned() }
            // Finished steps fold away; the next one opens.
            .onChange(of: hardwareStatus) { old, new in
                if new == .running { withAnimation { hardwareExpanded = true } }
                if old == .running && new == .done {
                    withAnimation {
                        hardwareExpanded = false
                        planExpanded = true
                    }
                }
            }
            .onChange(of: kernelsStatus) { old, new in
                if new == .running { withAnimation { kernelsExpanded = true } }
                if old == .running && new == .done {
                    withAnimation {
                        kernelsExpanded = false
                        loopExpanded = true
                    }
                }
            }
            .onChange(of: planStatus) { _, new in
                if new == .running { withAnimation { planExpanded = true } }
            }
            .onChange(of: loopStatus) { _, new in
                if new == .running { withAnimation { loopExpanded = true } }
            }
            .onChange(of: optimizer.isRunning || optimizer.isProbingFlash || optimizer.isProbingANE) { _, busy in
                engine.labBusy = busy
            }
            .onDisappear { engine.labBusy = false }
        }
    }

    // MARK: - Target model (chosen once for the whole lab)

    private var targetModelCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Model, then quant: each a vertical dropdown list.
            Menu {
                ForEach(ModelFamily.allCases) { family in
                    Button {
                        let options = ModelCatalog.variants.filter { $0.family == family }
                        if let pick = options.first(where: ModelCatalog.isDownloaded)
                            ?? options.first(where: \.recommended) ?? options.first {
                            selectedVariant = pick
                            profilePages = 1
                        }
                    } label: {
                        if family == selectedVariant.family {
                            Label(family.rawValue, systemImage: "checkmark")
                        } else {
                            Text(family.rawValue)
                        }
                    }
                }
            } label: {
                pickerLabel("Model", selectedVariant.title)
            }
            Menu {
                ForEach(ModelCatalog.variants.filter { $0.family == selectedVariant.family }) { v in
                    Button {
                        selectedVariant = v
                        profilePages = 1
                    } label: {
                        Label(
                            "\(v.quantLabel) · \(v.displaySize)",
                            systemImage: v.id == selectedVariant.id
                                ? "checkmark"
                                : (ModelCatalog.isDownloaded(v) ? "internaldrive" : "icloud.and.arrow.down")
                        )
                    }
                }
            } label: {
                pickerLabel(
                    "Quant",
                    "\(selectedVariant.quantLabel) · \(selectedVariant.displaySize)",
                    note: ModelCatalog.isDownloaded(selectedVariant) ? nil : "not downloaded"
                )
            }

            engineStateRow
            RemotePlanSection(engine: engine)
        }
        .padding(14)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 14))
    }

    private func pickerLabel(_ title: String, _ value: String, note: String? = nil) -> some View {
        HStack(spacing: 8) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(width: 48, alignment: .leading)
            Text(value)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.primary)
                .lineLimit(1)
            if let note {
                Text(note).font(.caption2).foregroundStyle(Theme.muted)
            }
            Spacer(minLength: 4)
            Image(systemName: "chevron.up.chevron.down")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(10)
        .background(Theme.inset, in: RoundedRectangle(cornerRadius: 10))
    }

    @ViewBuilder private var engineStateRow: some View {
        let isLoaded = engine.state == "ready" && engine.loadedVariant?.id == selectedVariant.id
        HStack(spacing: 8) {
            if isLoaded {
                Label("Loaded\(engine.draftingMethod.isEmpty ? "" : " · drafting: \(engine.draftingMethod)")", systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Theme.text)
                Spacer()
                Button("Unload") { engine.unload() }
                    .font(.caption)
                    .buttonStyle(.bordered)
                    .disabled(anyBusy)
            } else if engine.state == "loading" {
                Text("Loading \(engine.loadedVariant?.quantLabel ?? "")…")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Theme.muted)
                Spacer()
            } else if ModelCatalog.isDownloaded(selectedVariant) {
                Text(engine.state == "error" ? "Last load failed" : "Not loaded")
                    .font(.caption)
                    .foregroundStyle(engine.state == "error" ? Theme.red : .secondary)
                Spacer()
                Button {
                    engine.load(variant: selectedVariant)
                } label: {
                    Label("Load", systemImage: "bolt.fill").font(.caption.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .disabled(anyBusy)
            } else {
                Text("Download it in Models first.")
                    .font(.caption)
                    .foregroundStyle(Theme.muted)
            }
        }
    }

    // MARK: - Step 1: hardware profile (one time)

    /// This load's phases among `keys`, shown inside the card they belong to.
    @ViewBuilder private func loadPhases(_ keys: [String]) -> some View {
        let shown = engine.phases.filter { keys.contains($0.key) && $0.state != "pending" }
        if !shown.isEmpty, engine.state == "loading" || engine.state == "error" {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(shown) { phase in
                    PhaseRow(phase: phase, startedAt: engine.phaseStarted[phase.key])
                }
            }
            .padding(8)
            .background(Theme.muted.opacity(0.06), in: RoundedRectangle(cornerRadius: 8))
        }
    }

    private var ssdPeak: Double? { optimizer.flashPoints.map(\.throughputGBs).max() }

    /// What the SSD numbers mean for this model, for the (i) tip.
    private var ssdTip: [String] {
        var lines = ["Experts not in RAM are read from the SSD every token, so this caps decode speed."]
        guard let parallel = optimizer.flashPoints.max(by: { $0.queueDepth < $1.queueDepth }),
              let single = optimizer.flashPoints.first(where: { $0.queueDepth == 1 }) else { return lines }
        lines.append(String(format: "Several reads at once: %.2f GB/s. One at a time: %.2f GB/s (%.1f ms per 256 KB).",
                            parallel.throughputGBs, single.throughputGBs, single.avgLatencyMs))
        if let plan = engine.allOptions.first(where: { $0.key.hasSuffix(engine.kvPrecision.rawValue) }),
           let per = plan.slot_bytes, per > 0, let experts = plan.experts_per_layer, experts > 0 {
            // One expert (every layer's copy) is `per` bytes; a token picks 8 per layer.
            let missMB = Double(per) / 1e6 * 8
            lines.append(String(format: "Reading a token’s 8 experts when none are in RAM: ~%.0f ms.", missMB / 1e3 / max(parallel.throughputGBs, 0.01) * 1e3))
        }
        return lines
    }

    private var hardwareSummary: String {
        var parts: [String] = []
        if let ssdPeak { parts.append(String(format: "SSD %.2f GB/s", ssdPeak)) }
        parts.append(tuned ? "kernels tuned" : "kernels not tuned")
        return parts.joined(separator: " · ")
    }

    private var hardwareStep: some View {
        CollapsibleStep(
            number: "",
            title: "Hardware",
            status: hardwareStatus,
            summary: hardwareSummary,
            isExpanded: $hardwareExpanded
        ) {
            loadPhases(["measure", "tune"])
            hardwareRow(
                icon: "internaldrive",
                title: "SSD reads",
                value: ssdPeak.map { String(format: "%.2f GB/s", $0) } ?? "—",
                tip: ssdTip,
                busy: optimizer.isProbingFlash,
                action: optimizer.flashPoints.isEmpty ? "Measure" : nil
            ) {
                if let profiler { optimizer.runFlashProbe(variant: selectedVariant, profiler: profiler) }
            }
            .contextMenu {
                if let profiler {
                    Button("Measure again") { optimizer.runFlashProbe(variant: selectedVariant, profiler: profiler) }
                        .disabled(anyBusy)
                }
            }
            hardwareRow(
                icon: "cpu",
                title: "GPU kernels",
                value: tuned ? "tuned" : "not tuned",
                tip: ["Tries variants of this model’s GPU code and keeps the fastest. Takes a few minutes, once."],
                busy: tuning,
                action: !tuned && ModelCatalog.isDownloaded(selectedVariant) ? "Tune" : nil
            ) {
                engine.tuneKernels(variant: selectedVariant, context: engine.contextTokens, kv: engine.kvPrecision, weightCap: engine.weightCapBytes)
            }
            .contextMenu {
                if tuned, ModelCatalog.isDownloaded(selectedVariant) {
                    Button("Tune again") { engine.tuneKernels(variant: selectedVariant, context: engine.contextTokens, kv: engine.kvPrecision, weightCap: engine.weightCapBytes) }
                        .disabled(anyBusy)
                }
            }
            if let loads = engine.cacheSummary?.loads, !loads.isEmpty {
                DisclosureGroup("Recent loads") {
                    VStack(spacing: 6) {
                        ForEach(Array(loads.prefix(5).enumerated()), id: \.offset) { _, load in
                            LoadHistoryRow(load: load)
                        }
                    }
                    .padding(.top, 4)
                }
                .font(.caption)
            }
        }
    }

    private func hardwareRow(
        icon: String,
        title: String,
        value: String,
        tip: [String],
        busy: Bool,
        action: String?,
        perform: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 10) {
            Image(systemName: icon).foregroundStyle(.secondary).frame(width: 20)
            Text(title).font(.subheadline)
            InfoTip(lines: tip)
            Spacer()
            if busy {
                ProgressView().controlSize(.small)
            } else {
                Text(value)
                    .font(.subheadline.monospacedDigit().weight(.semibold))
                    .foregroundStyle(value == "not tuned" || value == "—" ? Theme.muted : Theme.text)
                if let action {
                    Button(action, action: perform)
                        .font(.caption.weight(.semibold))
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(anyBusy)
                }
            }
        }
    }

    // MARK: - Step 2: plan

    private var planStatus: StepStatus {
        if engine.isPlanning { return .running }
        if engine.state == "loading", engine.phases.contains(where: { ["plan", "weights", "finalize"].contains($0.key) && $0.state == "running" }) {
            return .running
        }
        return engine.allOptions.isEmpty ? .pending : .done
    }

    private var planStep: some View {
        CollapsibleStep(
            number: "",
            title: "Plan",
            status: planStatus,
            summary: engine.choices.first { $0.key == "balanced" }.map {
                "\(contextLabel($0.context_tokens)) · \($0.precision.short)\($0.decode_tokens_per_second.map { String(format: " · ~%.1f tok/s", $0) } ?? "")"
            } ?? "Context, KV precision and experts in RAM",
            isExpanded: $planExpanded
        ) {
            loadPhases(["plan", "weights", "finalize"])
            if engine.state == "error", let err = engine.errorMessage {
                ExpandableText(text: err, lines: 2).foregroundStyle(Theme.red)
            }
            LoadOptionsView(engine: engine, variant: selectedVariant, downloads: downloads) { variant in
                optimizer.stop()
                dismiss()
                engine.load(variant: variant)
            }
            .id(selectedVariant.id)
        }
    }

    // MARK: - Step 3: kernel benchmarks

    private var kernelsSummary: String {
        let best = savedProfiles.filter(\.verified).min(by: { $0.decodeMedianUs < $1.decodeMedianUs })
        if let best {
            return String(format: "%d results · best %.0f µs (%@)", savedProfiles.count, best.decodeMedianUs, best.name)
        }
        return "Time the \(FusedMegakernelSpecs.all.count) benchmark kernels on this GPU"
    }

    private var kernelsStep: some View {
        CollapsibleStep(
            number: "3",
            title: "Sandbox kernels",
            status: kernelsStatus,
            summary: kernelsSummary,
            isExpanded: $kernelsExpanded
        ) {
            HStack {
                Text("Sandbox kernels").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                InfoTip(lines: [
                    "Four small 4-bit matrix × vector kernels with different fused endings.",
                    "They test code written on the phone; they are not the engine’s kernels and don’t change chat speed.",
                ])
            }

            ForEach(FusedMegakernelSpecs.all) { spec in
                kernelRow(spec)
            }

            Button {
                if let profiler {
                    optimizer.runBaselineAll(
                        specs: selectedSpecs,
                        variant: selectedVariant,
                        profiler: profiler,
                        profileStore: profileStore
                    )
                }
            } label: {
                Label("Benchmark \(selectedSpecs.count == FusedMegakernelSpecs.all.count ? "all" : "\(selectedSpecs.count)") kernels", systemImage: "gauge.with.dots.needle.67percent")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(anyBusy || profiler == nil || selectedSpecs.isEmpty)

            if optimizer.isRunning && optimizer.phase == .baselining {
                Text(optimizer.statusText)
                    .font(.caption)
                    .foregroundStyle(Theme.muted)
            }
        }
    }

    private func kernelRow(_ spec: MegakernelSpec) -> some View {
        let isSelected = selectedSpecIDs.contains(spec.id)
        let best = savedProfiles
            .filter { $0.verified && $0.notes.contains(spec.id) }
            .min(by: { $0.decodeMedianUs < $1.decodeMedianUs })
        return Button {
            if isSelected { selectedSpecIDs.remove(spec.id) } else { selectedSpecIDs.insert(spec.id) }
        } label: {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isSelected ? Theme.text : .secondary)
                    .padding(.top, 2)
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text(spec.displayName)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.primary)
                        Spacer()
                        if let best {
                            Text(String(format: "%.0f µs", best.decodeMedianUs))
                                .font(.caption2.monospacedDigit().weight(.semibold))
                                .foregroundStyle(Theme.text)
                        }
                    }
                    Text(spec.summary)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .padding(10)
            .background(
                RoundedRectangle(cornerRadius: 10)
                    .fill(isSelected ? Theme.text.opacity(0.10) : Color.secondary.opacity(0.06))
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Step 3: autonomous loop

    private var loopSummary: String {
        if optimizer.isRunning && optimizer.phase != .baselining {
            return "Round \(optimizer.currentRound)/\(loopRounds) · \(optimizer.phase.rawValue)"
        }
        if let best = optimizer.roundHistory.filter(\.verified).max(by: { $0.speedup < $1.speedup }) {
            return String(format: "%d rounds · best %.2f× on %@", optimizer.roundHistory.count, best.speedup, best.specName)
        }
        return engine.state == "ready" ? "The loaded model rewrites a kernel each round" : "Needs a loaded model"
    }

    private var loopStep: some View {
        CollapsibleStep(
            number: "4",
            title: "Autonomous kernel loop",
            status: loopStatus,
            summary: loopSummary,
            isExpanded: $loopExpanded
        ) {
            HStack {
                Text("Model-written kernels").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                InfoTip(lines: [
                    "Each round the loaded model rewrites the fastest sandbox kernel (up to 2,400 tokens).",
                    "The app compiles it, checks the output, and times it; failures feed the next round.",
                ])
            }

            HStack {
                Text("Rounds")
                    .font(.subheadline)
                Spacer()
                Stepper("\(loopRounds)", value: $loopRounds, in: 1...12)
                    .fixedSize()
            }

            loopControl

            if optimizer.isRunning || !optimizer.eventLog.isEmpty {
                liveTelemetry
            }
            if !optimizer.roundHistory.isEmpty {
                roundComparison
            }
        }
    }

    @ViewBuilder private var loopControl: some View {
        if optimizer.isRunning && optimizer.phase != .baselining {
            Button(role: .destructive) {
                optimizer.stop()
            } label: {
                Label("Stop (round \(optimizer.currentRound)/\(loopRounds))", systemImage: "stop.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
        } else if engine.state == "ready" {
            Button {
                if let profiler {
                    optimizer.runLoop(
                        rounds: loopRounds,
                        specs: selectedSpecs,
                        variant: selectedVariant,
                        activeModelId: engine.loadedVariant?.id ?? selectedVariant.id,
                        endpointBase: EngineController.baseURL,
                        profiler: profiler,
                        profileStore: profileStore
                    )
                }
            } label: {
                Label("Run \(loopRounds) rounds", systemImage: "sparkles")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(anyBusy || profiler == nil || selectedSpecs.isEmpty)
        } else {
            Text(engine.state == "loading"
                 ? "Waiting for the model to finish loading…"
                 : "Load the target model (top of this page) to run the loop.")
                .font(.caption)
                .foregroundStyle(Theme.muted)
        }
    }

    private var liveTelemetry: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                stagePill("Writing", active: optimizer.phase == .thinking || optimizer.phase == .writingCode)
                stagePill("Compiling", active: optimizer.phase == .compiling)
                stagePill("Verify + time", active: optimizer.phase == .benchmarking || optimizer.phase == .verifying)
                Spacer()
                if optimizer.liveTokenCount > 0 {
                    Text(String(format: "%d tok · %.1f/s", optimizer.liveTokenCount, optimizer.liveTokensPerSec))
                        .font(.caption2.monospacedDigit().weight(.semibold))
                        .foregroundStyle(Theme.text)
                }
            }

            Text(optimizer.statusText)
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
            if optimizer.liveTokensPerSec > 0.1, optimizer.phase == .thinking || optimizer.phase == .writingCode {
                let remaining = max(0, 2400 - optimizer.liveTokenCount)
                Text("At this speed a full answer takes up to \(formatDuration(Double(remaining) / optimizer.liveTokensPerSec)) more.")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            if let err = optimizer.lastError {
                Text(err)
                    .font(.caption2)
                    .foregroundStyle(Theme.red)
            }

            let streamText = !optimizer.liveShaderCode.isEmpty
                ? optimizer.liveShaderCode
                : (!optimizer.liveThinking.isEmpty ? optimizer.liveThinking : optimizer.liveModelOutput)
            if !streamText.isEmpty {
                StreamPane(
                    title: optimizer.liveShaderCode.isEmpty ? "Model output (live)" : "Kernel being written (\(optimizer.currentSpecName))",
                    text: streamText,
                    tint: optimizer.liveShaderCode.isEmpty ? .secondary : Theme.text
                )
            }

            if !optimizer.eventLog.isEmpty {
                EngineLogView(lines: optimizer.eventLog.map { "\($0.time)  \($0.message)" })
            }
        }
    }

    private var roundComparison: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Rounds")
                .font(.subheadline.weight(.semibold))
            ForEach(optimizer.roundHistory) { r in
                HStack {
                    Text("R\(r.round) · \(r.specName)")
                        .font(.caption.weight(.semibold))
                        .lineLimit(1)
                    Spacer()
                    if r.verified {
                        Text(String(format: "%.2f× (%.0f → %.0f µs)", r.speedup, r.baselineUs, r.candidateUs))
                            .font(.caption2.monospacedDigit().weight(.bold))
                            .foregroundStyle(r.speedup >= 1.0 ? Theme.text : Theme.muted)
                    } else {
                        Text("wrong output")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(Theme.red)
                    }
                }
            }
        }
    }

    private func stagePill(_ label: String, active: Bool) -> some View {
        Text(label)
            .font(.caption2.weight(active ? .bold : .medium))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(active ? Theme.text : Color.secondary.opacity(0.14), in: Capsule())
            .foregroundStyle(active ? Theme.onMain : .secondary)
    }

    // MARK: - Best kernels (five at a time)

    private var bestKernelsCard: some View {
        let ranked = savedProfiles
            .filter(\.verified)
            .sorted { $0.decodeMedianUs < $1.decodeMedianUs }
        let shown = Array(ranked.prefix(profilePages * 5))
        let activeID = profileStore.activeProfile(for: selectedVariant)?.id
        let failed = savedProfiles.count - ranked.count

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Best kernels")
                    .font(.headline)
                Spacer()
                if !savedProfiles.isEmpty {
                    Menu {
                        Button("Clear all \(savedProfiles.count) results", role: .destructive) {
                            profileStore.clear(for: selectedVariant)
                            profilePages = 1
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                }
            }
            if ranked.isEmpty {
                Text("No results yet for \(selectedVariant.quantLabel). Run step 2.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(Array(shown.enumerated()), id: \.element.id) { idx, prof in
                    profileRow(rank: idx + 1, prof: prof, isActive: prof.id == activeID)
                }
                HStack {
                    Text("\(shown.count) of \(ranked.count)\(failed > 0 ? " · \(failed) failed verification" : "")")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                    Spacer()
                    if shown.count < ranked.count {
                        Button("Show 5 more") { profilePages += 1 }
                            .font(.caption.weight(.semibold))
                    } else if profilePages > 1 {
                        Button("Show fewer") { profilePages = 1 }
                            .font(.caption.weight(.semibold))
                    }
                }
            }
        }
        .padding(14)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 14))
    }

    private func profileRow(rank: Int, prof: SavedMetalProfile, isActive: Bool) -> some View {
        HStack(spacing: 10) {
            Text("\(rank)")
                .font(.caption.monospacedDigit().weight(.bold))
                .frame(width: 18)
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(prof.name)
                    .font(.subheadline.weight(.medium))
                    .lineLimit(1)
                Text(String(format: "%.0f µs · %.1f GB/s · %@", prof.decodeMedianUs, prof.decodeBandwidthGBs, prof.createdAt.formatted(date: .abbreviated, time: .shortened)))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button {
                inspectedProfile = prof
            } label: {
                Image(systemName: "doc.text.magnifyingglass")
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            if isActive {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.text)
            }
        }
        .padding(8)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(isActive ? Theme.text.opacity(0.12) : Color.secondary.opacity(0.06))
        )
        .onTapGesture { profileStore.select(prof, for: selectedVariant) }
    }
}

// MARK: - Pieces

private struct LoadHistoryRow: View {
    let load: CacheSummary.LoadRecord

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Image(systemName: load.outcome == "ready" ? "checkmark.circle.fill" : "xmark.octagon.fill")
                    .foregroundStyle(load.outcome == "ready" ? Theme.text : Theme.red)
                    .font(.caption)
                Text("\(Date(timeIntervalSince1970: TimeInterval(load.unix)).formatted(date: .abbreviated, time: .shortened)) · \(load.method)")
                    .font(.caption.weight(.medium))
                Spacer()
                Text(formatDuration(load.total_seconds))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Text(load.phases.map { phase in
                let shortTitle = phase.title.components(separatedBy: " (").first ?? phase.title
                return phase.state == "cached" ? "\(shortTitle): cached" : "\(shortTitle): \(formatDuration(phase.seconds))"
            }.joined(separator: " · "))
                .font(.caption2)
                .foregroundStyle(.secondary)
            if load.outcome != "ready" {
                Text(load.outcome)
                    .font(.caption2)
                    .foregroundStyle(Theme.red)
                    .lineLimit(3)
            } else if load.records_after > load.records_before {
                Text("\(load.records_after - load.records_before) new measurements taken")
                    .font(.caption2)
                    .foregroundStyle(Theme.muted)
            }
        }
        .padding(8)
        .background(Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
    }
}

private struct StreamPane: View {
    let title: String
    let text: String
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
            ScrollViewReader { proxy in
                ScrollView {
                    Text(text)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(tint)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                        .id("end")
                }
                .frame(height: 160)
                .background(Theme.inset, in: RoundedRectangle(cornerRadius: 8))
                .onChange(of: text.count) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
            }
        }
    }
}

private struct ShaderInspectorSheet: View {
    let profile: SavedMetalProfile
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text(String(
                        format: "%.1f µs · %.1f GB/s · compiled in %.0f ms · max error %.4f",
                        profile.decodeMedianUs,
                        profile.decodeBandwidthGBs,
                        profile.compileMs,
                        profile.maxAbsError
                    ))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)

                    Text(profile.mslSource)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                        .background(Theme.inset, in: RoundedRectangle(cornerRadius: 10))
                }
                .padding(16)
            }
            .navigationTitle(profile.name)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}

/// Plan a model from its Hugging Face link: header only, nothing downloaded.
private struct RemotePlanSection: View {
    @ObservedObject var engine: EngineController
    @State private var link = ""
    @State private var expanded = false

    var body: some View {
        DisclosureGroup("Plan a model from Hugging Face", isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    TextField("https://huggingface.co/…/resolve/main/model.gguf", text: $link)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .font(.caption)
                        .textFieldStyle(.roundedBorder)
                    Button {
                        engine.planRemote(url: link)
                    } label: {
                        if engine.remotePlanning { ProgressView().controlSize(.small) } else { Text("Plan") }
                    }
                    .buttonStyle(.bordered)
                    .disabled(engine.isBusy || engine.remotePlanning || link.isEmpty)
                }
                if let err = engine.remotePlanError {
                    ExpandableText(text: err, lines: 2).foregroundStyle(Theme.red)
                }
                if let plan = engine.remotePlan {
                    Text(String(format: "%@ · %.1f GB · planned from %.1f MB of header", plan.file, Double(plan.sizeBytes) / 1e9, Double(plan.headerBytes) / 1e6))
                        .font(.caption2)
                        .foregroundStyle(Theme.muted)
                    ForEach(plan.options.filter { $0.fits ?? false }.prefix(8)) { option in
                        HStack {
                            Text(contextLabel(option.context_tokens)).frame(width: 52, alignment: .leading)
                            Text(option.precision.short).frame(width: 44, alignment: .leading)
                            Text(option.expert_share.map { String(format: "%.0f%% experts", $0 * 100) } ?? "all in RAM")
                            Spacer()
                            Text(option.decode_tokens_per_second.map { String(format: "~%.1f tok/s", $0) } ?? "—")
                        }
                        .font(.caption2.monospacedDigit())
                    }
                    if !plan.options.contains(where: { $0.fits ?? false }) {
                        Text("Nothing fits this phone’s memory.").font(.caption2).foregroundStyle(Theme.red)
                    }
                }
            }
            .padding(.top, 6)
        }
        .font(.caption)
    }
}
