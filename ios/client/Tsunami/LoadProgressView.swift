import SwiftUI

// The App Store build keeps only `contextLabel`: the rest of this file is an older plan screen that
// nothing opens any more.
#if !APP_STORE
/// A numbered step that can be collapsed to one line. The header always shows the
/// step's status and a one-line summary; the body holds the details.
struct CollapsibleStep<Content: View>: View {
    let number: String
    let title: String
    let status: StepStatus
    let summary: String
    @Binding var isExpanded: Bool
    @ViewBuilder var content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.snappy(duration: 0.22)) { isExpanded.toggle() }
            } label: {
                HStack(alignment: .center, spacing: 10) {
                    status.icon
                        .font(.title3)
                        .frame(width: 26)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(number.isEmpty ? title : "\(number). \(title)")
                            .font(.headline)
                            .foregroundStyle(.primary)
                        if !summary.isEmpty, !isExpanded {
                            Text(summary)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                    }
                    Spacer(minLength: 4)
                    Image(systemName: "chevron.down")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.tertiary)
                        .rotationEffect(.degrees(isExpanded ? 0 : -90))
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                VStack(alignment: .leading, spacing: 12) {
                    content()
                }
                .padding(.top, 12)
                .transition(.opacity)
            }
        }
        .padding(14)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 14))
    }
}

enum StepStatus: Equatable {
    case pending, running, done, failed

    @ViewBuilder var icon: some View {
        switch self {
        case .pending:
            Image(systemName: "circle.dashed").foregroundStyle(.secondary)
        case .running:
            ProgressView().controlSize(.small)
        case .done:
            Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.text)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.muted)
        }
    }
}

/// The engine's load phases, live: what is running now, what was already cached,
/// and how long each took, with the engine's own log underneath.
struct LoadPhasesView: View {
    @ObservedObject var engine: EngineController
    var showLog: Bool = true
    @State private var logExpanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if engine.phases.isEmpty, engine.state == "loading" {
                ProgressView().progressViewStyle(.linear).tint(Theme.text)
            }
            ForEach(engine.phases) { phase in
                PhaseRow(phase: phase, startedAt: engine.phaseStarted[phase.key])
            }
            if let plan = engine.loadPlan {
                LoadPlanView(plan: plan)
            }
            if engine.state == "error", let err = engine.errorMessage {
                ExpandableText(text: err, lines: 3)
                    .foregroundStyle(Theme.red)
            }
            if engine.state != "loading", let secs = engine.loadSeconds, !engine.phases.isEmpty {
                Text("Total \(formatDuration(secs))")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.tertiary)
            }
            if showLog, !engine.engineLog.isEmpty {
                DisclosureGroup(isExpanded: $logExpanded) {
                    EngineLogView(lines: engine.engineLog)
                } label: {
                    Label("Engine log", systemImage: "terminal")
                        .font(.caption.weight(.medium))
                }
            }
        }
    }
}

struct PhaseRow: View {
    let phase: LoadPhase
    var startedAt: Date? = nil

    private var failed: Bool { phase.state == "failed" }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 10) {
                icon.frame(width: 14)
                Text(phase.title.components(separatedBy: " (").first ?? phase.title)
                    .font(.subheadline)
                    .foregroundStyle(phase.state == "pending" ? Theme.faint : Theme.text)
                Spacer()
                timing
            }
            if phase.state == "running" {
                // A bar, never streaming text: the step's own progress, or an
                // indeterminate sweep while it reports none.
                Group {
                    if let p = phase.progress {
                        ProgressView(value: p)
                    } else {
                        ProgressView().progressViewStyle(.linear)
                    }
                }
                .tint(Theme.text)
                .padding(.leading, 24)
            }
            if failed, !phase.detail.isEmpty {
                ExpandableText(text: phase.detail, lines: 2)
                    .foregroundStyle(Theme.red)
                    .padding(.leading, 24)
            }
        }
    }

    @ViewBuilder private var timing: some View {
        if phase.state == "running", let startedAt {
            TimelineView(.periodic(from: .now, by: 1)) { context in
                Text("\(Int(context.date.timeIntervalSince(startedAt)))s")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.muted)
                    .contentTransition(.numericText())
            }
        } else if phase.state == "cached" {
            Text("saved").font(.caption2).foregroundStyle(Theme.text)
        } else if phase.state == "done" || failed {
            Text(formatDuration(phase.seconds))
                .font(.caption2.monospacedDigit())
                .foregroundStyle(Theme.muted)
        }
    }

    /// Dots, not spinners: the card's header carries the one spinner on screen.
    @ViewBuilder private var icon: some View {
        switch phase.state {
        case "running": Circle().fill(Theme.text).frame(width: 8, height: 8)
        case "done", "cached": Image(systemName: "checkmark").font(.caption2.weight(.bold)).foregroundStyle(Theme.text)
        case "failed": Image(systemName: "xmark").font(.caption2.weight(.bold)).foregroundStyle(Theme.red)
        default: Circle().stroke(Theme.faint, lineWidth: 1).frame(width: 8, height: 8)
        }
    }
}

/// Long text cut to a few lines, with "Show more".
struct ExpandableText: View {
    let text: String
    var lines: Int = 3
    @State private var expanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(text)
                .font(.caption)
                .lineLimit(expanded ? nil : lines)
                .textSelection(.enabled)
            if text.count > 160 {
                Button(expanded ? "Show less" : "Show more") { expanded.toggle() }
                    .font(.caption2.weight(.semibold))
            }
        }
    }
}

struct EngineLogView: View {
    let lines: [String]

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(Array(lines.enumerated()), id: \.offset) { idx, line in
                        Text(line)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .id(idx)
                    }
                }
                .padding(8)
            }
            .frame(height: 170)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 8))
            .onAppear { proxy.scrollTo(lines.count - 1, anchor: .bottom) }
            .onChange(of: lines.count) { _, n in proxy.scrollTo(n - 1, anchor: .bottom) }
        }
    }
}

func formatDuration(_ seconds: Double) -> String {
    if seconds < 1 { return String(format: "%.0f ms", seconds * 1000) }
    if seconds < 60 { return String(format: "%.1f s", seconds) }
    let m = Int(seconds) / 60
    let s = Int(seconds) % 60
    return "\(m)m \(s)s"
}

/// Magnitude's plan: what fits in this app's memory, and where the weights live.
struct LoadPlanView: View {
    let plan: LoadPlanInfo
    var onPickContext: ((Int) -> Void)? = nil

    private func gb(_ b: UInt64) -> String { String(format: "%.2f GB", Double(b) / 1e9) }
    private func pct(_ x: Double) -> String { String(format: "%.0f%%", x * 100) }
    private var totalWeights: UInt64 { plan.resident_weight_bytes + plan.ssd_weight_bytes }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            MemoryBar(
                budget: max(plan.budget_bytes, plan.required_bytes),
                parts: [
                    ("Weights", plan.weights_bytes, Theme.weightsPart),
                    ("Context", plan.context_bytes, Theme.contextPart),
                    ("Other", plan.overhead_bytes, Theme.otherPart),
                ]
            )
            HStack(spacing: 6) {
                if plan.fits {
                    Text("\(contextLabel(plan.context_tokens)) context")
                    if let tps = plan.decode_tokens_per_second {
                        Text("·")
                        Text(String(format: "~%.1f tok/s", tps))
                    }
                    if let share = plan.expert_share {
                        Text("·")
                        Text("\(pct(share)) experts in RAM")
                    }
                } else {
                    Text("\(gb(plan.deficit_bytes)) short").foregroundStyle(Theme.over)
                }
                Spacer()
                InfoTip(lines: details)
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
        }
    }

    private var details: [String] {
        var lines: [String] = []
        let codec = (plan.kv_codec ?? "").lowercased()
        let precision: KVPrecision? = codec.contains("dense") ? .dense
            : KVPrecision.allCases.first { $0 != .dense && codec.contains($0.short.lowercased()) }
        lines.append("Uses \(gb(plan.required_bytes)) of \(gb(plan.budget_bytes)) this app may use")
        lines.append("Context \(plan.context_tokens.formatted()) tokens\(precision.map { " · KV \($0.title)" } ?? ""): \(gb(plan.context_bytes))")
        if totalWeights > 0 {
            lines.append("Weights in RAM \(gb(plan.resident_weight_bytes)) of \(gb(totalWeights)); the rest stream from SSD")
        }
        if let slots = plan.expert_slots { lines.append("\(slots) expert slots") }
        lines.append("Other (GPU buffers, load staging): \(gb(plan.overhead_bytes))")
        if !plan.fits { lines.append("iOS gives each app one memory limit; closing apps doesn’t raise it") }
        return lines
    }
}

/// A small (i) that shows a few lines of explanation in a popover.
struct InfoTip: View {
    let lines: [String]
    init(_ text: String) { lines = [text] }
    init(lines: [String]) { self.lines = lines }
    @State private var shown = false

    var body: some View {
        Button { shown = true } label: {
            Image(systemName: "info.circle")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .buttonStyle(.plain)
        .popover(isPresented: $shown) {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(lines, id: \.self) { line in
                    Text(line).font(.caption).fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(12)
            .frame(maxWidth: 300, alignment: .leading)
            .presentationCompactAdaptation(.popover)
        }
    }
}

#endif

/// Context sizes are powers of two: 262,144 tokens is 256K (2^18), the same
/// number some models write as "262K".
func contextLabel(_ tokens: Int) -> String {
    tokens >= 1 << 20 ? "\(tokens >> 20)M" : "\(tokens >> 10)K"
}

#if !APP_STORE

/// Plan: estimates on top, the memory budget, then KV precision, context and
/// experts with − / +. A step that would not fit is disabled.
struct LoadOptionsView: View {
    @ObservedObject var engine: EngineController
    let variant: ModelVariant
    /// For adding the DFlash2 drafter from here (nil: no Add control).
    var downloads: DownloadManager? = nil
    /// Load with these settings and go to the chat.
    var onUse: ((ModelVariant) -> Void)? = nil

    @State private var kv: KVPrecision = .k8v4
    @State private var drafter: String = "none"
    @State private var context: Int = 1 << 15
    @State private var slots: Int = 0
    @State private var configured = false
    @State private var naming = false
    @State private var profileName = ""
    @State private var profilePages = 1

    private var rows: [PlanChoice] { engine.allOptions }
    private func row(_ c: Int, _ p: KVPrecision, _ d: String? = nil) -> PlanChoice? {
        let d = d ?? drafter
        return rows.first { $0.context_tokens == c && $0.precision == p && $0.drafterName == d }
            ?? rows.first { $0.context_tokens == c && $0.precision == p && $0.drafter == nil }
    }
    private var drafters: [String] {
        let present = Set(rows.map(\.drafterName))
        return ["none", "mtp", "dflash2"].filter { present.contains($0) }
    }
    private func drafterTitle(_ d: String) -> String {
        switch d { case "mtp": return "Built-in MTP head"; case "dflash2": return "DFlash2 drafter"; default: return "None" }
    }
    private var current: PlanChoice? { row(context, kv) }
    /// Standard lengths from 32K up (smaller ones only if nothing larger fits).
    private var contexts: [Int] {
        Array(Set(rows.map(\.context_tokens))).sorted()
    }
    /// Fewer bits first, so + raises precision.
    /// What the Metal backend runs (rotated K4/V4 is not one of them).
    private let precisions: [KVPrecision] = KVPrecision.allCases
    private var recommended: PlanChoice? { engine.choices.first { $0.key == "balanced" } ?? engine.choices.first }
    private var budget: UInt64 { current?.budget_bytes ?? rows.first?.budget_bytes ?? 0 }

    private func fits(_ c: Int, _ p: KVPrecision, _ d: String? = nil) -> Bool { row(c, p, d)?.fits ?? false }
    private func fitSlots(_ r: PlanChoice) -> Int { Int(r.expert_slots ?? r.floor_slots ?? 0) }
    private func memory(_ r: PlanChoice, _ s: Int) -> UInt64 { (r.fits ?? true) ? r.memory(slots: s) : r.required_bytes }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if rows.isEmpty {
                HStack(spacing: 8) {
                    if engine.isPlanning { ProgressView().controlSize(.small) }
                    Text(engine.isPlanning ? "Planning with Magnitude…" : "No plan yet")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                }
            } else {
                configurator
            }
            if let err = engine.planError {
                ExpandableText(text: err, lines: 2).foregroundStyle(Theme.red)
            }
        }
        .onChange(of: engine.allOptions) { _, _ in
            if let recommended { select(recommended) }
        }
        .onAppear {
            engine.restorePlan(for: variant)
            if let recommended, !configured { select(recommended) }
            if engine.allOptions.isEmpty, !engine.isBusy, ModelCatalog.isDownloaded(variant) {
                engine.planChoices(variant: variant)
            }
        }
    }

    private func select(_ choice: PlanChoice) {
        drafter = choice.drafterName
        kv = choice.precision
        context = choice.context_tokens
        slots = fitSlots(choice)
        configured = true
    }

    @ViewBuilder private var configurator: some View {
        let r = current
        let mem = r.map { memory($0, slots) } ?? 0
        let over = mem > budget ? mem - budget : 0
        let experts = Int(r?.experts_per_layer ?? 0)
        VStack(alignment: .leading, spacing: 10) {
            quickOptions

            // Estimates
            HStack(spacing: 4) {
                Text("(estimate)").foregroundStyle(.secondary)
                if over == 0, let r, let d = r.decode(slots: slots) {
                    Text(String(format: "%.1f tok/s decode", d)).fontWeight(.semibold)
                }
                if over == 0, let p = engine.prefillEstimate {
                    Text(",")
                    Text(String(format: "%.1f tok/s prefill", p.tokensPerSecond(slots: slots, experts: experts))).fontWeight(.semibold)
                }
                if over > 0 {
                    Text(String(format: "over budget by %.2f GB", Double(over) / 1e9)).foregroundStyle(Theme.over).fontWeight(.semibold)
                }
                Spacer()
                InfoTip(lines: estimateTip(r, experts: experts, over: over))
            }
            .font(.caption.monospacedDigit())

            BudgetBar(budget: budget, parts: budgetParts(r), over: over)

            if let downloads, let draft = variant.draft, !rows.isEmpty, !drafters.contains("dflash2") {
                DrafterAddRow(engine: engine, downloads: downloads, variant: variant, draft: draft)
            }

            if drafters.count > 1 {
                stepperRow(
                    title: "Drafting",
                    value: drafterTitle(drafter),
                    menu: drafters.map { d in (drafterTitle(d), fits(context, kv, d), { drafter = d; clamp() }) },
                    minusEnabled: neighbor(drafters, drafter, -1).map { fits(context, kv, $0) } ?? false,
                    plusEnabled: neighbor(drafters, drafter, 1).map { fits(context, kv, $0) } ?? false,
                    hint: drafter == "none" ? nil : (row(context, kv)?.decode_tokens_per_second).flatMap { with in
                        row(context, kv, "none")?.decode_tokens_per_second.map { without in
                            String(format: "%+.0f%% decode vs none", (with / max(without, 0.01) - 1) * 100)
                        }
                    },
                    minus: { if let d = neighbor(drafters, drafter, -1) { drafter = d; clamp() } },
                    plus: { if let d = neighbor(drafters, drafter, 1) { drafter = d; clamp() } }
                )
            }
            stepperRow(
                title: "KV cache precision",
                value: kv.label,
                menu: precisions.map { p in (p.title, fits(context, p), { kv = p; clamp() }) },
                minusEnabled: neighbor(precisions, kv, -1).map { fits(context, $0) } ?? false,
                plusEnabled: neighbor(precisions, kv, 1).map { fits(context, $0) } ?? false,
                hint: neighbor(precisions, kv, 1).flatMap { fits(context, $0) ? nil : "\($0.label) doesn’t fit at \(contextLabel(context))" },
                minus: { if let p = neighbor(precisions, kv, -1) { kv = p; clamp() } },
                plus: { if let p = neighbor(precisions, kv, 1) { kv = p; clamp() } }
            )
            stepperRow(
                title: "Context length",
                value: contextLabel(context),
                menu: contexts.map { c in (contextLabel(c), fits(c, kv), { context = c; clamp() }) },
                minusEnabled: neighbor(contexts, context, -1).map { fits($0, kv) } ?? false,
                plusEnabled: neighbor(contexts, context, 1).map { fits($0, kv) } ?? false,
                hint: neighbor(contexts, context, 1).map { fits($0, kv) ? nil : "\(contextLabel($0)) doesn’t fit" } ?? "the model’s limit",
                minus: { if let c = neighbor(contexts, context, -1) { context = c; clamp() } },
                plus: { if let c = neighbor(contexts, context, 1) { context = c; clamp() } }
            )
            if let r, r.fits ?? false {
                let lo = Int(r.floor_slots ?? 0)
                let hi = Int(r.max_slots ?? r.expert_slots ?? 0)
                stepperRow(
                    title: "Experts kept in memory",
                    value: "\(slots) (\(experts > 0 ? slots * 100 / experts : 0)%)",
                    menu: stride(from: lo, through: hi, by: max((hi - lo) / 8, 1)).map { s in
                        ("\(s) of \(experts) per layer", memory(r, s) <= budget, { slots = s })
                    },
                    minusEnabled: slots > lo,
                    plusEnabled: slots < hi && memory(r, slots + 1) <= budget,
                    hint: slots <= lo
                        ? "the minimum the engine allows"
                        : (slots >= hi ? "every expert is in memory" : (memory(r, slots + 1) > budget ? "no room for more" : nil)),
                    minus: { slots = max(lo, slots - 1) },
                    plus: { if slots < hi && memory(r, slots + 1) <= budget { slots += 1 } }
                )
            }

            if !engine.profiles.isEmpty {
                let ranked = rankedProfiles
                let shown = ranked.prefix(profilePages * 5)
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(Array(shown)) { profile in
                            Button {
                                engine.use(profile)
                                if drafters.contains(profile.drafter) { drafter = profile.drafter }
                                kv = KVPrecision(rawValue: profile.kvCodec) ?? .k8v4
                                context = profile.contextTokens
                                if let s = profile.expertSlots { slots = s } else if let r = current { slots = fitSlots(r) }
                                TsunamiStore.shared.setDefaultProfile(profile.id, modelFileID: profile.modelFileID)
                                engine.profiles = TsunamiStore.shared.profiles(modelFileID: profile.modelFileID)
                            } label: {
                                HStack(spacing: 4) {
                                    if profile.isDefault { Image(systemName: "star.fill").font(.caption2) }
                                    Text(profile.name)
                                }
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(
                                    Capsule().fill(engine.activeProfileID == profile.id ? Theme.text.opacity(0.22) : Color.secondary.opacity(0.12))
                                )
                            }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button("Delete", role: .destructive) {
                                    TsunamiStore.shared.deleteProfile(profile.id)
                                    engine.profiles = TsunamiStore.shared.profiles(modelFileID: profile.modelFileID)
                                }
                            }
                        }
                        if ranked.count > shown.count {
                            Button("+\(min(5, ranked.count - shown.count)) more") { profilePages += 1 }
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(Theme.text)
                                .padding(.horizontal, 8)
                        }
                    }
                }
            }

            sweepSection

            HStack(spacing: 10) {
                Button {
                    profileName = "\(contextLabel(context)) · \(kv.short) · \(slots) experts"
                    naming = true
                } label: {
                    Text("Save profile").frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(r == nil || over > 0)
                Button {
                    guard let r else { return }
                    engine.apply(r, slots: slots)
                    engine.saveProfile(name: "\(contextLabel(context)) · \(kv.short) · \(slots) experts · \(drafterTitle(drafter))", variant: variant)
                    onUse?(variant)
                } label: {
                    Text("Use profile").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(Theme.text)
                .disabled(r == nil || over > 0 || engine.isBusy)
            }
            .controlSize(.large)
            .alert("Save profile", isPresented: $naming) {
                TextField("Name", text: $profileName)
                Button("Save") {
                    if let r { engine.apply(r, slots: slots) }
                    let name = profileName.trimmingCharacters(in: .whitespaces)
                    engine.saveProfile(name: name.isEmpty ? "Profile" : name, variant: variant)
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("Saves context, KV precision and experts for \(variant.quantLabel). It becomes what loads by default.")
            }
        }
    }

    /// Magnitude's three ready-made settings; tap one to set every control to it.
    @ViewBuilder private var quickOptions: some View {
        if !engine.choices.isEmpty {
            HStack(spacing: 6) {
                ForEach(engine.choices) { choice in
                    let on = choice.context_tokens == context && choice.precision == kv
                        && choice.drafterName == drafter && slots == fitSlots(choice)
                    Button { withAnimation(.snappy(duration: 0.2)) { select(choice) } } label: {
                        VStack(spacing: 2) {
                            Text(choice.title).font(.caption.weight(.semibold))
                            Text("\(contextLabel(choice.context_tokens)) · \(choice.decode_tokens_per_second.map { String(format: "%.1f", $0) } ?? "—") tok/s")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(Theme.muted)
                        }
                        .foregroundStyle(Theme.text)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                        .background(on ? Theme.text.opacity(0.18) : Theme.inset, in: RoundedRectangle(cornerRadius: 10))
                        .overlay(RoundedRectangle(cornerRadius: 10).stroke(on ? Theme.text : .clear, lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func estimateTip(_ r: PlanChoice?, experts: Int, over: UInt64) -> [String] {
        var lines = [
            "Decode: Magnitude’s estimate from this phone’s GPU and SSD measurements at this expert count.",
            "Prefill: Magnitude’s estimate at the recommended setting, scaled by how many experts must be read from SSD.",
            "Budget: what iOS lets this app use, less a 0.5 GB safety margin.",
        ]
        if over == 0, let r, let d = r.decode(slots: slots), d > 0 {
            let prefill = engine.prefillEstimate?.tokensPerSecond(slots: slots, experts: experts)
            let seconds = (prefill.map { 1000 / max($0, 0.1) } ?? 0) + 300 / d
            lines.append("A 1K-token prompt and 300-token reply: about \(formatDuration(seconds)).")
        }
        return lines
    }

    /// Saved profiles, the default first, then by estimated decode speed.
    private var rankedProfiles: [TsunamiStore.Profile] {
        func speed(_ p: TsunamiStore.Profile) -> Double {
            guard let r = row(p.contextTokens, KVPrecision(rawValue: p.kvCodec) ?? .k8v4, p.drafter) else { return 0 }
            return r.decode(slots: p.expertSlots ?? fitSlots(r)) ?? 0
        }
        return engine.profiles.sorted { a, b in
            a.isDefault != b.isDefault ? a.isDefault : speed(a) > speed(b)
        }
    }

    /// The settings a sweep tries: each drafter's three picks, plus the selected setting.
    private var sweepOptions: [PlanChoice] {
        var picked: [PlanChoice] = []
        let fitting = rows.filter { $0.fits ?? false }
        for d in drafters {
            let mine = fitting.filter { $0.drafterName == d }
            let fastest = mine.max { ($0.decode_tokens_per_second ?? 0) < ($1.decode_tokens_per_second ?? 0) }
            let longest = mine.max { $0.context_tokens < $1.context_tokens }
            for c in [fastest, longest].compactMap({ $0 }) where !picked.contains(where: { $0.key == c.key }) {
                picked.append(c)
            }
        }
        if let current, current.fits ?? false, !picked.contains(where: { $0.key == current.key }) { picked.append(current) }
        // Every KV precision at the selected context and drafter, 16-bit first: the quality reference.
        if let current {
            let codecs = fitting
                .filter { $0.context_tokens == current.context_tokens && $0.drafterName == current.drafterName }
                .sorted { ($0.kv_codec == "dense" ? 0 : 1) < ($1.kv_codec == "dense" ? 0 : 1) }
            for c in codecs where !picked.contains(where: { $0.key == c.key }) { picked.insert(c, at: 0) }
            if let dense = picked.firstIndex(where: { $0.kv_codec == "dense" }) { picked.insert(picked.remove(at: dense), at: 0) }
        }
        return picked
    }

    @ViewBuilder private var sweepSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Sweep").font(.caption.weight(.semibold)).foregroundStyle(Theme.muted)
                InfoTip(lines: [
                    "Loads each setting in turn, times a reply, and checks quality.",
                    "n/3: hidden codes found in a long prompt.",
                    "%: how much of the 16-bit KV reply a setting reproduces before diverging.",
                ])
                Spacer()
                if let p = engine.sweepProgress {
                    Text("\(p.done)/\(p.total)").font(.caption2.monospacedDigit()).foregroundStyle(Theme.muted)
                    Button("Stop") { engine.stopSweep() }.font(.caption2)
                } else {
                    Button("Run \(sweepOptions.count)") { engine.runSweep(variant: variant, options: sweepOptions) }
                        .font(.caption2.weight(.semibold))
                        .disabled(engine.isBusy || sweepOptions.isEmpty)
                }
            }
            ForEach(engine.sweepResults) { run in
                HStack {
                    Text(run.contextTokens.map { contextLabel($0) } ?? "—").frame(width: 44, alignment: .leading)
                    Text(run.kvCodec.flatMap { KVPrecision(rawValue: $0)?.short } ?? "—").frame(width: 40, alignment: .leading)
                    Text(run.drafter ?? "").frame(width: 48, alignment: .leading)
                    Spacer()
                    if run.outcome == "ready" {
                        Text(run.decodeTPS.map { String(format: "%.1f t/s", $0) } ?? "—")
                        Text(run.prefillTPS.map { String(format: "%.0f pf", $0) } ?? "")
                        if let hits = run.needleHits, let total = run.needleTotal {
                            Text("\(hits)/\(total)").foregroundStyle(hits == total ? Theme.text : Theme.red)
                        }
                        if let agreement = run.agreement {
                            Text(String(format: "%.0f%%", agreement * 100))
                                .foregroundStyle(agreement > 0.9 ? Theme.text : agreement > 0.5 ? Theme.muted : Theme.red)
                        }
                    } else {
                        Text(run.outcome).foregroundStyle(Theme.red)
                    }
                }
                .font(.caption2.monospacedDigit())
            }
        }
    }

    private func budgetParts(_ r: PlanChoice?) -> [(String, UInt64, Color)] {
        guard let r else { return [] }
        if !(r.fits ?? true) { return [("needed", r.required_bytes, Theme.red)] }
        var weights = (r.weights_outside_bank_bytes ?? 0) + UInt64(max(slots, 0)) * (r.slot_bytes ?? 0)
        let fixed = r.fixed_bytes ?? r.required_bytes
        let outside = r.weights_outside_bank_bytes ?? 0
        let other = fixed > outside + r.context_bytes ? fixed - outside - r.context_bytes : 0
        // The DFlash2 drafter's weights are part of the plan's weights; show them as their own part.
        var drafterBytes: UInt64 = 0
        if drafter == "dflash2", let draft = variant.draft {
            drafterBytes = min(weights, UInt64(max(draft.approxBytes, 0)))
            weights -= drafterBytes
        }
        var parts: [(String, UInt64, Color)] = [("weights", weights, Theme.weightsPart)]
        if drafterBytes > 0 { parts.append(("drafter", drafterBytes, Theme.drafterPart)) }
        parts.append(("context", r.context_bytes, Theme.contextPart))
        parts.append(("other", other, Theme.otherPart))
        return parts
    }

    private var isApplied: Bool {
        guard let r = current else { return false }
        let wanted: Int? = slots < fitSlots(r) ? slots : nil
        return engine.contextTokens == context && engine.kvPrecision == kv && engine.expertSlots == wanted
    }

    /// Keep the expert count within what the current row allows and fits.
    private func clamp() {
        guard let r = current, r.fits ?? false else { return }
        let lo = Int(r.floor_slots ?? 0)
        let fit = fitSlots(r)
        slots = max(lo, min(slots, fit))
        if slots == 0 { slots = fit }
    }

    private func neighbor<T: Equatable>(_ values: [T], _ current: T, _ delta: Int) -> T? {
        guard let i = values.firstIndex(of: current), values.indices.contains(i + delta) else { return nil }
        return values[i + delta]
    }

    private func stepperRow(
        title: String,
        value: String,
        menu: [(String, Bool, () -> Void)],
        minusEnabled: Bool,
        plusEnabled: Bool,
        hint: String? = nil,
        minus: @escaping () -> Void,
        plus: @escaping () -> Void
    ) -> some View {
        VStack(alignment: .trailing, spacing: 2) {
        HStack(spacing: 8) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Spacer(minLength: 4)
            Menu {
                ForEach(Array(menu.enumerated()), id: \.offset) { _, item in
                    Button(item.1 ? item.0 : "\(item.0) — over budget", action: item.2)
                        .disabled(!item.1)
                }
            } label: {
                Text(value)
                    .font(.caption.weight(.semibold).monospacedDigit())
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.secondary.opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
            }
            HStack(spacing: 0) {
                Button(action: minus) { Image(systemName: "minus").frame(width: 32, height: 26) }
                    .buttonRepeatBehavior(.enabled)
                    .disabled(!minusEnabled)
                Divider().frame(height: 16)
                Button(action: plus) { Image(systemName: "plus").frame(width: 32, height: 26) }
                    .buttonRepeatBehavior(.enabled)
                    .disabled(!plusEnabled)
            }
            .font(.caption.weight(.semibold))
            .buttonStyle(.plain)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 7))
        }
        if let hint {
            Text(hint).font(.caption2).foregroundStyle(Theme.faint)
        }
        }
    }
}

/// Memory parts stacked against the app's budget (the tick), with each part's
/// size below. Past the budget the bar turns red.
struct BudgetBar: View {
    let budget: UInt64
    let parts: [(String, UInt64, Color)]
    let over: UInt64

    private var total: UInt64 { parts.reduce(0) { $0 + $1.1 } }
    private func gb(_ b: UInt64) -> String { String(format: "%.2f", Double(b) / 1e9) }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            GeometryReader { geo in
                let scale = geo.size.width / CGFloat(max(max(total, budget), 1))
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 7).fill(Theme.inset)
                    HStack(spacing: 2) {
                        ForEach(Array(parts.enumerated()), id: \.offset) { _, part in
                            Rectangle()
                                .fill(over > 0 ? Theme.over.opacity(0.75) : part.2)
                                .frame(width: max(CGFloat(part.1) * scale - 2, 0))
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 7))
                    Rectangle()
                        .fill(Theme.text.opacity(0.55))
                        .frame(width: 1.5, height: 22)
                        .offset(x: CGFloat(budget) * scale - 0.75)
                }
            }
            .frame(height: 18)
            ViewThatFits(in: .horizontal) {
                legend(withBudget: true)
                legend(withBudget: false)
            }
            .font(.caption2.monospacedDigit())
        }
    }

    private func legend(withBudget: Bool) -> some View {
        HStack(spacing: 10) {
            ForEach(Array(parts.enumerated()), id: \.offset) { _, part in
                HStack(spacing: 4) {
                    Circle().fill(part.2).frame(width: 6, height: 6)
                    Text(part.0).foregroundStyle(Theme.muted)
                    Text(gb(part.1)).foregroundStyle(Theme.text)
                }
                .fixedSize()
            }
            Spacer(minLength: 0)
            if over > 0 {
                Text("\(gb(over)) GB over").foregroundStyle(Theme.over).fixedSize()
            } else if withBudget {
                Text("of \(gb(budget)) GB").foregroundStyle(Theme.faint).fixedSize()
            }
        }
    }
}

/// Add the DFlash2 drafter: download it if needed, then plan with it so the
/// Drafting row offers it with its speed change.
private struct DrafterAddRow: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    let variant: ModelVariant
    let draft: DraftSpec

    var body: some View {
        let _ = downloads.revision
        let onPhone = ModelCatalog.isDraftDownloaded(draft)
        let active = downloads.activeDownloads[draft.fileName]
        VStack(alignment: .trailing, spacing: 2) {
            HStack(spacing: 8) {
                Text("DFlash2 drafter").font(.caption).foregroundStyle(.secondary)
                InfoTip(lines: [
                    "A small model guesses a few tokens ahead and the big model checks them in one pass, so decode speeds up when the guesses land.",
                    "Takes \(draft.displaySize) of memory, shown as drafter in the bar.",
                ])
                Spacer(minLength: 4)
                if let active {
                    let frac = active.totalBytes > 0 ? Double(active.bytesWritten) / Double(active.totalBytes) : 0
                    ProgressView(value: frac).tint(Theme.text).frame(width: 70)
                    Text("\(Int(frac * 100))%").font(.caption2.monospacedDigit()).foregroundStyle(Theme.muted)
                } else if engine.isPlanning {
                    ProgressView().controlSize(.small)
                } else {
                    Button(onPhone ? "Add" : "Add · \(draft.displaySize)") {
                        if onPhone { engine.planChoices(variant: variant) } else { downloads.downloadDraft(draft) }
                    }
                    .font(.caption.weight(.semibold))
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(engine.isBusy)
                }
            }
            if let err = downloads.errors[draft.fileName] {
                Text(err).font(.caption2).foregroundStyle(Theme.red)
            }
        }
        .onChange(of: downloads.revision) { _, _ in
            if ModelCatalog.isDraftDownloaded(draft), !engine.isBusy { engine.planChoices(variant: variant) }
        }
    }
}

private struct MemoryBar: View {
    let budget: UInt64
    let parts: [(String, UInt64, Color)]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            GeometryReader { geo in
                HStack(spacing: 1) {
                    ForEach(Array(parts.enumerated()), id: \.offset) { _, part in
                        Rectangle()
                            .fill(part.2.gradient)
                            .frame(width: geo.size.width * CGFloat(Double(part.1) / Double(max(budget, 1))))
                    }
                    Spacer(minLength: 0)
                }
                .background(Color.secondary.opacity(0.15))
                .clipShape(RoundedRectangle(cornerRadius: 4))
            }
            .frame(height: 10)
            HStack(spacing: 10) {
                ForEach(Array(parts.enumerated()), id: \.offset) { _, part in
                    HStack(spacing: 3) {
                        Circle().fill(part.2).frame(width: 6, height: 6)
                        Text("\(part.0) \(String(format: "%.2f", Double(part.1) / 1e9))")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }
}
#endif
