import Foundation

/// What every setting of a model would take and give on this phone, worked out at once from
/// a few of the engine's own plans. Over 16 plans of Qwen4 35B on an iPhone 16 Pro Max the
/// worst error was 0.03 GB, and it was right every time about whether a setting fits.
struct SettingsTable: Sendable {
    /// One plan of the engine's, as `/api/model/table` sends it.
    struct Plan: Decodable, Sendable {
        let context_tokens: Int
        let kv_codec: String
        let fits: Bool
        let required_bytes: Double
        let context_bytes: Double
        let weights_bytes: Double
        let slot_bytes: Double
        let weights_outside_bank_bytes: Double
        let floor_slots: Int
        let experts_per_layer: Int
        let decode_tokens_per_second: Double?
        let decode_curve: [[Double]]

        var slots: Int { slot_bytes > 0 ? Int(((weights_bytes - weights_outside_bank_bytes) / slot_bytes).rounded()) : 0 }
        /// The weights every setting holds.
        var held: Double { slot_bytes > 0 ? weights_outside_bank_bytes : weights_bytes }
    }
    struct Answer: Decodable, Sendable {
        let contexts: [Int]
        let budget_bytes: Double
        let margin_bytes: Double
        let plans: [Plan]
        /// The automatic setting's context and precision.
        let automatic: [Plan]
    }

    /// What a setting takes, by part.
    struct Figures: Sendable {
        var weights: Double, experts: Double, context: Double, other: Double
        var required: Double { weights + experts + context + other }
    }

    let contexts: [Int]
    let budget: Double
    /// What no setting may take: the app's own needs.
    let margin: Double
    /// Experts per layer (0: the model is held whole), what one more takes, and the fewest,
    /// below which the engine's bank frees nothing.
    let experts: Int
    let perExpert: Double
    let fewest: Int
    let automatic: (context: Int, kv: KVPrecision)?
    let automaticSpeed: Double?
    /// Whether two contexts were planned, which the growth is read from.
    let isFitted: Bool
    private let curve: [(slots: Double, speed: Double)]
    /// Weights and context memory, each a line over the tokens kept.
    private let heldLine: (base: Double, each: Double), contextLine: (base: Double, each: Double)
    /// Everything else, by experts held, where there was room to spare.
    private let others: [(slots: Double, bytes: Double)]
    /// What the engine itself planned: its figures stand before the ones worked out.
    private var exact: [String: Figures] = [:]
    private var refused: Set<String> = []
    private var most: [String: Int] = [:]

    /// Bits a token keeps, with the scales and offsets beside them.
    private static func bits(_ kv: KVPrecision) -> Double { Double(kv == .dense ? 32 : kv.keyBits + kv.valueBits) + 4.6 }
    private static func name(_ context: Int, _ kv: KVPrecision, _ slots: Int) -> String { "\(context)|\(kv.rawValue)|\(slots)" }

    /// The line through `points`, by least squares; none where all stand at one place.
    private static func line(_ points: [(x: Double, y: Double)]) -> (base: Double, each: Double)? {
        let n = Double(points.count), mx = points.reduce(0) { $0 + $1.x } / n, my = points.reduce(0) { $0 + $1.y } / n
        let spread = points.reduce(0) { $0 + ($1.x - mx) * ($1.x - mx) }
        guard spread > 0 else { return nil }
        let each = points.reduce(0) { $0 + ($1.x - mx) * ($1.y - my) } / spread
        return (my - each * mx, each)
    }

    init?(_ answer: Answer) {
        let plans = answer.plans + answer.automatic
        guard let first = answer.automatic.first ?? plans.first(where: \.fits) ?? plans.first else { return nil }
        contexts = answer.contexts
        budget = answer.budget_bytes
        margin = answer.margin_bytes
        experts = first.slot_bytes > 0 ? first.experts_per_layer : 0
        perExpert = first.slot_bytes
        fewest = experts > 0 ? first.floor_slots : 0
        automatic = answer.automatic.first.map { ($0.context_tokens, KVPrecision(rawValue: $0.kv_codec) ?? .k8v4) }
        automaticSpeed = answer.automatic.first?.decode_tokens_per_second
        let points = first.decode_curve.compactMap { $0.count == 2 ? (slots: $0[0], speed: $0[1]) : nil }.sorted { $0.slots < $1.slots }
        curve = points.isEmpty ? first.decode_tokens_per_second.map { [(0, $0)] } ?? [] : points

        let known = plans.compactMap { plan in KVPrecision(rawValue: plan.kv_codec).map { (plan: plan, kv: $0) } }
        isFitted = Set(known.map(\.plan.context_tokens)).count > 1
        let kept = { (plan: Plan, kv: KVPrecision) in Double(plan.context_tokens) * Self.bits(kv) }
        // One plan only: as if 60% of its context's memory grew with the length.
        contextLine = Self.line(known.map { (kept($0.plan, $0.kv), $0.plan.context_bytes) })
            ?? (0.4 * first.context_bytes, 0.6 * first.context_bytes / max(Double(first.context_tokens) * Self.bits(KVPrecision(rawValue: first.kv_codec) ?? .k8v4), 1))
        heldLine = Self.line(known.map { (Double($0.plan.context_tokens), $0.plan.held) }) ?? (first.held, 0)
        let roomy = plans.filter { $0.required_bytes + answer.margin_bytes < answer.budget_bytes - 60e6 }
        func other(_ plan: Plan) -> Double { plan.required_bytes - plan.weights_bytes - plan.context_bytes }
        var bySlots: [Int: [Double]] = [:]
        for plan in roomy { bySlots[plan.slots, default: []].append(other(plan)) }
        if bySlots.isEmpty { bySlots[first.slots] = [other(first)] }
        others = bySlots.keys.sorted().map { slots in
            let all = bySlots[slots] ?? []
            return (slots: Double(slots), bytes: all.reduce(0, +) / Double(max(all.count, 1)))
        }

        for (plan, kv) in known {
            learn(plan.context_tokens, kv, slots: plan.slots, fits: plan.fits, required: plan.required_bytes, weights: plan.weights_bytes, context: plan.context_bytes)
        }
        for context in contexts {
            for kv in KVPrecision.allCases {
                // The most experts that fit; -1 where not even the fewest do.
                var slots = experts
                while slots >= fewest, figures(context, kv, slots: slots).required + margin > budget { slots -= 1 }
                most["\(context)|\(kv.rawValue)"] = slots >= fewest ? slots : -1
            }
        }
    }

    /// The engine's own plan of a setting: from now on its figures are shown for it.
    mutating func learn(_ context: Int, _ kv: KVPrecision, slots: Int, fits: Bool, required: Double, weights: Double, context used: Double) {
        let name = Self.name(context, kv, slots), bank = Double(slots) * perExpert
        exact[name] = Figures(weights: weights - bank, experts: bank, context: used, other: max(required - weights - used, 0))
        if !fits {
            refused.insert(name)
            let at = "\(context)|\(kv.rawValue)"
            if let known = most[at] { most[at] = slots <= fewest ? -1 : min(known, slots - 1) }
        }
    }

    func figures(_ context: Int, _ kv: KVPrecision, slots: Int) -> Figures {
        if let known = exact[Self.name(context, kv, slots)] { return known }
        let weights = heldLine.base + heldLine.each * Double(context), bank = Double(slots) * perExpert
        let used = contextLine.base + contextLine.each * Double(context) * Self.bits(kv)
        // A larger bank needs less beside it. Where room is short the engine makes do with
        // less still, down to about three experts' worth, and more the more it holds.
        let s = Double(slots), low = others.last { $0.slots <= s } ?? others[0], high = others.first { $0.slots >= s }
        let eased: Double = if let high, high.slots > low.slots {
            low.bytes + (high.bytes - low.bytes) * (s - low.slots) / (high.slots - low.slots)
        } else { low.bytes - 0.2 * perExpert * (s - low.slots) }
        let least = others[0].bytes - 3.1 * perExpert - 0.36 * perExpert * Double(slots - fewest)
        let other = min(eased, max(least, budget - margin - weights - bank - used))
        return Figures(weights: weights, experts: bank, context: used, other: max(other, 0))
    }

    /// The most experts this context and precision leave room for; none where it does not fit.
    func mostExperts(_ context: Int, _ kv: KVPrecision?) -> Int? { kv.flatMap { most["\(context)|\($0.rawValue)"] }.flatMap { $0 < 0 ? nil : $0 } }
    func fits(_ context: Int, _ kv: KVPrecision?) -> Bool { mostExperts(context, kv) != nil }
    /// The largest context up to `context` that there is room for, and as many of the experts asked for as fit beside it.
    func fitted(context: Int, _ kv: KVPrecision, slots: Int) -> (context: Int, slots: Int) {
        let context = fits(context, kv) ? context : contexts.last { $0 <= context && fits($0, kv) } ?? contexts.first { fits($0, kv) } ?? context
        return (context, experts > 0 ? min(max(slots, fewest), mostExperts(context, kv) ?? fewest) : slots)
    }
    func isRefused(_ context: Int, _ kv: KVPrecision, slots: Int) -> Bool { refused.contains(Self.name(context, kv, slots)) }

    func speed(_ slots: Int) -> Double? {
        guard let first = curve.first, let last = curve.last else { return nil }
        let x = Double(slots)
        if x <= first.slots { return first.speed }
        guard let up = curve.firstIndex(where: { $0.slots >= x }) else { return last.speed }
        let (a, b) = (curve[up - 1], curve[up])
        return a.speed + (b.speed - a.speed) * (x - a.slots) / max(b.slots - a.slots, 1)
    }
}

/// The profile page's state: the setting on its controls, the profiles, and the plan of the
/// chosen setting. The page watches this and not the engine, which changes all the time.
@MainActor
final class ProfileSettings: ObservableObject {
    enum Plan { case working, done, refused }
    enum Saving { case save, saveAsDefault }

    /// The model at the quant on the controls.
    @Published private(set) var model: ModelVariant
    private let engine: EngineController
    private let speeds: SpeedEstimates
    private let downloads: DownloadManager

    /// What each quant's settings take, from when its header has been planned.
    @Published private var tables: [String: SettingsTable] = [:]
    private(set) var table: SettingsTable? {
        get { tables[model.id] }
        set { tables[model.id] = newValue }
    }
    @Published private(set) var failed = false
    /// Every quant of the model, smallest first: those known here, then all that its repository has.
    @Published private(set) var quants: [ModelVariant] = []
    /// The quants are being planned one after another, to go from one to the next at once.
    @Published private(set) var isPlanningQuants = false
    @Published private(set) var key = 8
    @Published private(set) var value = 4
    @Published private(set) var context = 65536
    @Published private(set) var slots = 0
    @Published private(set) var drafterChoice: String = "none"
    /// The quants with a row of their own, and their profiles.
    @Published private(set) var rows: [QuantProfiles] = []
    var profiles: [TsunamiStore.Profile] { rows.flatMap(\.profiles) }
    /// The profile on the controls; none for Default, or for the draft.
    @Published private(set) var selected: TsunamiStore.Profile?
    /// A profile not saved yet, by name.
    @Published private(set) var draft: String?
    @Published private(set) var plan = Plan.working
    /// Save was tapped before the plan was ready.
    @Published private(set) var waiting: Saving?
    /// Saved: the page can close.
    @Published private(set) var isFinished = false

    private struct Setting: Equatable { let quant: String, kv: KVPrecision, context: Int, slots: Int, drafter: String }
    private var loaded: Setting?
    /// The context and experts asked for: a quant with less room takes less, and the next one is asked for these again.
    private var wanted = (context: 65536, slots: 0)
    private var planning: Task<Void, Never>?
    private var fitting: Task<Void, Never>?
    private var exploring: Task<Void, Never>?

    init(subject: ProfileEditor.Subject, engine: EngineController, speeds: SpeedEstimates, downloads: DownloadManager) {
        model = subject.model
        self.engine = engine
        self.speeds = speeds
        self.downloads = downloads
        selected = subject.profile
        readRows()
        quants = known
        if let profile = subject.profile { put(profile) }
        open(isNew: subject.isNew)
        exploring = Task { await planQuants() }
    }

    private var known: [ModelVariant] {
        ModelCatalog.variants.filter { $0.repository == model.repository }.sorted { $0.approxBytes < $1.approxBytes }
    }

    private func readRows() {
        let here = known.filter(ModelCatalog.isDownloaded)
        rows = engine.groups(here).first { $0.id == model.repository }?.quants ?? []
    }

    /// Bring the table of the quant on the controls, and fit the setting to it.
    private func open(isNew: Bool = false) {
        fitting?.cancel()
        planning?.cancel()
        plan = .working
        failed = false
        let quant = model
        fitting = Task {
            let read = await makeTable(of: quant)
            guard !Task.isCancelled else { return }
            tables[quant.id] = read
            // Another one was picked meanwhile: this is only kept.
            guard model.id == quant.id else { return }
            guard read != nil else { return failed = true }
            if draft != nil {
                settle()
                planSoon(after: 0)
            } else {
                choose(selected, of: quant)
            }
            if isNew { addProfile() }
            await fitTable()
        }
    }

    // MARK: the setting

    var drafterBytes: Double { drafterChoice == "dflash2" ? Double(model.draft?.approxBytes ?? 0) : 0 }
    var drafterFits: Bool {
        guard let table, let figures, let spec = model.draft else { return false }
        return DrafterBudget.fits(budget: table.budget, margin: table.margin, baseUsed: figures.required, drafter: Double(spec.approxBytes))
    }
    var kv: KVPrecision { KVPrecision(key: key, value: value) ?? .k8v4 }
    var figures: SettingsTable.Figures? { table?.figures(context, kv, slots: slots) }
    /// How far the setting goes past what it may take; none where it fits.
    var over: Double? {
        guard let table, let figures else { return nil }
        let past = -DrafterBudget.freeBytes(budget: table.budget, margin: table.margin, baseUsed: figures.required, drafter: drafterBytes)
        return past > 0 || plan == .refused ? max(past, 0) : nil
    }
    var speed: Double? { table?.speed(slots).map { engine.corrected($0, streamed: (table?.experts ?? 0) > 0) } }
    private var setting: Setting { Setting(quant: model.id, kv: kv, context: context, slots: slots, drafter: drafterChoice) }
    private var isChanged: Bool { setting != loaded }

    /// The next context that fits in this direction, whatever experts it leaves room for.
    func nextContext(_ up: Bool) -> Int? {
        guard let table, let at = table.contexts.firstIndex(of: context) else { return nil }
        let way = up ? Array(table.contexts[(at + 1)...]) : table.contexts[..<at].reversed()
        return way.first { table.fits($0, kv) }
    }
    var canAddExpert: Bool { slots < (table?.mostExperts(context, kv) ?? 0) }
    var canDropExpert: Bool { slots > (table?.fewest ?? 0) }
    func fits(_ kv: KVPrecision?) -> Bool { table?.fits(context, kv) ?? false }

    func step(context up: Bool) { if let next = nextContext(up) { change { context = next } } }
    func step(experts by: Int) { change { slots += by } }
    func set(_ kv: KVPrecision) {
        change {
            key = kv.keyBits
            value = kv.valueBits
        }
    }
    func setDrafter(_ choice: String) {
        guard choice == "none" || (choice == "dflash2" && model.draft != nil) else { return }
        change { drafterChoice = choice }
    }

    /// The same setting at another quant, or as much of it as that one has room for.
    func set(quant: ModelVariant) {
        guard quant.id != model.id else { return }
        let asked = wanted
        change {
            model = quant
            if model.draft == nil { drafterChoice = "none" }
            (context, slots) = asked
            settle()
        }
        wanted = asked
        if table == nil { open() }
    }

    /// The largest context up to the one asked for that this quant has room for, and its experts.
    private func settle() {
        guard let table else { return }
        (context, slots) = table.fitted(context: wanted.context, kv, slots: wanted.slots)
    }

    private func change(_ edit: () -> Void) {
        fitting?.cancel()
        edit()
        clamp()
        wanted = (context, slots)
        // Default is never altered: changing it starts a profile.
        if isChanged, selected == nil, draft == nil { draft = freshName }
        waiting = nil
        planSoon(after: 1)
    }

    /// Experts give way where the setting has no room for them.
    private func clamp() {
        guard let table, table.experts > 0 else { return }
        slots = min(max(slots, table.fewest), table.mostExperts(context, kv) ?? table.fewest)
    }

    private func put(_ profile: TsunamiStore.Profile) {
        let precision = KVPrecision(rawValue: profile.kvCodec) ?? .k8v4
        key = precision.keyBits
        value = precision.valueBits
        context = profile.contextTokens
        slots = profile.expertSlots ?? table?.fewest ?? 0
        drafterChoice = profile.drafter == "dflash2" && model.draft != nil ? "dflash2" : "none"
        wanted = (context, slots)
    }

    // MARK: profiles

    /// The quant a profile is for.
    func quant(of profile: TsunamiStore.Profile) -> ModelVariant { rows.first { $0.profiles.contains { $0.id == profile.id } }?.quant ?? model }

    func choose(_ profile: TsunamiStore.Profile?, of quant: ModelVariant) {
        draft = nil
        waiting = nil
        selected = profile
        model = quant
        if let profile {
            put(profile)
        } else if let automatic = table?.automatic {
            key = automatic.kv.keyBits
            value = automatic.kv.valueBits
            context = automatic.context
            slots = table?.fewest ?? 0
            drafterChoice = "none"
        }
        clamp()
        wanted = (context, slots)
        loaded = setting
        if table == nil { open() } else { planSoon(after: 0) }
    }

    /// A new profile, from Default's setting.
    func addProfile() {
        choose(nil, of: ModelCatalog.isDownloaded(model) ? model : rows.first(where: \.isHere)?.quant ?? model)
        draft = freshName
    }

    private var freshName: String { Self.free("New profile", first: "New profile", in: profiles.map(\.name)) }
    private static func free(_ base: String, first: String? = nil, in taken: [String]) -> String {
        ([first].compactMap { $0 } + (2...99).map { "\(base) \($0)" }).first { !taken.contains($0) } ?? base
    }

    /// A saved copy of this profile (none: Default, or the draft), chosen.
    func copy(_ profile: TsunamiStore.Profile?, isDraft: Bool) {
        if !isDraft { choose(profile, of: profile.map(quant(of:)) ?? model) }
        let name = Self.free(profile?.name ?? (isDraft ? draft : nil) ?? "Default", in: profiles.map(\.name) + [draft].compactMap { $0 })
        guard let made = store(name, replacing: nil, makeDefault: false) else { return }
        choose(made, of: model)
    }

    func rename(_ profile: TsunamiStore.Profile?, to name: String) {
        let name = name.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return }
        if let profile { engine.rename(profile, to: name) } else { draft = name }
        readRows()
        if let id = selected?.id { selected = profiles.first { $0.id == id } }
    }

    func delete(_ profile: TsunamiStore.Profile?) {
        guard let profile else { return choose(nil, of: model) }
        let quant = quant(of: profile)
        engine.deleteProfile(profile)
        readRows()
        if profile.isDefault { engine.defaultProfileChanged(of: quant) }
        if selected?.id == profile.id { choose(nil, of: rows.first(where: \.isHere)?.quant ?? model) }
    }

    /// Save once the setting's plan is there; refused, it is not saved.
    func save(_ how: Saving) {
        switch plan {
        case .working: waiting = how
        case .refused: waiting = nil
        case .done: finish(how)
        }
    }

    /// The quant on the controls is neither on the phone nor on its way.
    var needsDownload: Bool {
        if ModelCatalog.isDownloaded(model) { return false }
        switch downloads.stage(of: model) {
        case .stopped, nil: return true
        default: return false
        }
    }

    private func finish(_ how: Saving) {
        waiting = nil
        let downloading = needsDownload
        var makesDefault = how == .saveAsDefault
        if let name = draft ?? (isChanged ? selected?.name : nil) {
            let replaced = draft == nil ? selected : nil
            // A default profile moved to another quant stays the default.
            if let replaced, replaced.isDefault, quant(of: replaced).id != model.id { makesDefault = true }
            let made = store(name, replacing: replaced, makeDefault: makesDefault || replaced?.isDefault == true)
            draft = nil
            selected = made
            loaded = setting
        } else if how == .save, !downloading {
            return isFinished = true
        }
        if makesDefault { engine.makeDefault(selected, of: model) }
        if downloading { downloads.download(variant: model) }
        if how == .saveAsDefault || downloading { isFinished = true }
    }

    private func store(_ name: String, replacing old: TsunamiStore.Profile?, makeDefault: Bool) -> TsunamiStore.Profile? {
        let made = engine.saveProfile(
            of: model, name: name, context: context, kv: kv, slots: (table?.experts ?? 0) > 0 ? slots : nil,
            weightCap: weightCap, drafter: drafterChoice, replacing: old, makeDefault: makeDefault)
        readRows()
        return made
    }

    var weightCap: UInt64? {
        guard let table, table.experts > 0 else { return nil }
        let figures = table.figures(context, kv, slots: slots)
        return UInt64(figures.weights + figures.experts)
    }

    // MARK: the engine's plans

    /// The plans already made for `quant`, and the table they give; none where it was never planned.
    private func readTable(of quant: ModelVariant) async -> SettingsTable? {
        guard let source = try? await quant.planningSource() else { return nil }
        var req = URLRequest(url: EngineController.baseURL.appendingPathComponent("api/model/table"))
        req.httpMethod = "POST"
        req.timeoutInterval = 300
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: source)
        let request = req
        // One read from Hugging Face is kept: reading it again would fetch its header again.
        let kept = ModelCatalog.isDownloaded(quant) ? nil : Self.keptTable(of: quant)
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

    private nonisolated static func table(_ data: Data) -> SettingsTable? {
        (try? JSONDecoder().decode(SettingsTable.Answer.self, from: data)).flatMap { SettingsTable($0) }
    }

    /// Where the table of a quant that is not on the phone is kept, for this build of the app.
    static let keptTables = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("quant-tables-\(AppBuild.id)", isDirectory: true)
    private static func keptTable(of quant: ModelVariant) -> URL {
        try? FileManager.default.createDirectory(at: keptTables, withIntermediateDirectories: true)
        return keptTables.appendingPathComponent(quant.fileName + ".json")
    }

    /// The table of `quant`, planning it first where it never was.
    private func makeTable(of quant: ModelVariant) async -> SettingsTable? {
        if let made = tables[quant.id] { return made }
        if !ModelCatalog.isDownloaded(quant), let data = try? Data(contentsOf: Self.keptTable(of: quant)), let kept = Self.table(data) { return kept }
        if let read = await readTable(of: quant) { return read }
        guard !Task.isCancelled, let estimate = await speeds.settle(quant), estimate.unsupported == nil else { return nil }
        if let read = await readTable(of: quant) { return read }
        // Its speed was known, but the engine has let go of the plan.
        guard !Task.isCancelled, await engine.plan(of: quant, context: estimate.context_tokens, kv: .k8v4, weightCap: nil) != nil else { return nil }
        return await readTable(of: quant)
    }

    /// What the setting on the controls would come to at `quant`: the context it has room for, and the speed.
    func figures(of quant: ModelVariant) -> (context: Int?, speed: Double?) {
        if quant.id == model.id { return (context, speed) }
        guard let table = tables[quant.id] else { return (nil, nil) }
        let fitted = table.fitted(context: wanted.context, kv, slots: wanted.slots)
        return (fitted.context, table.speed(fitted.slots).map { engine.corrected($0, streamed: table.experts > 0) })
    }

    /// Whether `quant` is known not to run on this phone.
    func isTooBig(_ quant: ModelVariant) -> Bool { speeds.estimates[quant.id].map { !$0.fits || $0.unsupported != nil } ?? false }
    func isPlanned(_ quant: ModelVariant) -> Bool { tables[quant.id] != nil || isTooBig(quant) }
    var plannedQuants: Int { quants.filter(isPlanned).count }

    /// Every other quant's table, the nearest in size first and one at a time: a quant picked meanwhile goes before them.
    private func planQuants() async {
        if let all = try? await HuggingFace.siblings(of: known), !Task.isCancelled {
            let more = known.filter { own in !all.contains { $0.id == own.id } }
            quants = (all + more).sorted { $0.approxBytes < $1.approxBytes }
        }
        isPlanningQuants = quants.count > 1
        defer { isPlanningQuants = false }
        let size = model.approxBytes
        for quant in quants.sorted(by: { abs($0.approxBytes - size) < abs($1.approxBytes - size) }) {
            // The setting on the controls comes first.
            while plan == .working, !failed, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(200)) }
            guard !Task.isCancelled else { return }
            if isPlanned(quant) || speeds.failed.contains(quant.id) { continue }
            let made = await makeTable(of: quant)
            guard !Task.isCancelled else { return }
            if tables[quant.id] == nil, let made { tables[quant.id] = made }
        }
    }

    /// With one context planned the others are guessed steeply: plan another, once.
    private func fitTable() async {
        guard let table, !table.isFitted, let base = table.automatic else { return }
        while plan == .working, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(300)) }
        guard !Task.isCancelled else { return }
        let quant = model
        let other = table.contexts.last { $0 <= base.context / 2 } ?? table.contexts.first { $0 > base.context }
        guard let other, await engine.plan(of: quant, context: other, kv: base.kv, weightCap: nil, background: false) != nil else { return }
        guard !Task.isCancelled, let read = await readTable(of: quant), !Task.isCancelled else { return }
        tables[quant.id] = read
        clamp()
    }

    /// Plan the setting on the controls once they have been still for `delay` seconds; a
    /// change before that, or while it runs, starts over.
    private func planSoon(after delay: Double) {
        planning?.cancel()
        plan = .working
        guard table != nil else { return }
        planning = Task {
            try? await Task.sleep(for: .seconds(delay))
            guard !Task.isCancelled else { return }
            let (model, context, kv, slots) = (model, context, kv, slots)
            let made = await engine.plan(of: model, context: context, kv: kv, weightCap: weightCap)
            guard !Task.isCancelled else { return }
            // The bar takes the plan's own figures, whether it fits or not.
            if let made {
                table?.learn(context, kv, slots: slots, fits: made.fits, required: Double(made.required_bytes), weights: Double(made.weights_bytes), context: Double(made.context_bytes))
            }
            if made?.fits == true {
                plan = .done
                if let waiting { finish(waiting) }
            } else {
                plan = .refused
                waiting = nil
            }
        }
    }

    func close() {
        exploring?.cancel()
        fitting?.cancel()
        planning?.cancel()
    }
}
