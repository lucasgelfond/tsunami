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

    let model: ModelVariant
    private let engine: EngineController

    @Published private(set) var table: SettingsTable?
    @Published private(set) var failed = false
    @Published private(set) var key = 8
    @Published private(set) var value = 4
    @Published private(set) var context = 65536
    @Published private(set) var slots = 0
    @Published private(set) var drafterChoice: String = "none"
    @Published private(set) var profiles: [TsunamiStore.Profile] = []
    /// The profile on the controls; none for Default, or for the draft.
    @Published private(set) var selected: TsunamiStore.Profile?
    /// A profile not saved yet, by name.
    @Published private(set) var draft: String?
    @Published private(set) var plan = Plan.working
    /// Save was tapped before the plan was ready.
    @Published private(set) var waiting: Saving?
    /// Saved: the page can close.
    @Published private(set) var isFinished = false

    private var loaded: [Int] = []
    private var planning: Task<Void, Never>?
    private var fitting: Task<Void, Never>?

    init(subject: ProfileEditor.Subject, engine: EngineController) {
        model = subject.model
        self.engine = engine
        selected = subject.profile
        profiles = engine.savedProfiles(of: model)
        if let profile = subject.profile { put(profile) }
        fitting = Task {
            await readTable()
            guard !Task.isCancelled else { return }
            if selected == nil { choose(nil) } else { clamp(); loaded = setting; planSoon(after: 0) }
            if subject.isNew { addProfile() }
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
    private var setting: [Int] { [key, value, context, slots, drafterChoice == "dflash2" ? 1 : 0] }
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

    private func change(_ edit: () -> Void) {
        fitting?.cancel()
        edit()
        clamp()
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
    }

    // MARK: profiles

    func choose(_ profile: TsunamiStore.Profile?) {
        draft = nil
        waiting = nil
        selected = profile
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
        loaded = setting
        planSoon(after: 0)
    }

    /// A new profile, from Default's setting.
    func addProfile() {
        choose(nil)
        draft = freshName
    }

    private var freshName: String { Self.free("New profile", first: "New profile", in: profiles.map(\.name)) }
    private static func free(_ base: String, first: String? = nil, in taken: [String]) -> String {
        ([first].compactMap { $0 } + (2...99).map { "\(base) \($0)" }).first { !taken.contains($0) } ?? base
    }

    /// A saved copy of this profile (none: Default, or the draft), chosen.
    func copy(_ profile: TsunamiStore.Profile?, isDraft: Bool) {
        if !isDraft { choose(profile) }
        let name = Self.free(profile?.name ?? (isDraft ? draft : nil) ?? "Default", in: profiles.map(\.name) + [draft].compactMap { $0 })
        guard let made = store(name, replacing: nil, makeDefault: false) else { return }
        choose(made)
    }

    func rename(_ profile: TsunamiStore.Profile?, to name: String) {
        let name = name.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return }
        if let profile { engine.rename(profile, to: name) } else { draft = name }
        profiles = engine.savedProfiles(of: model)
        if let id = selected?.id { selected = profiles.first { $0.id == id } }
    }

    func delete(_ profile: TsunamiStore.Profile?) {
        guard let profile else { return choose(nil) }
        engine.deleteProfile(profile)
        profiles = engine.savedProfiles(of: model)
        if profile.isDefault { engine.defaultProfileChanged(of: model) }
        if selected?.id == profile.id { choose(nil) }
    }

    /// Save once the setting's plan is there; refused, it is not saved.
    func save(_ how: Saving) {
        switch plan {
        case .working: waiting = how
        case .refused: waiting = nil
        case .done: finish(how)
        }
    }

    private func finish(_ how: Saving) {
        waiting = nil
        if let name = draft ?? (isChanged ? selected?.name : nil) {
            let replaced = draft == nil ? selected : nil
            let made = store(name, replacing: replaced, makeDefault: how == .saveAsDefault || replaced?.isDefault == true)
            draft = nil
            selected = made
            loaded = setting
        } else if how == .saveAsDefault {
            engine.setDefaultProfile(selected, of: model)
        } else {
            return isFinished = true
        }
        if how == .saveAsDefault {
            engine.defaultProfileChanged(of: model)
            isFinished = true
        }
    }

    private func store(_ name: String, replacing old: TsunamiStore.Profile?, makeDefault: Bool) -> TsunamiStore.Profile? {
        let made = engine.saveProfile(
            of: model, name: name, context: context, kv: kv, slots: (table?.experts ?? 0) > 0 ? slots : nil,
            weightCap: weightCap, drafter: drafterChoice, replacing: old, makeDefault: makeDefault)
        profiles = engine.savedProfiles(of: model)
        return made
    }

    var weightCap: UInt64? {
        guard let table, table.experts > 0 else { return nil }
        let figures = table.figures(context, kv, slots: slots)
        return UInt64(figures.weights + figures.experts)
    }

    // MARK: the engine's plans

    /// The plans already made for this model, and the table they give.
    private func readTable() async {
        guard let source = try? await model.planningSource() else { return failed = table == nil }
        var req = URLRequest(url: EngineController.baseURL.appendingPathComponent("api/model/table"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: source)
        let request = req
        let read = await Task.detached(priority: .userInitiated) { () -> SettingsTable? in
            guard let (data, _) = try? await URLSession.engine.data(for: request),
                  let answer = try? JSONDecoder().decode(SettingsTable.Answer.self, from: data) else { return nil }
            return SettingsTable(answer)
        }.value
        if let read { table = read }
        failed = table == nil
    }

    /// With one context planned the others are guessed steeply: plan another, once.
    private func fitTable() async {
        guard let table, !table.isFitted, let base = table.automatic else { return }
        while plan == .working, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(300)) }
        guard !Task.isCancelled else { return }
        let other = table.contexts.last { $0 <= base.context / 2 } ?? table.contexts.first { $0 > base.context }
        guard let other, await engine.plan(of: model, context: other, kv: base.kv, weightCap: nil, background: false) != nil else { return }
        guard !Task.isCancelled else { return }
        await readTable()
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
            let (context, kv, slots) = (context, kv, slots)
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
        fitting?.cancel()
        planning?.cancel()
    }
}
