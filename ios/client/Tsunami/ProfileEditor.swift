import SwiftUI

/// A model's profiles, and the chosen one's settings: how much context, at what KV
/// precision, with how many experts in memory, and what that makes of speed and memory
/// on this phone.
struct ProfileEditor: View {
    struct Subject: Identifiable {
        let model: ModelVariant
        /// The profile to open on; none for the default setting.
        let profile: TsunamiStore.Profile?
        /// Open on a new profile.
        var isNew = false
        var id: String { "\(model.id)|\(profile?.id ?? 0)" }
    }

    private let engine: EngineController
    @ObservedObject private var speeds: SpeedEstimates
    @ObservedObject private var downloads: DownloadManager
    @StateObject private var settings: ProfileSettings
    @Environment(\.pageDismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var held: String?
    /// What Rename is for: a saved profile, or the draft.
    @State private var renaming: TsunamiStore.Profile?
    @State private var naming = false
    @State private var name = ""
    @State private var choosingQuant = false
    @Namespace private var chosenBits

    init(subject: Subject, engine: EngineController, speeds: SpeedEstimates, downloads: DownloadManager) {
        self.engine = engine
        self.speeds = speeds
        self.downloads = downloads
        _settings = StateObject(wrappedValue: ProfileSettings(subject: subject, engine: engine, speeds: speeds, downloads: downloads))
    }

    private var model: ModelVariant { settings.model }
    private var motion: Animation? { reduceMotion ? nil : .snappy(duration: 0.25) }

    var body: some View {
        VStack(spacing: 0) {
            header
            ScrollView {
                VStack(spacing: 12) {
                    Tuning(engine: engine, settings: settings)
                    profiles
                    if let warning { warningLine(warning) }
                    if LiveMemoryPressure.shouldWarnLargeContext(modelBytes: model.approxBytes, contextTokens: settings.context, deviceTotalBytes: ProcessInfo.processInfo.physicalMemory) {
                        Text("On 8 GB iPhones, 32K context is recommended for this model to avoid memory thrash.")
                            .scaled(14)
                            .foregroundStyle(Theme.ringOrange)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 4)
                            .accessibilityIdentifier("large-context-warning")
                    }
                    memory
                    controls
                    precision
                    if let draft = model.draft { drafterCard(draft) }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 76)
                .holdMenu($held, width: 220, left: 32, drop: 56, items: heldItems)
            }
            .scrollBounceBehavior(.basedOnSize)
            .overlay(alignment: .bottom) { buttons }
        }
        .foregroundStyle(Theme.text)
        .background(Theme.ground.ignoresSafeArea())
        .overlay {
            FloatingSheet(isPresented: $choosingQuant) {
                QuantList(settings: settings, speeds: speeds, downloads: downloads) { choosingQuant = false }
            }
        }
        .onChange(of: settings.isFinished) { _, finished in if finished { dismiss() } }
        .onDisappear { settings.close() }
        .alert("Rename profile", isPresented: $naming) {
            TextField("Name", text: $name)
            Button("Rename") { settings.rename(renaming, to: name) }
            Button("Cancel", role: .cancel) {}
        }
        #if DEBUG
        .task {
            try? await Task.sleep(for: .seconds(1.5))
            switch DebugScreen.asked {
            case .profileEdit: held = settings.profiles.first.map { String($0.id) }
            case .profileOver:
                settings.addProfile()
                while settings.nextContext(true) != nil { settings.step(context: true) }
            case .profileChanged, .profileSaving:
                settings.addProfile()
                while settings.context != 65536, settings.nextContext(settings.context < 65536) != nil { settings.step(context: settings.context < 65536) }
                if DebugScreen.asked == .profileSaving { settings.save(.saveAsDefault) }
            default: break
            }
        }
        #endif
    }

    private var header: some View {
        ZStack {
            VStack(spacing: 2) {
                Text(model.displayName).scaled(18, .semibold).frame(height: 22).accessibilityAddTraits(.isHeader)
                Text(model.owner).scaled(13).foregroundStyle(Theme.muted).frame(height: 17)
            }
            HStack {
                Button { dismiss() } label: { GlyphIcon(.back).frame(width: 44, height: 44).contentShape(Rectangle()) }
                    .accessibilityLabel("Back")
                Spacer()
                Button { withAnimation(motion) { settings.addProfile() } } label: {
                    GlyphIcon(.plus).frame(width: 44, height: 44).contentShape(Rectangle())
                }
                .disabled(settings.draft != nil || settings.table == nil)
                .accessibilityLabel("New profile")
            }
            .buttonStyle(Bare())
        }
        .frame(height: 44)
        .padding(.horizontal, 10)
        .padding(.top, -10)
        .padding(.bottom, 14)
    }

    // MARK: profiles

    private var profiles: some View {
        VStack(spacing: 0) {
            ForEach(Array(settings.rows.enumerated()), id: \.element.id) { index, group in
                if group.isHere {
                    if index > 0 { RowLine() }
                    row("Default", automatic(group.quant), engine.automaticFigures(of: group.quant).speed,
                        on: settings.selected == nil && settings.draft == nil && model.id == group.id, id: "default|\(group.id)") { settings.choose(nil, of: group.quant) }
                }
                ForEach(Array(group.profiles.enumerated()), id: \.element.id) { place, profile in
                    if index > 0 || group.isHere || place > 0 { RowLine() }
                    row(profile.name, line(group.quant, profile.contextTokens, KVPrecision(rawValue: profile.kvCodec) ?? .k8v4, profile.expertSlots ?? settings.table?.fewest ?? 0),
                        engine.figures(of: profile, model: group.quant).speed,
                        on: settings.selected?.id == profile.id && settings.draft == nil, id: String(profile.id)) { settings.choose(profile, of: group.quant) }
                }
            }
            if let draft = settings.draft {
                RowLine()
                row(draft, line(model, settings.context, settings.kv, settings.slots), settings.speed, on: true, id: "draft") {}
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 2)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
    }

    private func automatic(_ quant: ModelVariant) -> String {
        if quant.id == model.id, let table = settings.table, let set = table.automatic { return line(quant, set.context, set.kv, table.fewest) }
        return ([quant.quantLabel] + (engine.automaticFigures(of: quant).context.map { [contextLabel($0)] } ?? [])).joined(separator: ", ")
    }

    private func line(_ quant: ModelVariant, _ context: Int, _ kv: KVPrecision, _ slots: Int) -> String {
        let experts = settings.table?.experts ?? 0
        return "\(quant.quantLabel), \(contextLabel(context)), KV \(kv.keyBits)/\(kv.valueBits)" + (experts > 0 ? ", \(slots * 100 / experts)% experts" : "")
    }

    private func row(_ name: String, _ detail: String, _ speed: Double?, on: Bool, id: String, pick: @escaping () -> Void) -> some View {
        HStack(spacing: 12) {
            RadioMark(on: on)
            VStack(alignment: .leading, spacing: 3) {
                Text(name).scaled(16, .medium).frame(height: 21)
                Text(detail).scaled(14).foregroundStyle(Theme.muted).frame(height: 18)
            }
            .lineLimit(1)
            .frame(maxWidth: .infinity, alignment: .leading)
            if let speed {
                Text("\(speedLabel(speed)) tok/s").scaled(16, .semibold).fixedSize()
            } else if on, settings.isBlank {
                Skeleton(width: 62, height: 16)
            }
        }
        .frame(height: 62)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(on ? .isSelected : [])
        .holdable(id, held: $held) { Haptics.tick(); withAnimation(motion) { pick() } }
        .accessibilityActions {
            ForEach(Array(heldItems(id).enumerated()), id: \.offset) { _, item in Button(item.title, action: item.action) }
        }
    }

    private func heldItems(_ id: String) -> [HoldItem] {
        let profile = settings.profiles.first { String($0.id) == id }
        let copy = HoldItem(title: "Make a copy") {
            withAnimation(motion) {
                if let group = settings.rows.first(where: { id == "default|\($0.id)" }) { settings.choose(nil, of: group.quant) }
                settings.copy(profile, isDraft: id == "draft")
            }
        }
        // Default is the engine's own choice: it can be copied, not changed.
        if id.hasPrefix("default|") { return [copy] }
        return [
            HoldItem(title: "Rename") {
                renaming = profile
                name = profile?.name ?? settings.draft ?? ""
                naming = true
            },
            copy,
            HoldItem(title: "Delete", color: Theme.red) { withAnimation(motion) { settings.delete(profile) } },
        ]
    }

    // MARK: speed and memory

    private struct Part: Identifiable {
        let name: String, bytes: Double, color: Color
        var id: String { name }
    }

    private var parts: [Part] {
        guard let table = settings.table, let figures = settings.figures else { return [] }
        return [
            Part(name: "Weights", bytes: figures.weights, color: Theme.weightsPart),
            table.experts > 0 ? Part(name: "Experts", bytes: figures.experts, color: Theme.expertsPart) : nil,
            settings.drafterBytes > 0 ? Part(name: "Drafter", bytes: settings.drafterBytes, color: Theme.drafterPart) : nil,
            Part(name: "Context", bytes: figures.context, color: Theme.contextPart),
            Part(name: "Other", bytes: figures.other, color: Theme.otherPart),
        ].compactMap { $0 }
    }

    private func gb(_ bytes: Double) -> String { String(format: "%.1f", bytes / 1e9) }

    /// The "x GB free" of the memory card, in bytes; less than nothing where the setting is over.
    private var freeBytes: Double? {
        guard let table = settings.table, !parts.isEmpty else { return nil }
        return table.budget - table.margin - parts.reduce(0) { $0 + $1.bytes }
    }
    private var warning: MemoryWarning? { freeBytes.flatMap(MemoryWarning.of) }

    /// Above the memory card, while less than 1 GB is free. Saving stays allowed.
    private func warningLine(_ warning: MemoryWarning) -> some View {
        Text(MemoryWarning.text)
            .scaled(14)
            .foregroundStyle(warning == .red ? Theme.ringRed : Theme.ringOrange)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 4)
            .accessibilityIdentifier("memory-warning-\(warning.rawValue)")
    }

    private var memory: some View {
        let parts = parts, budget = max(settings.table?.budget ?? 1, 1)
        let used = parts.reduce(0) { $0 + $1.bytes }, speed = settings.speed
        // The app's own share, at the end of the bar; free is what is left before it.
        let reserved = settings.table?.margin ?? 0, over = settings.over
        return VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                Text(speed.map { "\(speedLabel($0)) tok/s" } ?? " ").scaled(30, .semibold).tracking(-0.3).frame(height: 30)
                    .contentTransition(reduceMotion ? .identity : .numericText(value: speed ?? 0))
                    .overlay(alignment: .leading) { if settings.isBlank { Skeleton(width: 128, height: 26) } }
                Spacer()
                Text(parts.isEmpty ? " " : over.map { "\(gb($0)) GB over" } ?? "\(gb(max(budget - reserved - used, 0))) GB free")
                    .scaled(15).foregroundStyle(over == nil ? Theme.muted : Theme.over)
                    .contentTransition(reduceMotion ? .identity : .numericText(value: budget - reserved - used))
                    .overlay(alignment: .trailing) { if settings.isBlank { Skeleton(width: 84, height: 15) } }
            }
            GeometryReader { proxy in
                HStack(spacing: 2) {
                    ForEach(parts) { part in
                        let width = proxy.size.width * part.bytes / max(budget, used)
                        Rectangle().fill(part.color)
                            .overlay {
                                // The last part is named below; a sliver has no room for its figure.
                                if part.name != "Other", width > (part.name == "Weights" ? 56 : 22) {
                                    Text(gb(part.bytes) + (part.name == "Weights" ? " GB" : "")).scaled(13, .semibold).foregroundStyle(Theme.main).fixedSize()
                                        .contentTransition(reduceMotion ? .identity : .numericText(value: part.bytes))
                                }
                            }
                            .frame(width: width)
                    }
                }
            }
            .overlay(alignment: .trailing) {
                GeometryReader { proxy in
                    let scale = proxy.size.width / max(budget, used), past = over ?? 0
                    Stripes().stroke(Theme.reserved, lineWidth: 2).frame(width: scale * reserved).background(Theme.button).clipped()
                        .frame(maxWidth: .infinity, alignment: .trailing)
                    if past > 0 {
                        // What runs into the reserve.
                        Stripes().stroke(Theme.over, lineWidth: 2).frame(width: scale * min(past, reserved)).clipped()
                            .offset(x: scale * (budget - reserved))
                    }
                }
                .allowsHitTesting(false)
            }
            .frame(height: 40)
            .background(Theme.button)
            .overlay { if settings.isBlank { Skeleton(width: nil, height: 40, radius: 0) } }
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .padding(.top, 18)
            HStack(spacing: 12) {
                if settings.isBlank {
                    ForEach([64, 58, 46, 66], id: \.self) { Skeleton(width: $0, height: 11, radius: 4) }
                } else {
                    ForEach(parts) { part in
                        HStack(spacing: 6) {
                            Circle().fill(part.color).frame(width: 8, height: 8)
                            Text(part.name)
                        }
                    }
                    HStack(spacing: 6) {
                        Stripes().stroke(Theme.reserved, lineWidth: 2).frame(width: 8, height: 8).background(Theme.button).clipShape(RoundedRectangle(cornerRadius: 2))
                        Text("Reserved")
                    }
                }
            }
            .scaled(13)
            .foregroundStyle(Theme.figure)
            .frame(height: 17)
            .padding(.top, 12)
            RowLine().padding(.top, 14)
            HStack {
                Text("Memory plan").scaled(16)
                if settings.isPlanningQuants {
                    Text("(\(settings.plannedQuants) of \(settings.quants.count) quants)").scaled(16).monospacedDigit().foregroundStyle(Theme.muted)
                        .contentTransition(reduceMotion ? .identity : .numericText(value: Double(settings.plannedQuants)))
                }
                Spacer()
                switch settings.plan {
                case .working where settings.failed: Text("Couldn’t be planned").scaled(15).foregroundStyle(Theme.muted)
                case .working: Spinner().accessibilityLabel("Planning")
                case .done where settings.isPlanningQuants: Spinner().accessibilityHidden(true)
                case .done: GlyphIcon(.tick, size: 20).foregroundStyle(.primary).accessibilityElement().accessibilityLabel("Planned")
                case .refused: Text("Doesn’t fit").scaled(15).foregroundStyle(Theme.over)
                }
            }
            .frame(height: 50)
            .accessibilityElement(children: .combine)
        }
        .padding(EdgeInsets(top: 20, leading: 16, bottom: 4, trailing: 16))
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
        .animation(motion, value: settings.slots)
        .animation(motion, value: settings.context)
        .animation(motion, value: settings.kv)
    }

    // MARK: the controls

    private var controls: some View {
        VStack(spacing: 0) {
            quant
            RowLine()
            if let table = settings.table, table.experts > 0 {
                stepper("Experts in memory", "\(settings.slots)", settings.slots, share: "(\(settings.slots * 100 / table.experts)%)", less: settings.canDropExpert, more: settings.canAddExpert) {
                    settings.step(experts: $0 ? 1 : -1)
                }
                RowLine()
            }
            stepper("Context", contextLabel(settings.context), settings.context, less: settings.nextContext(false) != nil, more: settings.nextContext(true) != nil) {
                settings.step(context: $0)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 4)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
    }

    /// The quant, over the column of the figures below it: − and + go to the next smaller and larger one, its name to all of them.
    private var quant: some View {
        HStack(spacing: 0) {
            Text("Quant").scaled(16)
            Spacer()
            StepButton(symbol: "−", enabled: settings.nextQuant(false) != nil) { Haptics.tick(); settings.step(quant: false) }.accessibilityLabel("Less: Quant")
            Button { Haptics.tick(); choosingQuant = true } label: {
                HStack(spacing: 4) {
                    Text(model.quantLabel).scaled(16, .semibold).lineLimit(1).minimumScaleFactor(0.7)
                    GlyphIcon(.down, size: 14).foregroundStyle(Theme.muted)
                }
                .padding(.horizontal, 8)
                .frame(width: Self.middle, height: 36)
                .background(Theme.button, in: RoundedRectangle(cornerRadius: 12))
                .frame(height: 44)
                .contentShape(Rectangle())
            }
            .buttonStyle(Bare())
            .accessibilityLabel("Quant: \(model.quantLabel)")
            StepButton(symbol: "+", enabled: settings.nextQuant(true) != nil) { Haptics.tick(); settings.step(quant: true) }.accessibilityLabel("More: Quant").padding(.trailing, -14)
        }
        .frame(height: 54)
    }

    /// Between − and +, on every row.
    private static let middle: CGFloat = 104

    private func stepper(_ title: String, _ value: String, _ number: Int, share: String? = nil, less: Bool, more: Bool, step: @escaping (Bool) -> Void) -> some View {
        HStack(spacing: 0) {
            Text(title).scaled(16)
            Spacer()
            StepButton(symbol: "−", enabled: less) { Haptics.tick(); step(false) }.accessibilityLabel("Less: \(title)")
            HStack(spacing: 5) {
                Text(value).font(.system(size: 16, weight: .semibold).monospacedDigit())
                    .contentTransition(reduceMotion ? .identity : .numericText(value: Double(number)))
                    .animation(motion, value: number)
                // A share beside a count is grey, in parentheses.
                if let share { Text(share).font(.system(size: 16).monospacedDigit()).foregroundStyle(Theme.muted) }
            }
            .frame(minWidth: Self.middle)
            StepButton(symbol: "+", enabled: more) { Haptics.tick(); step(true) }.accessibilityLabel("More: \(title)").padding(.trailing, -14)
        }
        .frame(height: 54)
    }

    private var precision: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("KV cache").scaled(16, .semibold).frame(height: 21).padding(.bottom, 4)
            bits("Key precision (bits)", chosen: settings.key, slide: "key") { KVPrecision(key: $0, value: settings.value) }
            bits("Value precision (bits)", chosen: settings.value, slide: "value") { KVPrecision(key: settings.key, value: $0) }
        }
            .padding(.horizontal, 16)
        .padding(.top, 16)
        .padding(.bottom, 14)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
    }

    private func drafterCard(_ draft: DraftSpec) -> some View {
        let on = settings.drafterChoice == "dflash2"
        let fits = settings.drafterFits
        let downloaded = ModelCatalog.isDraftDownloaded(draft)
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Drafter (DFlash2)").scaled(16, .semibold)
                    Text("\(draft.displaySize)\(downloaded ? " · downloaded" : " · not downloaded")\(fits ? "" : " · over budget")")
                        .scaled(13)
                        .foregroundStyle(fits ? Theme.muted : Theme.ringOrange)
                }
                Spacer()
                HStack(spacing: 2) {
                    ForEach([("Off", "none"), ("On", "dflash2")], id: \.1) { label, value in
                        let selected = settings.drafterChoice == value
                        let disabled = value == "dflash2" && !fits
                        Button { Haptics.tick(); withAnimation(motion) { settings.setDrafter(value) } } label: {
                            Text(label).scaled(14, .semibold)
                                .foregroundStyle(selected ? Theme.onMain : disabled ? Theme.faint : Theme.choice)
                                .frame(width: 52, height: 36)
                                .background {
                                    if selected { RoundedRectangle(cornerRadius: 9).fill(Theme.main) }
                                }
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(Bare())
                        .disabled(disabled)
                        .accessibilityAddTraits(selected ? .isSelected : [])
                    }
                }
                .padding(3)
                .background(Theme.inset, in: RoundedRectangle(cornerRadius: 12))
            }
            if on && !downloaded {
                Text("Budgeted here now; download \(draft.fileName) to use it with this profile.")
                    .scaled(13)
                    .foregroundStyle(Theme.muted)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
        .accessibilityIdentifier("drafter-card")
    }

    /// One side's bits. `making`: the pair that choosing a number gives; one the engine
    /// cannot hold, or that does not fit, is greyed out.
    private func bits(_ title: String, chosen: Int, slide: String, making: @escaping (Int) -> KVPrecision?) -> some View {
        HStack(spacing: 12) {
            Text(title).scaled(16).lineLimit(1).minimumScaleFactor(0.85)
            Spacer(minLength: 0)
            HStack(spacing: 2) {
                ForEach(KVPrecision.bitChoices, id: \.self) { n in
                    let next = making(n), ok = settings.fits(next)
                    Button { if let next { Haptics.tick(); withAnimation(motion) { settings.set(next) } } } label: {
                        Text("\(n)").scaled(15, .semibold)
                            .foregroundStyle(n == chosen ? Theme.onMain : ok ? Theme.choice : Theme.faint)
                            .frame(width: 42, height: 44)
                            .background {
                                if n == chosen { RoundedRectangle(cornerRadius: 10).fill(Theme.main).matchedGeometryEffect(id: slide, in: chosenBits) }
                            }
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(Bare())
                    .disabled(!ok)
                    .accessibilityAddTraits(n == chosen ? .isSelected : [])
                }
            }
            .padding(3)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 13))
        }
        .frame(height: 60)
    }

    // MARK: saving

    /// With the sign for a download where the quant is not on the phone.
    private func label(_ words: String, fetches: Bool) -> some View {
        HStack(spacing: 7) {
            if fetches { GlyphIcon(.fetch, size: 21, line: 2) }
            Text(words)
        }
    }

    private var buttons: some View {
        Group {
            if settings.waiting != nil {
                HStack(spacing: 12) {
                    Spinner()
                    Text("Planning memory")
                }
                .frame(maxWidth: .infinity).frame(height: 52)
                .background(Theme.inset, in: Capsule())
                .accessibilityElement(children: .combine)
            } else {
                // Over, both are off: grey fill, grey words.
                let off = settings.table == nil || settings.over != nil
                let fetches = settings.needsDownload
                HStack(spacing: 10) {
                    Button { Haptics.firm(); settings.save(.save) } label: {
                        label("Save", fetches: fetches).foregroundStyle(off ? Theme.faint : Theme.text).frame(width: 112, height: 52).background(Theme.inset, in: Capsule())
                    }
                    .accessibilityLabel(fetches ? "Download and save" : "Save")
                    Button { Haptics.firm(); settings.save(.saveAsDefault) } label: {
                        label("Save and set default", fetches: fetches).foregroundStyle(off ? Theme.faint : Theme.onMain).frame(maxWidth: .infinity).frame(height: 52)
                            .background(off ? Theme.inset : Theme.main, in: Capsule())
                    }
                    .accessibilityLabel(fetches ? "Download, save and set default" : "Save and set default")
                }
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .buttonStyle(Bare())
                .disabled(off)
            }
        }
        .scaled(18, .semibold)
        .padding(.horizontal, 20)
        .padding(.top, 36)
        .background(alignment: .top) {
            LinearGradient(stops: [.init(color: Theme.ground.opacity(0), location: 0), .init(color: Theme.ground, location: 1)], startPoint: .top, endPoint: .bottom)
                .frame(height: 34)
                .frame(maxHeight: .infinity, alignment: .top)
                .background(alignment: .bottom) { Theme.ground.padding(.top, 34) }
                .ignoresSafeArea()
                .allowsHitTesting(false)
        }
    }
}

/// GPU tuning: a check where it holds for the chosen setting, a button where it does not. It stays for a quant that is not on the
/// phone, with nothing to tap, so that the page does not move from one quant to the next.
private struct Tuning: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var settings: ProfileSettings

    var body: some View {
        let model = settings.model
        let running = engine.state == "loading" && engine.loadedVariant?.id == model.id && engine.phases.contains { $0.key == "tune" && $0.state == "running" }
        let _ = engine.tunedRevision
        HStack {
            Text("GPU tuning").scaled(16)
            Spacer()
            if running {
                Spinner().accessibilityLabel("Tuning")
            } else if engine.isTuned(model, context: settings.context, kv: settings.kv) {
                GlyphIcon(.tick, size: 20).foregroundStyle(.primary).accessibilityElement().accessibilityLabel("Tuned")
            } else {
                Button("Tune") { engine.tuneKernels(variant: model, context: settings.context, kv: settings.kv, weightCap: settings.weightCap) }
                    .scaled(15, .semibold)
                    .buttonStyle(Bare())
                    .padding(.horizontal, 16)
                    .frame(height: 36)
                    .background(Theme.button, in: Capsule())
                    .padding(.vertical, 4)
                    .contentShape(Rectangle())
                    // Only a setting that is known to fit can be loaded to tune it.
                    .disabled(engine.isBusy || settings.plan != .done || !ModelCatalog.isDownloaded(model))
            }
        }
        .padding(.horizontal, 16)
        .frame(height: 54)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
    }
}

/// Slanting lines, 6 points apart.
private struct Stripes: Shape {
    func path(in rect: CGRect) -> Path {
        Path { path in
            for x in stride(from: rect.minX - rect.height, to: rect.maxX, by: 6 * 2.0.squareRoot()) {
                path.move(to: CGPoint(x: x, y: rect.maxY))
                path.addLine(to: CGPoint(x: x + rect.height, y: rect.minY))
            }
        }
    }
}

/// − or +: one step a tap; held, it goes on, faster and faster.
private struct StepButton: View {
    let symbol: String
    let enabled: Bool
    let step: () -> Void

    var body: some View {
        Button {} label: {
            Text(symbol).scaled(24).offset(y: -2).frame(width: 44, height: 44).contentShape(Rectangle())
                .opacity(enabled ? 1 : 0.3)
        }
        .buttonStyle(Repeating(enabled: enabled, step: step))
        .disabled(!enabled)
        .accessibilityAction { step() }
    }

    private struct Repeating: ButtonStyle {
        let enabled: Bool
        let step: () -> Void
        func makeBody(configuration: Configuration) -> some View { Held(configuration: configuration, enabled: enabled, step: step) }
    }

    private struct Held: View {
        let configuration: ButtonStyleConfiguration
        let enabled: Bool
        let step: () -> Void
        @State private var going: Task<Void, Never>?

        var body: some View {
            configuration.label
                .onChange(of: configuration.isPressed) { _, pressed in
                    going?.cancel()
                    guard pressed, enabled else { return }
                    // On the way down, so the number changes with the touch.
                    step()
                    going = Task {
                        var wait = 0.12
                        try? await Task.sleep(for: .seconds(0.35))
                        while !Task.isCancelled {
                            step()
                            try? await Task.sleep(for: .seconds(wait))
                            wait = max(wait * 0.9, 0.025)
                        }
                    }
                }
                .onChange(of: enabled) { _, enabled in if !enabled { going?.cancel() } }
                .onDisappear { going?.cancel() }
        }
    }
}
