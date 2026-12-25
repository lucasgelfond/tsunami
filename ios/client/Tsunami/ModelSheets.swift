import SwiftUI

/// What one row says of a model: the context and speed of its default profile, so both
/// always describe the same setting.
struct ModelFigures {
    let profile: String
    let context: Int?
    let speed: Double?
}

/// The columns every list of models has: Context, ~tok/s and, on some, GiB and one icon.
struct ModelColumnWidths {
    let gib: CGFloat?
    let context: CGFloat, speed: CGFloat
    var icon: CGFloat?
    static let sheet = Self(gib: nil, context: 64, speed: 60)
    static let recommended = Self(gib: nil, context: 58, speed: 50, icon: 44)
    static let firstLaunch = Self(gib: 46, context: 68, speed: 54)
}

struct ModelColumns<Name: View, Icon: View>: View {
    let widths: ModelColumnWidths
    let model: ModelVariant
    var gib = ""
    let figures: ModelFigures
    let speeds: SpeedEstimates
    var height: CGFloat = 54
    /// Whether the row is the chosen one, where one is.
    var isChosen = false
    var isLoading = false
    @ViewBuilder let name: Name
    @ViewBuilder let icon: Icon

    var body: some View {
        HStack(spacing: 4) {
            // The row is one element, and its clock and icon are others beside it.
            HStack(spacing: 4) {
                name.frame(maxWidth: .infinity, alignment: .leading)
                if let width = widths.gib { Text(gib).foregroundStyle(Theme.figure).frame(width: width, alignment: .trailing) }
                Text(figures.context.map(contextLabel) ?? "").foregroundStyle(Theme.figure).frame(width: widths.context, alignment: .trailing)
            }
            .accessibilityElement(children: .combine)
            .accessibilityValue(((isLoading ? ["Loading"] : []) + (figures.speed.map { ["\(speedLabel($0)) tokens per second"] } ?? [])).joined(separator: ", "))
            .accessibilityAddTraits(isChosen ? [.isButton, .isSelected] : .isButton)
            SpeedFigure(model: model, speed: figures.speed, speeds: speeds).frame(width: widths.speed, alignment: .trailing)
            if let width = widths.icon { icon.frame(width: width, alignment: .trailing) }
        }
        .scaled(16)
        .monospacedDigit()
        .frame(minHeight: height)
    }
}

/// A model's speed; a clock to work it out with a tap, and dots from then until it is there.
struct SpeedFigure: View {
    let model: ModelVariant
    let speed: Double?
    @ObservedObject var speeds: SpeedEstimates

    var body: some View {
        if let speed {
            Text(speedLabel(speed)).fontWeight(.semibold).foregroundStyle(Theme.text).accessibilityHidden(true)
        } else if speeds.running.contains(model.id) {
            Spinner().accessibilityElement().accessibilityLabel("Working out the speed of \(model.displayName)")
        } else {
            Button { speeds.request(model, commit: nil) } label: {
                GlyphIcon(.clock, size: 18).flushRight().foregroundStyle(Theme.muted)
                    .frame(minWidth: 44, minHeight: 44, alignment: .trailing)
                    .contentShape(Rectangle())
            }
            .buttonStyle(Bare())
            .accessibilityLabel("Work out the speed of \(model.displayName)")
        }
    }
}

struct ModelColumnsHeader: View {
    let widths: ModelColumnWidths
    /// What the names are, where it needs saying.
    var first = ""
    var top: CGFloat = 10
    var body: some View {
        HStack(spacing: 4) {
            Text(first).padding(.leading, 30)
            Spacer(minLength: 0)
            if let gib = widths.gib { Text("GiB").frame(width: gib, alignment: .trailing) }
            Text("Context").frame(width: widths.context, alignment: .trailing)
            Text("~tok/s").frame(width: widths.speed, alignment: .trailing)
            if let icon = widths.icon { Color.clear.frame(width: icon, height: 1) }
        }
        .scaled(14)
        .foregroundStyle(Theme.muted)
        .lineLimit(1)
        .padding(.top, top)
        .padding(.bottom, 2)
    }
}

/// The one hairline: 0.5 pt, starting `leading` in, where the row's text starts.
struct RowLine: View {
    var color = Theme.line
    var leading: CGFloat = 0
    var body: some View { Rectangle().fill(color).frame(height: 0.5).padding(.leading, leading) }
}

func speedLabel(_ x: Double) -> String { String(format: x < 10 ? "%.1f" : "%.0f", x) }

/// A radio's circle, filled when chosen.
struct RadioMark: View {
    let on: Bool
    var body: some View {
        Circle().strokeBorder(on ? Theme.main : Theme.ring, lineWidth: 1.8)
            .overlay { if on { Circle().fill(Theme.main).frame(width: 10, height: 10) } }
            .frame(width: 20, height: 20)
            .accessibilityHidden(true)
    }
}

/// Download a model, or stop its download: an arrow, a ring with a stop square, a dimmer
/// ring while it waits its turn, and a tick once it is on the phone.
struct DownloadControl: View {
    let variant: ModelVariant
    @ObservedObject var downloads: DownloadManager
    var disabled = false

    var body: some View {
        DownloadMark(name: "\(variant.shortTitle), \(variant.gib) GiB", stage: downloads.stage(of: variant), isHere: ModelCatalog.isDownloaded(variant),
                     waiting: downloads.waitingText, disabled: disabled) {
            downloads.download(variant: variant)
        } stop: {
            downloads.stop(variant: variant)
        }
    }
}

struct DownloadMark: View {
    let name: String
    let stage: DownloadManager.Stage?
    let isHere: Bool
    /// What it says without a network to start on.
    let waiting: String
    var disabled = false
    let start: () -> Void
    let stop: () -> Void

    var body: some View {
        Group {
            switch stage {
            case .running(let fraction): ring(fraction, "Downloading, \(Int(fraction * 100))%")
            case .waiting: ring(0, "Waiting to download")
            case .noNetwork: ring(0, waiting)
            case .stopped, nil:
                if isHere {
                    GlyphIcon(.done, size: 21).foregroundStyle(Theme.text).accessibilityElement().accessibilityLabel("Downloaded")
                } else {
                    Button(action: start) {
                        GlyphIcon(.download, size: 21).foregroundStyle(Theme.text).frame(width: 44, height: 44).contentShape(Rectangle())
                    }
                    .buttonStyle(Bare())
                    .disabled(disabled)
                    .opacity(disabled ? 0.35 : 1)
                    .accessibilityLabel("Download \(name)")
                }
            }
        }
        .frame(width: 44, height: 44)
    }

    private func ring(_ fraction: Double, _ state: String) -> some View {
        Button(action: stop) {
            ZStack {
                Circle().stroke(Theme.line, lineWidth: 2)
                Circle().trim(from: 0, to: fraction).stroke(Theme.main, style: StrokeStyle(lineWidth: 2, lineCap: .round)).rotationEffect(.degrees(-90))
                RoundedRectangle(cornerRadius: 1.4).fill(Theme.main).frame(width: 6.5, height: 6.5)
            }
            .frame(width: 19, height: 19)
            .frame(width: 44, height: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(Bare())
        .accessibilityLabel("\(state). Stop")
    }
}

/// What the sheet behind the chat's model button holds: the models on the phone, the chosen
/// one's profile, and more models.
struct ModelPicker: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var menu: ModelMenu
    /// Open on the Models page: none is on the phone to choose from.
    var startOnMore = false
    /// Load this model with its default profile and go back to the chat.
    var onUse: (ModelVariant) -> Void
    var close: () -> Void

    @State private var profilesFor: ModelVariant?
    @State private var editing: ProfileEditor.Subject?
    @State private var showMore = false

    private var current: ModelVariant? { engine.chatModel }

    var body: some View {
        let _ = downloads.revision
        VStack(spacing: 12) {
            if let model = profilesFor {
                ProfilesPage(model: model, engine: engine, back: { profilesFor = nil }, edit: { editing = $0 }) {
                    engine.defaultProfileChanged(of: model)
                }
            } else {
                models
            }
        }
        .page(isPresented: $showMore) {
            MoreModelsView(engine: engine, downloads: downloads, speeds: speeds, menu: menu)
        }
        .page(item: $editing) { subject in
            ProfileEditor(subject: subject, engine: engine, speeds: speeds, downloads: downloads)
        }
        .onAppear {
            if startOnMore { showMore = true }
            if LaunchSwitches.environment["TSUNAMI_MODELS"] != nil { showMore = true }
            #if DEBUG
            // The models on the phone are read a moment after launch: wait for them.
            Task {
                for _ in 0..<40 where menu.mine.isEmpty { try? await Task.sleep(for: .milliseconds(100)) }
                switch DebugScreen.asked {
                case .profiles: profilesFor = menu.mine.first
                case .profile, .profileChanged, .profileEdit, .profileOver:
                    editing = menu.mine.first { $0.menuTitle.contains("Qwen") }
                        .map { .init(model: $0, profile: engine.savedProfiles(of: $0).first) }
                case .more, .moreDownload, .explore, .main: showMore = true
                default: break
                }
            }
            #endif
        }
    }

    @ViewBuilder private var models: some View {
        SheetHeader(title: "Select model", glyph: .close, label: "Close", action: close)
        VStack(spacing: 0) {
            ModelColumnsHeader(widths: .sheet, first: "Name")
            ForEach(Array(items.enumerated()), id: \.element.model.id) { index, entry in
                let item = entry.quant, isCurrent = current?.repository == entry.model.id
                // None between the column names and the first row.
                if index > 0 { RowLine(leading: 30) }
                ModelColumns(widths: .sheet, model: item, figures: engine.figures(for: item, speeds: speeds), speeds: speeds, isChosen: isCurrent, isLoading: engine.isBringing(item)) {
                    HStack(spacing: 10) {
                        // Dots from the tap until it can answer.
                        if engine.isBringing(item) { Spinner().frame(width: 20, height: 20).accessibilityHidden(true) } else { RadioMark(on: isCurrent) }
                        Text(entry.model.name).scaled(18, .medium).foregroundStyle(Theme.text).lineLimit(1)
                    }
                } icon: { EmptyView() }
                .contentShape(Rectangle())
                // The model in use is only gone back to: a reply under way goes on.
                .onTapGesture { Haptics.tick(); if engine.holds(item), engine.switchingTo.map({ $0.id == item.id }) ?? true { close() } else { onUse(item) } }
                .contextMenu {
                    ForEach(entry.model.quants.filter(\.isHere)) { group in
                        let chosen = group.profiles.first(where: \.isDefault), several = entry.model.quants.count > 1
                        let name = { (name: String) in several ? "\(name), \(group.quant.quantLabel)" : name }
                        choice(name("Default"), on: group.id == item.id && chosen == nil, nil, of: group.quant)
                        ForEach(group.profiles) { profile in
                            choice(name(profile.name), on: group.id == item.id && chosen?.id == profile.id, profile, of: group.quant)
                        }
                    }
                }
            }
        }
        .padding(EdgeInsets(top: 4, leading: 18, bottom: 6, trailing: 18))
        .background(Theme.sheetCard, in: RoundedRectangle(cornerRadius: 24))

        SheetLink(title: "Model settings") { showMore = true }
    }

    /// A row for each model, at the quant it is used with.
    private var items: [(model: ModelGroup, quant: ModelVariant)] {
        engine.groups(menu.mine).compactMap { model in engine.defaultQuant(of: model).map { (model, $0) } }
    }

    private func choice(_ name: String, on: Bool, _ profile: TsunamiStore.Profile?, of quant: ModelVariant) -> some View {
        Button {
            Haptics.tick()
            engine.makeDefault(profile, of: quant)
            if !engine.holds(quant) { onUse(quant) }
        } label: {
            if on { Label(name, systemImage: "checkmark") } else { Text(name) }
        }
    }
}

/// A card of one row that leads somewhere.
struct SheetLink: View {
    let title: String
    var value = ""
    var card = Theme.sheetCard
    var height: CGFloat = 62
    var corner: CGFloat = 26
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Text(title).fontWeight(.medium).foregroundStyle(Theme.text)
                Spacer()
                Text(value).lineLimit(1)
                GlyphIcon(.forward, size: 18).flushRight().foregroundStyle(value.isEmpty ? Theme.muted : Theme.faint)
            }
            .scaled(18)
            .foregroundStyle(Theme.muted)
            .padding(.horizontal, 20)
            .frame(minHeight: height)
            .background(card, in: RoundedRectangle(cornerRadius: corner))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

struct SheetHeader: View {
    let title: String
    let glyph: Glyph
    let label: String
    let action: () -> Void

    var body: some View {
        ZStack {
            Text(title).scaled(18, .semibold).lineLimit(1).padding(.horizontal, 48)
            HStack {
                Button(action: action) {
                    GlyphIcon(glyph).frame(width: 44, height: 44).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(label)
                Spacer()
            }
        }
        .foregroundStyle(Theme.text)
    }
}

/// One model's profiles: pick its default, or make a new one; hold one to edit it.
struct ProfilesPage: View {
    let model: ModelVariant
    @ObservedObject var engine: EngineController
    let back: () -> Void
    let edit: (ProfileEditor.Subject) -> Void
    /// The model's default profile changed.
    let changed: () -> Void

    var body: some View {
        let _ = engine.profilesRevision
        let saved = engine.savedProfiles(of: model)
        let chosen = saved.first(where: \.isDefault)
        SheetHeader(title: "Profile for \(model.displayName)", glyph: .back, label: "Back", action: back)
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                Spacer()
                Text("Context").frame(width: 62, alignment: .trailing)
                Text("~tok/s").frame(width: 60, alignment: .trailing)
            }
            .scaled(14)
            .foregroundStyle(Theme.muted)
            .padding(.top, 10)
            .padding(.bottom, 2)
            row("Default", engine.automaticFigures(of: model), on: chosen == nil, line: false, pick: {
                engine.setDefaultProfile(nil, of: model)
                changed()
            })
            ForEach(saved) { profile in
                row(profile.name, engine.figures(of: profile, model: model), on: profile.id == chosen?.id, hold: { edit(.init(model: model, profile: profile)) }, pick: {
                    engine.setDefaultProfile(profile, of: model)
                    changed()
                })
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 2)
        .background(Theme.sheetCard, in: RoundedRectangle(cornerRadius: 24))

        // Advanced opens the profile page on the chosen profile and creates nothing.
        SheetLink(title: "Advanced") { edit(.init(model: model, profile: chosen)) }.padding(.bottom, 16)
    }

    private func row(_ name: String, _ figures: ModelFigures, on: Bool, line: Bool = true, hold: (() -> Void)? = nil, pick: @escaping () -> Void) -> some View {
        VStack(spacing: 0) {
            if line { RowLine(leading: 30) }
            HStack(spacing: 6) {
                HStack(spacing: 10) {
                    RadioMark(on: on)
                    Text(name).scaled(18, .medium).lineLimit(1)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                Text(figures.context.map(contextLabel) ?? "").foregroundStyle(Theme.figure).frame(width: 62, alignment: .trailing)
                Text(figures.speed.map(speedLabel) ?? "").fontWeight(.semibold).frame(width: 60, alignment: .trailing)
            }
            .scaled(16)
            .monospacedDigit()
            .frame(minHeight: 54)
            .contentShape(Rectangle())
            .onTapGesture { Haptics.tick(); pick() }
            .onLongPressGesture(minimumDuration: 0.35) {
                guard let hold else { return }
                UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                hold()
            }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(on ? [.isButton, .isSelected] : .isButton)
            .foregroundStyle(Theme.text)
        }
    }
}
