import SwiftUI

/// The models on the phone with their profiles, ours that are not, and the way to every other one.
struct MoreModelsView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var menu: ModelMenu
    var title = "Model settings"
    @Environment(\.pageDismiss) private var dismiss

    @State private var editing: ProfileEditor.Subject?
    @State private var exploring = false

    var body: some View {
        VStack(spacing: 0) {
            PageHeader(title: title) { dismiss() }
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    let models = engine.groups(menu.mine)
                    let recommended = menu.recommended.filter { item in !models.contains { $0.id == item.repository } }
                    if !models.isEmpty {
                        heading("Your models")
                        mine(models).padding(.bottom, 28)
                    }
                    if !recommended.isEmpty {
                        heading("Recommended")
                        card(recommended)
                            .padding(.bottom, 26)
                    }
                    explore
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 40)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .foregroundStyle(Theme.text)
        .background(Theme.ground.ignoresSafeArea())
        .page(item: $editing) { subject in
            ProfileEditor(subject: subject, engine: engine, speeds: speeds, downloads: downloads)
        }
        .page(isPresented: $exploring) {
            OtherModelsView(engine: engine, downloads: downloads, speeds: speeds, menu: menu)
        }
        .onAppear {
            if LaunchSwitches.environment["TSUNAMI_MODELS"] != nil { exploring = true }
            #if DEBUG
            if DebugScreen.asked == .main || DebugScreen.asked == .explore { exploring = true }
            #endif
        }
    }

    private func heading(_ text: String) -> some View {
        Text(text).scaled(21, .semibold).padding(.bottom, 10).accessibilityAddTraits(.isHeader)
    }

    // MARK: your models

    private func mine(_ models: [ModelGroup]) -> some View {
        VStack(spacing: 0) {
            ProfileColumns {
                Text("Profile")
            } quant: { Text("Quant") } context: { Text("Context") } speed: { Text("~tok/s") }
                .scaled(14)
                .foregroundStyle(Theme.muted)
                .padding(.leading, 42)
                .padding(.trailing, 18)
                .padding(.top, 12)
                .padding(.bottom, 2)
            ForEach(Array(models.enumerated()), id: \.element.id) { index, model in
                if index > 0 { RowLine() }
                HStack(spacing: 10) {
                    MakerLogo(name: "\(model.quants[0].quant.title) \(model.id)")
                    Text(model.name).scaled(18, .semibold).lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
                        .accessibilityAddTraits(.isHeader)
                    Button { if let quant = engine.defaultQuant(of: model) ?? model.quants.first?.quant { editing = .init(model: quant, profile: nil, isNew: true) } } label: {
                        GlyphIcon(.plus, size: 20).foregroundStyle(Theme.muted).frame(width: 44, height: 44).contentShape(Rectangle())
                    }
                    .buttonStyle(Bare())
                    .accessibilityLabel("New profile of \(model.name)")
                    .padding(.trailing, -13)
                }
                .frame(minHeight: 60)
                ForEach(model.quants) { group in
                    if group.isHere { profile(nil, of: group, in: model) }
                    ForEach(group.profiles) { profile($0, of: group, in: model) }
                    if let error = downloads.error(of: group.quant) {
                        Text(error).scaled(14).foregroundStyle(Theme.muted).frame(maxWidth: .infinity, alignment: .leading).padding(.leading, 42).padding(.bottom, 10)
                    }
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 6)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 24))
    }

    /// One profile of a model (none: the quant's automatic setting); a tap opens it.
    private func profile(_ saved: TsunamiStore.Profile?, of group: QuantProfiles, in model: ModelGroup) -> some View {
        let quant = group.quant, name = saved?.name ?? "Default"
        let figures = saved.map { engine.figures(of: $0, model: quant) } ?? engine.automaticFigures(of: quant)
        let inUse = engine.chatModel?.id == quant.id && group.profiles.first(where: \.isDefault)?.id == saved?.id
        return VStack(spacing: 0) {
            RowLine()
            HStack(spacing: 4) {
                ProfileColumns {
                    VStack(alignment: .leading, spacing: 0) {
                        Text(name).scaled(16, .medium).foregroundStyle(Theme.text)
                        if engine.isBringing(quant), inUse {
                            Text(engine.loadProgress.map { "Loading \(Int($0 * 100))%" } ?? "Loading…").scaled(13).monospacedDigit().foregroundStyle(Theme.muted)
                        } else if !group.isHere {
                            Text(downloads.stage(of: quant) == nil ? "Not downloaded" : state(of: quant)).scaled(13).monospacedDigit().foregroundStyle(Theme.muted).minimumScaleFactor(0.85)
                        }
                    }
                } quant: {
                    Text(quant.quantLabel).scaled(14).foregroundStyle(Theme.muted)
                } context: {
                    Text(figures.context.map(contextLabel) ?? "").foregroundStyle(Theme.figure)
                } speed: {
                    // The clock works out a quant's own setting; a profile's speed comes from its page.
                    if saved == nil {
                        SpeedFigure(model: quant, speed: figures.speed, speeds: speeds)
                    } else if let speed = figures.speed {
                        Text(speedLabel(speed)).fontWeight(.semibold).foregroundStyle(Theme.text)
                    }
                }
                .scaled(16)
                GlyphIcon(.forward, size: 18).foregroundStyle(Theme.faint).padding(.trailing, -4).accessibilityHidden(true)
            }
            .frame(minHeight: 50)
        }
        .padding(.leading, 42)
        .overlay(alignment: .leading) {
            if inUse, engine.isBringing(quant) {
                Spinner().padding(.leading, 7).accessibilityHidden(true)
            } else if inUse {
                GlyphIcon(.tick, size: 18, line: 2.4).foregroundStyle(Theme.text).padding(.leading, 7).accessibilityHidden(true)
            }
        }
        .contentShape(Rectangle())
        .onTapGesture { editing = .init(model: quant, profile: saved) }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(model.name), \(name), \(quant.quantLabel)")
        .accessibilityValue(figures.speed.map { "\(speedLabel($0)) tokens per second" } ?? "")
        .accessibilityAddTraits(inUse ? [.isButton, .isSelected] : .isButton)
        .accessibilityAction { editing = .init(model: quant, profile: saved) }
        .accessibilityIdentifier("profile-\(name)-\(quant.quantLabel)")
    }

    // MARK: recommended

    private func card(_ items: [ModelVariant]) -> some View {
        VStack(spacing: 0) {
            ModelColumnsHeader(widths: .recommended, top: 12)
            ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                // None between the column names and the first row; the others start at the name.
                if index > 0 { RowLine(leading: 42) }
                ModelColumns(widths: .recommended, model: item, figures: engine.figures(for: item, speeds: speeds), speeds: speeds, height: 62) {
                    HStack(spacing: 10) {
                        MakerLogo(name: "\(item.title) \(item.subtitle)")
                        VStack(alignment: .leading, spacing: 0) {
                            Text(item.shortTitle).scaled(18, .semibold)
                            Text(state(of: item)).scaled(14).monospacedDigit().foregroundStyle(Theme.muted)
                        }
                        .lineLimit(1)
                    }
                } icon: {
                    DownloadControl(variant: item, downloads: downloads).padding(.trailing, -12.5)
                }
                if let error = downloads.error(of: item) {
                    Text(error).scaled(14).foregroundStyle(Theme.muted).frame(maxWidth: .infinity, alignment: .leading).padding(.bottom, 10)
                }
            }
        }
        .padding(.horizontal, 16)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 24))
    }

    /// The quant, or how its download is going.
    private func state(of item: ModelVariant) -> String {
        switch downloads.stage(of: item) {
        case .running(let fraction): "Downloading \(Int(fraction * 100))%"
        case .waiting: "Waiting"
        case .noNetwork: downloads.waitingText
        case .stopped(let fraction): "Stopped at \(Int(fraction * 100))%"
        case nil: "\(item.quantLabel)  \(item.gib) GiB"
        }
    }

    private var explore: some View {
        Button { exploring = true } label: {
            HStack(spacing: 12) {
                Text("🤗").scaled(22).accessibilityHidden(true)
                Text("Add other models from Hugging Face").scaled(18, .medium).lineLimit(1).minimumScaleFactor(0.8)
                Spacer(minLength: 0)
                GlyphIcon(.forward, size: 18).flushRight().foregroundStyle(Theme.muted)
            }
            .padding(.horizontal, 18)
            .frame(minHeight: 60)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 24))
            .contentShape(Rectangle())
        }
        .buttonStyle(Bare())
    }
}

/// The columns of a model's profiles.
private struct ProfileColumns<Name: View, Quant: View, Context: View, Speed: View>: View {
    @ViewBuilder let name: Name
    @ViewBuilder let quant: Quant
    @ViewBuilder let context: Context
    @ViewBuilder let speed: Speed

    var body: some View {
        HStack(spacing: 4) {
            name.frame(maxWidth: .infinity, alignment: .leading)
            quant.frame(width: 70, alignment: .leading)
            context.frame(width: 52, alignment: .trailing)
            speed.frame(width: 62, alignment: .trailing)
        }
        .monospacedDigit()
        .lineLimit(1)
    }
}

/// A full page's title between its back button and an equal space.
struct PageHeader: View {
    let title: String
    let back: () -> Void

    var body: some View {
        ZStack {
            Text(title).scaled(18, .semibold).accessibilityAddTraits(.isHeader)
            HStack {
                Button(action: back) { GlyphIcon(.back).frame(width: 44, height: 44).contentShape(Rectangle()) }
                    .buttonStyle(Bare())
                    .accessibilityLabel("Back")
                Spacer()
            }
        }
        .foregroundStyle(Theme.text)
        .frame(height: 44)
        .padding(.horizontal, 10)
        .padding(.top, -6)
        .padding(.bottom, 10)
    }
}
