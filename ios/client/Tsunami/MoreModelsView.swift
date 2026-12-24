import SwiftUI

/// The models on the phone, ours that are not, and the way to every other one.
struct MoreModelsView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var menu: ModelMenu
    @Environment(\.pageDismiss) private var dismiss

    @State private var editing: ProfileEditor.Subject?
    @State private var held: String?
    @State private var exploring = false

    var body: some View {
        VStack(spacing: 0) {
            PageHeader(title: "Models") { dismiss() }
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    if !menu.mine.isEmpty {
                        title("Your models")
                        card(menu.mine, .mine) { engine.isBringing($0) ? "Loading…" : "\($0.quantLabel)  \($0.gib) GiB" } wrap: { item, row in
                            row.holdable(item.id, held: $held) { withAnimation(.snappy(duration: 0.18)) { held = item.id } }
                        }
                        .padding(.bottom, 28)
                    }
                    if !menu.recommended.isEmpty {
                        title("Recommended")
                        card(menu.recommended, .recommended, subtitle: state) { _, row in row }
                            .padding(.bottom, 26)
                    }
                    explore
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 40)
                .holdMenu($held, width: 200, left: 42, drop: 66, items: heldItems)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .foregroundStyle(Theme.text)
        .background(Theme.ground.ignoresSafeArea())
        .page(item: $editing) { subject in
            ProfileEditor(subject: subject, engine: engine)
        }
        .page(isPresented: $exploring) {
            OtherModelsView(engine: engine, downloads: downloads, speeds: speeds, menu: menu)
        }
        .onAppear {
            if LaunchSwitches.environment["TSUNAMI_MODELS"] != nil { exploring = true }
            #if DEBUG
            if DebugScreen.asked == .main || DebugScreen.asked == .explore { exploring = true }
            if DebugScreen.asked == .moreRemove { held = menu.mine.first?.id }
            #endif
        }
    }

    private func title(_ text: String) -> some View {
        Text(text).scaled(21, .semibold).padding(.bottom, 10).accessibilityAddTraits(.isHeader)
    }

    private func card<Row: View>(
        _ items: [ModelVariant], _ widths: ModelColumnWidths, subtitle: @escaping (ModelVariant) -> String,
        wrap: @escaping (ModelVariant, AnyView) -> Row
    ) -> some View {
        VStack(spacing: 0) {
            ModelColumnsHeader(widths: widths, top: 12)
            ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                // None between the column names and the first row; the others start at the name.
                if index > 0 { RowLine(leading: 42) }
                wrap(item, AnyView(
                    ModelColumns(widths: widths, model: item, figures: engine.figures(for: item, speeds: speeds), speeds: speeds, height: 62) {
                        HStack(spacing: 10) {
                            MakerLogo(name: "\(item.title) \(item.subtitle)")
                            VStack(alignment: .leading, spacing: 0) {
                                Text(item.shortTitle).scaled(18, .semibold)
                                    .minimumScaleFactor(0.85)
                                Text(subtitle(item)).scaled(14).monospacedDigit().foregroundStyle(Theme.muted)
                            }
                            .lineLimit(1)
                        }
                    } icon: {
                        DownloadControl(variant: item, downloads: downloads).padding(.trailing, -12.5)
                    }
                ))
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
        case .running(let fraction): "Downloading, \(Int(fraction * 100))%"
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

    private func edit(_ item: ModelVariant) { editing = .init(model: item, profile: engine.defaultProfile(of: item)) }

    private func heldItems(_ id: String) -> [HoldItem] {
        guard let item = menu.mine.first(where: { $0.id == id }) else { return [] }
        return [
            HoldItem(title: "Edit profiles") { edit(item) },
            HoldItem(title: "Delete \(item.gib) GiB", color: Theme.red) {
                if engine.loadedVariant?.id == item.id { engine.unload() }
                downloads.delete(variant: item)
            },
        ]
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
