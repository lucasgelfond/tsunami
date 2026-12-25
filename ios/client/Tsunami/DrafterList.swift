import SwiftUI

/// The drafters of the model on the profile page, by what they run on: how much faster each makes it, its size and its
/// download. A tap on one only puts it on the page's controls.
struct DrafterList: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var settings: ProfileSettings
    @ObservedObject var downloads: DownloadManager
    let close: () -> Void

    @State private var query = ""
    @State private var found: [Drafter] = []
    /// The search `found` answers.
    @State private var answered: String?
    @State private var failed = false

    private var text: String { query.trimmingCharacters(in: .whitespaces) }
    /// Those at hand, then what Hugging Face has.
    private var shown: [Drafter] {
        let here = Drafters.known(for: settings.model)
        return (text.isEmpty ? here : []) + found.filter { drafter in !text.isEmpty || !here.contains { $0.id == drafter.id } }
    }

    var body: some View {
        let _ = downloads.revision
        VStack(spacing: 20) {
            VStack(spacing: 12) {
                SheetHeader(title: "Drafter", glyph: .close, label: "Close", action: close)
                field
            }
            ScrollView {
                VStack(spacing: 20) {
                    none
                    section("Neural Engine (CoreML)", .neuralEngine)
                    section("GPU", .gpu)
                }
            }
            .scrollBounceBehavior(.basedOnSize)
            .scrollDismissesKeyboard(.immediately)
            .frame(maxHeight: 520)
            .fixedSize(horizontal: false, vertical: true)
        }
        .task(id: text) { await search() }
    }

    private var field: some View {
        HStack(spacing: 10) {
            GlyphIcon(.search, size: 18).foregroundStyle(Theme.muted)
            TextField("", text: $query, prompt: Text("Search Hugging Face").foregroundStyle(Theme.muted))
                .accessibilityLabel("Search Hugging Face")
                .scaled(16)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .submitLabel(.search)
        }
        .padding(.horizontal, 14)
        .frame(height: 44)
        .background(Theme.sheetCard, in: RoundedRectangle(cornerRadius: 12))
    }

    private var none: some View {
        let on = settings.drafter == nil
        return HStack(spacing: 10) {
            RadioMark(on: on)
            Text("None").scaled(17, .medium)
            Spacer()
        }
        .frame(height: 50)
        .contentShape(Rectangle())
        .onTapGesture { pick(nil) }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(on ? [.isButton, .isSelected] : .isButton)
        .accessibilityIdentifier("drafter-none")
        .modifier(DrafterCard())
    }

    private func section(_ title: String, _ hardware: DrafterLabel.Hardware) -> some View {
        let rows = shown.filter { $0.label.hardware == hardware }
        return VStack(alignment: .leading, spacing: 8) {
            Text(title).scaled(15, .semibold).padding(.leading, 18).accessibilityAddTraits(.isHeader)
            VStack(spacing: 0) {
                if rows.isEmpty {
                    empty.frame(maxWidth: .infinity, minHeight: 50, alignment: .leading)
                } else {
                    columns { Text("Name").padding(.leading, 30) } speed: { Text("Speed") } size: { Text("Size") } icon: { Color.clear.frame(height: 1) }
                        .scaled(14)
                        .foregroundStyle(Theme.muted)
                        .padding(.top, 10)
                        .padding(.bottom, 2)
                    ForEach(rows) { drafter in
                        if drafter.id != rows.first?.id { RowLine(leading: 30) }
                        row(drafter)
                    }
                }
            }
            .modifier(DrafterCard())
        }
    }

    @ViewBuilder private var empty: some View {
        if answered == text {
            Text(failed ? "Couldn’t reach Hugging Face" : "None found").scaled(16).foregroundStyle(Theme.muted)
        } else {
            Skeleton(width: 180, height: 16)
        }
    }

    private func row(_ drafter: Drafter) -> some View {
        let on = settings.drafter?.id == drafter.id
        // One with no room at this setting is shown, but can't be chosen.
        let off = !on && !settings.fits(drafter)
        return columns {
            HStack(spacing: 10) {
                RadioMark(on: on)
                VStack(alignment: .leading, spacing: 2) {
                    Text(drafter.label.text.replacingOccurrences(of: ", \(drafter.label.hardware.rawValue)", with: "")).scaled(16, .medium)
                    Text(downloads.error(of: drafter) ?? drafter.owner)
                        .scaled(13).foregroundStyle(downloads.error(of: drafter) == nil ? Theme.muted : Theme.ringOrange)
                }
                .minimumScaleFactor(0.8)
            }
        } speed: {
            speed(drafter)
        } size: {
            Text(StorageText.size(drafter.bytes)).foregroundStyle(Theme.muted)
        } icon: {
            DownloadMark(name: drafter.label.text, stage: downloads.stage(of: drafter), isHere: drafter.isOnPhone, waiting: downloads.waitingText) {
                downloads.download(drafter)
            } stop: {
                downloads.stop(drafter)
            }
            .padding(.trailing, -12.5)
        }
        .scaled(16)
        .frame(height: 58)
        .contentShape(Rectangle())
        .onTapGesture { pick(drafter) }
        .opacity(off ? 0.4 : 1)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(drafter.label.text), \(drafter.owner)")
        .accessibilityAddTraits(on ? [.isButton, .isSelected] : .isButton)
        .accessibilityIdentifier("drafter-\(drafter.id)")
        .disabled(off)
    }

    /// What it was here. Before that a clock to time it, or an estimate while it is not on the phone.
    @ViewBuilder private func speed(_ drafter: Drafter) -> some View {
        let speedup = settings.speedup(of: drafter)
        if engine.timingDrafter == drafter.id {
            Spinner().accessibilityLabel("Timing")
        } else if engine.drafterTimingFailed == drafter.id {
            Text("Can’t run").scaled(13).foregroundStyle(Theme.ringOrange)
        } else if drafter.isOnPhone, speedup?.isMeasured != true, ModelCatalog.isDownloaded(settings.model) {
            Button { Haptics.tick(); settings.time(drafter) } label: {
                GlyphIcon(.clock, size: 20).frame(width: 64, height: 44, alignment: .trailing).contentShape(Rectangle())
            }
            .buttonStyle(Bare())
            // One at a time: it takes the model too.
            .disabled(engine.timingDrafter != nil)
            .accessibilityLabel("Time \(drafter.label.text)")
        } else if let speedup {
            Text(speedup.text).fontWeight(.semibold).minimumScaleFactor(0.8)
        }
    }

    private func columns<Name: View, Speed: View, Size: View, Icon: View>(
        @ViewBuilder _ name: () -> Name, @ViewBuilder speed: () -> Speed, @ViewBuilder size: () -> Size, @ViewBuilder icon: () -> Icon
    ) -> some View {
        HStack(spacing: 8) {
            name().frame(maxWidth: .infinity, alignment: .leading)
            speed().frame(width: 64, alignment: .trailing)
            size().frame(width: 70, alignment: .trailing)
            icon().frame(width: 26, alignment: .trailing)
        }
        .monospacedDigit()
        .lineLimit(1)
    }

    private func pick(_ drafter: Drafter?) {
        Haptics.tick()
        settings.set(drafter)
        close()
    }

    private func search() async {
        let asked = text
        if !asked.isEmpty { try? await Task.sleep(for: .seconds(0.35)) }
        guard !Task.isCancelled else { return }
        let answer = try? await Drafters.search(asked, for: settings.model)
        guard !Task.isCancelled else { return }
        (found, failed, answered) = (answer ?? [], answer == nil, asked)
    }
}

private struct DrafterCard: ViewModifier {
    func body(content: Content) -> some View {
        content.padding(.horizontal, 18).background(Theme.sheetCard, in: RoundedRectangle(cornerRadius: 24))
    }
}
