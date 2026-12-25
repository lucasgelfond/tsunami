import SwiftUI

/// The quants of the model on the profile page: what each would give on this phone, its size and its download. A tap on
/// one only puts it on the page's controls.
struct QuantList: View {
    @ObservedObject var settings: ProfileSettings
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var downloads: DownloadManager
    let close: () -> Void
    /// Those too big as the list opened. One found to be so while it is open stays, so that no row moves under a finger.
    @State private var tooBig: Set<String>?

    private var nowTooBig: Set<String> { Set(settings.quants.filter { settings.isTooBig($0) && $0.id != settings.model.id }.map(\.id)) }

    var body: some View {
        let _ = downloads.revision
        let left = tooBig ?? nowTooBig
        let shown = settings.quants.filter { !left.contains($0.id) }
        let hidden = settings.quants.count - shown.count
        VStack(spacing: 12) {
            SheetHeader(title: "Quant", glyph: .close, label: "Close", action: close)
            VStack(spacing: 0) {
                columns {
                    Text("Name").padding(.leading, 30)
                } context: { Text("Context") } speed: { Text("~tok/s") } size: { Text("Size") } icon: { Color.clear.frame(height: 1) }
                    .scaled(14)
                    .foregroundStyle(Theme.muted)
                    .padding(.top, 10)
                    .padding(.bottom, 2)
                ScrollView {
                    VStack(spacing: 0) {
                        ForEach(Array(shown.enumerated()), id: \.element.id) { index, quant in
                            if index > 0 { RowLine(leading: 30) }
                            row(quant)
                        }
                    }
                }
                .scrollBounceBehavior(.basedOnSize)
                .frame(maxHeight: min(CGFloat(shown.count) * 50.5, 520))
            }
            .padding(EdgeInsets(top: 4, leading: 18, bottom: 6, trailing: 18))
            .background(Theme.sheetCard, in: RoundedRectangle(cornerRadius: 24))
            if let note = note(hidden: hidden) {
                Text(note).scaled(14).monospacedDigit().foregroundStyle(Theme.muted)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 18)
            }
        }
        .onAppear { tooBig = nowTooBig }
    }

    private func note(hidden: Int) -> String? {
        if settings.isPlanningQuants { return "Planning, \(settings.plannedQuants) of \(settings.quants.count) quants" }
        return hidden > 0 ? "\(hidden) more \(hidden == 1 ? "is" : "are") too big for this iPhone" : nil
    }

    private func row(_ quant: ModelVariant) -> some View {
        let figures = settings.figures(of: quant)
        let on = quant.id == settings.model.id
        return columns {
            HStack(spacing: 10) {
                RadioMark(on: on)
                Text(quant.quantLabel).scaled(17, .medium)
            }
        } context: {
            Text(figures.context.map(contextLabel) ?? "").foregroundStyle(Theme.figure)
        } speed: {
            if settings.isTooBig(quant), !on {
                Text("Too big").scaled(13).fixedSize().foregroundStyle(Theme.muted)
            } else if let speed = figures.speed {
                Text(speedLabel(speed)).fontWeight(.semibold)
            } else if speeds.running.contains(quant.id) {
                Spinner().accessibilityLabel("Planning")
            }
        } size: {
            Text(StorageText.size(quant.downloadBytes)).foregroundStyle(Theme.muted)
        } icon: {
            DownloadControl(variant: quant, downloads: downloads).padding(.trailing, -12.5)
        }
        .scaled(16)
        .frame(height: 50)
        .contentShape(Rectangle())
        .onTapGesture {
            Haptics.tick()
            settings.set(quant: quant)
            close()
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(quant.quantLabel)
        .accessibilityAddTraits(on ? [.isButton, .isSelected] : .isButton)
        .accessibilityIdentifier("quant-\(quant.quantLabel)")
    }

    private func columns<Name: View, Context: View, Speed: View, Size: View, Icon: View>(
        @ViewBuilder _ name: () -> Name, @ViewBuilder context: () -> Context, @ViewBuilder speed: () -> Speed,
        @ViewBuilder size: () -> Size, @ViewBuilder icon: () -> Icon
    ) -> some View {
        HStack(spacing: 4) {
            name().frame(maxWidth: .infinity, alignment: .leading)
            context().frame(width: 56, alignment: .trailing)
            speed().frame(width: 54, alignment: .trailing)
            size().frame(width: 74, alignment: .trailing)
            icon().frame(width: 30, alignment: .trailing)
        }
        .monospacedDigit()
        .lineLimit(1)
    }
}
