import SwiftUI

/// The round look of the chat's top-bar buttons: 48 pt, translucent dark grey, a hairline edge.
extension View {
    func topCircle() -> some View {
        frame(width: 48, height: 48)
            .background(Circle().fill(Theme.circle))
            .overlay(Circle().strokeBorder(Theme.circleEdge, lineWidth: 1))
            .contentShape(Circle())
    }
}

extension ContextUsage.Tone {
    var color: Color {
        switch self {
        case .blue: Theme.ringBlue
        case .orange: Theme.ringOrange
        case .red: Theme.ringRed
        }
    }
}

extension ContextUsage.Part {
    var color: Color {
        switch self {
        case .messages: Theme.weightsPart
        case .files: Theme.expertsPart
        case .tools: Theme.contextPart
        case .system: Theme.otherPart
        case .reasoning: Theme.drafterPart
        case .free: Theme.inset
        }
    }
}

/// How much of the context is used: a thin ring in a 22 pt box.
struct ContextRing: View {
    let fraction: Double
    let tone: ContextUsage.Tone
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            Circle().stroke(Theme.ringTrack, lineWidth: 1.8)
            Circle()
                .trim(from: 0, to: max(fraction, 0.015))
                .stroke(tone.color, style: StrokeStyle(lineWidth: 1.8, lineCap: .round))
                .rotationEffect(.degrees(-90))
        }
        .frame(width: 17, height: 17)
        .frame(width: 22, height: 22)
        .animation(reduceMotion ? nil : .easeOut(duration: 0.25), value: fraction)
        .accessibilityHidden(true)
    }
}

/// The ring in the top bar. Not there while there is no count.
struct ContextButton: View {
    @ObservedObject var meter: ContextMeter
    let open: () -> Void

    var body: some View {
        if let usage = meter.usage {
            Button(action: open) {
                ContextRing(fraction: usage.fraction, tone: usage.tone)
                    .frame(width: 48, height: 48)
                    .background(Circle().fill(Theme.button))
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Context")
            .accessibilityValue(usage.usedText)
            .accessibilityIdentifier("context-ring-\(usage.tone.rawValue)")
        }
    }
}

/// What fills the context, as tall as what it holds.
struct ContextSheet: View {
    @ObservedObject var meter: ContextMeter
    let close: () -> Void
    /// The file the chat wrote last, if any.
    var file: String?
    /// Start a new chat, with this in the composer.
    var newChat: (String?) -> Void = { _ in }
    @State private var height: CGFloat = 480

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                Text("Context").scaled(17, .semibold)
                HStack {
                    Button(action: close) {
                        GlyphIcon(.close, size: 16, line: 2).foregroundStyle(Theme.text)
                            .frame(width: 44, height: 44)
                            .background(Circle().fill(Theme.button))
                            .contentShape(Circle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Close")
                    Spacer()
                }
            }
            if let usage = meter.usage {
                card(usage)
                if let offer = ContextUsage.NewChatOffer.of(usage, file: file) { newChatButton(offer) }
            }
        }
        .padding(.horizontal, 20)
        .padding(.top, 26)
        .padding(.bottom, 8)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxHeight: .infinity, alignment: .top)
        .background(Theme.sheet)
        .onChange(of: meter.usage == nil) { _, none in if none { close() } }
        .presentationDetents([.height(height)])
        .presentationDragIndicator(.visible)
        .presentationBackground(Theme.sheet)
        .accessibilityElement(children: .contain)
    }

    private func newChatButton(_ offer: ContextUsage.NewChatOffer) -> some View {
        Button {
            Haptics.firm()
            newChat(offer.prefill)
            close()
        } label: {
            Text(offer.label).scaled(17, .semibold).foregroundStyle(Theme.onMain)
                .frame(maxWidth: .infinity).frame(height: 52)
                .background(Theme.main, in: Capsule())
        }
        .buttonStyle(.plain)
        .padding(.top, 12)
        .accessibilityIdentifier("context-new-chat")
    }

    /// The content sits on the sheet itself: no card.
    private func card(_ usage: ContextUsage) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                Text("Context window").scaled(19, .semibold)
                Spacer(minLength: 8)
                Text(usage.usedText).scaled(16).monospacedDigit().foregroundStyle(.secondary)
            }
            .padding(.top, 22)
            GeometryReader { geometry in
                HStack(spacing: ContextUsage.gap) {
                    ForEach(usage.segments(width: geometry.size.width), id: \.part) { segment in
                        Rectangle().fill(segment.part.color).frame(width: segment.width)
                            .overlay {
                                if let label = segment.label { Text(label).scaled(13, .semibold).foregroundStyle(.white).fixedSize() }
                            }
                    }
                    Spacer(minLength: 0)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(height: 40)
            .background(Theme.inset)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .padding(.top, 18)
            .accessibilityElement(children: .ignore)
            .accessibilityIdentifier("context-bar")
            .accessibilityLabel("Context bar")
            Text(usage.totalText).scaled(15).monospacedDigit().foregroundStyle(.secondary)
                .padding(.top, 10)
            VStack(spacing: 0) {
                ForEach(usage.rows) { row in
                    let free = row.part == .free
                    HStack(spacing: 0) {
                        Circle().fill(row.part.color).frame(width: 8, height: 8).frame(width: 16, alignment: .leading)
                        Text(row.name).lineLimit(1)
                        Spacer(minLength: 8)
                        Text(ContextUsage.tokens(row.tokens)).frame(width: 64, alignment: .trailing)
                        Text(ContextUsage.percent(usage.share(row.tokens))).foregroundStyle(.secondary).frame(width: 52, alignment: .trailing)
                    }
                    .monospacedDigit()
                    .scaled(16)
                    .foregroundStyle(free ? Color.secondary : Color.primary)
                    .frame(minHeight: 40)
                    .accessibilityElement(children: .ignore)
                    .accessibilityIdentifier("context-row-\(row.part.rawValue)")
                    .accessibilityLabel(row.name)
                    .accessibilityValue("\(ContextUsage.tokens(row.tokens)), \(ContextUsage.percent(usage.share(row.tokens)))")
                }
            }
            .padding(.top, 10)
        }
        .accessibilityElement(children: .contain)
    }
}
