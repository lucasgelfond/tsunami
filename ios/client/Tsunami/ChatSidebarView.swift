import SwiftUI

/// The chats: pinned, then recent, with search behind its icon. Holding a chat offers
/// Pin and Delete.
struct ChatSidebarView: View {
    let chats: [ChatSummary]
    let activeChatId: String
    var onNewChat: () -> Void
    var onSelectChat: (ChatSummary) -> Void
    var onTogglePin: (ChatSummary) -> Void
    var onDeleteChat: (ChatSummary) -> Void
    var onSearch: () -> Void
    var onStorage: () -> Void
    var onClose: () -> Void

    static let width: CGFloat = 320

    @State private var held: String?
    /// Sizes after the design, each growing with the phone's text size.
    @ScaledMetric(relativeTo: .body) private var rowHeight: CGFloat = ChatList.row
    @ScaledMetric(relativeTo: .body) private var chatFont: CGFloat = ChatList.title
    @ScaledMetric(relativeTo: .body) private var iconSize: CGFloat = ChatList.icon
    @ScaledMetric(relativeTo: .body) private var sectionFont: CGFloat = ChatList.section
    @ScaledMetric(relativeTo: .title2) private var nameFont: CGFloat = 23

    var body: some View {
        let _ = RenderStats.body("sidebar")
        VStack(alignment: .leading, spacing: 0) {
            header
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    section("Pinned", chats.filter(\.pinned))
                    section("Recents", chats.filter { !$0.pinned })
                }
                .padding(.bottom, 28)
            }
            // The list goes under a fade above the button.
            .mask {
                VStack(spacing: 0) {
                    Theme.main
                    LinearGradient(colors: [.black, .clear], startPoint: .top, endPoint: .bottom).frame(height: 28)
                }
            }

            Button {
                onNewChat()
                onClose()
            } label: {
                HStack(spacing: 8) {
                    GlyphIcon(.plus, size: 18)
                    Text("New session").scaled(18, .semibold)
                }
                    .foregroundStyle(Theme.onMain)
                    .frame(maxWidth: .infinity)
                    .frame(height: 52)
                    .background(Theme.main, in: Capsule())
            }
            .buttonStyle(.plain)
            .padding(.top, 8)
        }
        .padding(.horizontal, 12)
        .padding(.top, -8)
        .frame(width: Self.width)
        .frame(maxHeight: .infinity, alignment: .top)
        .onAppear {
            #if DEBUG
            if DebugScreen.asked == .sidebarHold { held = chats.filter { !$0.pinned }.dropFirst().first?.id }
            #endif
        }
        .holdMenu($held, width: 240, left: 12, drop: rowHeight + 10, items: items)
        .background(Theme.ground.ignoresSafeArea())
    }

    private var header: some View {
        // Align the wave mark, the cap-height center of "Tsunami", and the 48 pt round buttons
        // on one horizontal centerline matching ContentView.topBar (48 pt tall, -8 pt top padding).
        let capHeight = UIFont.systemFont(ofSize: nameFont, weight: .semibold).capHeight
        return HStack(alignment: .capMiddle, spacing: 0) {
            HStack(alignment: .capMiddle, spacing: 11) {
                TsunamiWave(color: Theme.main)
                    .frame(width: 34 * nameFont / 23, height: 24 * nameFont / 23)
                    .accessibilityHidden(true)
                Text("Tsunami")
                    .font(.system(size: nameFont, weight: .semibold))
                    .lineLimit(1).minimumScaleFactor(0.6)
                    .alignmentGuide(.capMiddle) { $0[.firstTextBaseline] - capHeight / 2 }
            }
            Spacer(minLength: 8)
            // The two round buttons of the header, each 48 pt, on the system's translucent fill.
            HStack(spacing: 12) {
                Button(action: onStorage) {
                    GlyphIcon(.gear, size: 22).foregroundStyle(.secondary)
                        .frame(width: 48, height: 48)
                        .background(Color(uiColor: .secondarySystemFill), in: Circle())
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Storage")
                Button(action: onSearch) {
                    GlyphIcon(.search, size: 22).foregroundStyle(.secondary)
                        .frame(width: 48, height: 48)
                        .background(Color(uiColor: .secondarySystemFill), in: Circle())
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Search chats")
            }
        }
        .foregroundStyle(Theme.text)
        .frame(height: 48)
        .padding(.leading, 12)
        .padding(.bottom, 14)
    }

    @ViewBuilder private func section(_ title: String, _ chats: [ChatSummary]) -> some View {
        if !chats.isEmpty {
            Text(title)
                .font(.system(size: sectionFont, weight: .medium))
                .foregroundStyle(Theme.muted)
                .padding(.horizontal, 12)
                .padding(.top, 20)
                .padding(.bottom, 8)
            ForEach(chats) { row($0) }
        }
    }

    private func row(_ chat: ChatSummary) -> some View {
        HStack(spacing: ChatList.gap) {
            GlyphIcon(.chat, size: iconSize).foregroundStyle(Theme.muted)
            Text(chat.title).font(.system(size: chatFont, weight: .medium)).lineLimit(1).truncationMode(.tail)
            Spacer(minLength: 0)
        }
        .foregroundStyle(Theme.text)
        .padding(.horizontal, 12)
        .frame(minHeight: rowHeight)
        .background(chat.id == activeChatId || chat.id == held ? Theme.button : .clear, in: RoundedRectangle(cornerRadius: 14))
        .holdable(chat.id, held: $held) {
            onSelectChat(chat)
            onClose()
        }
        .accessibilityElement(children: .combine)
        .accessibilityAction(named: chat.pinned ? "Unpin" : "Pin") { onTogglePin(chat) }
        .accessibilityAction(named: "Delete") { onDeleteChat(chat) }
    }

    private func items(_ id: String) -> [HoldItem] {
        guard let chat = chats.first(where: { $0.id == id }) else { return [] }
        return [
            HoldItem(title: chat.pinned ? "Unpin" : "Pin", glyph: .pin) { onTogglePin(chat) },
            HoldItem(title: "Delete", glyph: .trash, color: Theme.red) { onDeleteChat(chat) },
        ]
    }
}

private extension VerticalAlignment {
    private enum CapMiddle: AlignmentID {
        static func defaultValue(in d: ViewDimensions) -> CGFloat { d[VerticalAlignment.center] }
    }
    /// The middle of a capital letter, for things that stand beside a word.
    static let capMiddle = VerticalAlignment(CapMiddle.self)
}
