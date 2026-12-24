import SwiftUI

/// Search over every chat's title and messages.
enum ChatSearch {
    struct Hit: Identifiable, Hashable {
        let chat: String
        /// Not the chat's own id: the list of every chat uses that, and a lazy stack would
        /// keep those rows when results take their place.
        var id: String { "hit " + chat }
        let title: String
        let date: Date
        /// The message holding the first match; none where only the title matches.
        let message: UUID?
        /// The text around that match, or the chat's opening; and the match in it.
        let snippet: String
        let match: Range<String.Index>?
    }

    private static let options: String.CompareOptions = [.caseInsensitive, .diacriticInsensitive]
    static func range(of query: String, in text: String) -> Range<String.Index>? {
        query.isEmpty ? nil : text.range(of: query, options: options)
    }

    /// Chats holding `query` in any letter case or accent, newest first. Cancelling the
    /// calling task stops it.
    static func hits(for query: String, in sessions: [ChatSession]) async -> [Hit] {
        let search = Task.detached(priority: .userInitiated) { () -> [Hit] in
            var found: [Hit] = []
            for session in sessions.sorted(by: { $0.updatedAt > $1.updatedAt }) {
                if Task.isCancelled { return [] }
                if let hit = hit(in: session, for: query) { found.append(hit) }
            }
            return found
        }
        return await withTaskCancellationHandler { await search.value } onCancel: { search.cancel() }
    }

    private static func hit(in session: ChatSession, for query: String) -> Hit? {
        for message in session.messages {
            guard let range = range(of: query, in: message.content) else { continue }
            let (snippet, match) = excerpt(of: message.content, around: range)
            return Hit(chat: session.id, title: session.title, date: session.updatedAt, message: message.id, snippet: snippet, match: match)
        }
        guard !session.messages.isEmpty, range(of: query, in: session.title) != nil else { return nil }
        let opening = flat(session.preview.prefix(120))
        return Hit(chat: session.id, title: session.title, date: session.updatedAt, message: nil, snippet: opening, match: nil)
    }

    private static func flat(_ part: Substring) -> String { String(part.map { $0.isNewline ? " " : $0 }) }

    /// `text` on one line from a few words before `range`, or from its start where the
    /// match is near it.
    private static func excerpt(of text: String, around range: Range<String.Index>) -> (String, Range<String.Index>) {
        var start = text.startIndex
        if let near = text.index(range.lowerBound, offsetBy: -22, limitedBy: text.startIndex), near > text.startIndex {
            let before = text.index(range.lowerBound, offsetBy: -12)
            start = text[..<before].lastIndex(where: \.isWhitespace).map { text.index(after: $0) } ?? before
        }
        let end = text.index(range.upperBound, offsetBy: 90, limitedBy: text.endIndex) ?? text.endIndex
        let before = (start > text.startIndex ? "…" : "") + flat(text[start..<range.lowerBound])
        let match = flat(text[range])
        let snippet = before + match + flat(text[range.upperBound..<end])
        let from = snippet.index(snippet.startIndex, offsetBy: before.count)
        return (snippet, from..<snippet.index(from, offsetBy: match.count))
    }

    static func day(_ date: Date) -> String {
        let calendar = Calendar.current
        if calendar.isDateInToday(date) { return "Today" }
        if calendar.isDateInYesterday(date) { return "Yesterday" }
        let days = calendar.dateComponents([.day], from: date, to: Date()).day ?? 0
        return days < 5 ? date.formatted(.dateTime.weekday(.wide)) : date.formatted(.dateTime.month(.abbreviated).day())
    }
}

/// The search page over the sidebar: every chat until something is typed, then those that
/// mention it.
struct ChatSearchView: View {
    let sessions: [ChatSession]
    /// Open this chat at this message (none: where it ends).
    let open: (String, UUID?) -> Void
    let close: () -> Void

    @State var query = ""
    @State private var hits: [ChatSearch.Hit] = []
    /// The query `hits` answers.
    @State private var answered = ""
    @FocusState private var focused: Bool

    private var wanted: String { query.trimmingCharacters(in: .whitespacesAndNewlines) }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 6) {
                HStack(spacing: 10) {
                    GlyphIcon(.search, size: 18).foregroundStyle(Theme.muted)
                    TextField("", text: $query, prompt: Text("Search chats").foregroundStyle(Theme.faint))
                        .scaled(18)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .submitLabel(.search)
                        .focused($focused)
                        .accessibilityLabel("Search chats")
                    if !query.isEmpty {
                        Button { query = "" } label: {
                            GlyphIcon(.close, size: 18).foregroundStyle(Theme.muted).frame(width: 42, height: 42).contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Clear")
                    }
                }
                .padding(.leading, 14)
                .padding(.trailing, 4)
                .frame(minHeight: 46)
                .background(Theme.card, in: RoundedRectangle(cornerRadius: 14))
                Button(action: close) {
                    Text("Cancel").scaled(18, .medium).padding(.leading, 8).padding(.trailing, 4)
                        .frame(height: 44).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    Text(wanted.isEmpty ? "Recents" : " ")
                        .scaled(ChatList.section, .medium).foregroundStyle(Theme.muted)
                        .padding(.top, 20).padding(.bottom, 8)
                    if wanted.isEmpty {
                        ForEach(sessions) { chat in
                            row(chat.title, chat.updatedAt, snippet: nil) { open(chat.id, nil) }
                        }
                    } else {
                        ForEach(hits) { hit in
                            row(hit.title, hit.date, snippet: Self.marked(hit.snippet, hit.match)) { open(hit.chat, hit.message) }
                        }
                        if hits.isEmpty, answered == wanted {
                            Text("No chats mention “\(wanted)”.").scaled(18).foregroundStyle(Theme.muted).padding(.vertical, 8)
                        }
                    }
                }
            }
            .scrollDismissesKeyboard(.immediately)
        }
        .padding(.horizontal, 18)
        .padding(.top, -4)
        .foregroundStyle(Theme.text)
        .background(Theme.ground.ignoresSafeArea())
        .onAppear {
            focused = true
            #if DEBUG
            switch DebugScreen.asked {
            case .search: query = "read"
            case .searchNone: query = "espresso machine"
            default: break
            }
            #endif
        }
        .task(id: wanted) {
            let query = wanted
            guard !query.isEmpty else {
                hits = []
                answered = ""
                return
            }
            let found = await ChatSearch.hits(for: query, in: sessions)
            guard !Task.isCancelled else { return }
            hits = found
            answered = query
        }
    }

    private func row(_ title: String, _ date: Date, snippet: Text?, action: @escaping () -> Void) -> some View {
        SearchRow(title: Self.marked(title, ChatSearch.range(of: wanted, in: title)), date: ChatSearch.day(date), snippet: snippet, action: action)
    }

    private static func marked(_ text: String, _ match: Range<String.Index>?) -> Text {
        guard let match else { return Text(text) }
        return Text(text[..<match.lowerBound])
            + Text(text[match]).fontWeight(.semibold).foregroundStyle(.primary).customAttribute(Mark())
            + Text(text[match.upperBound...])
    }
}

/// One chat in the list, in the sidebar's sizes: a 19 pt medium title in a 50 pt row, a 22 pt icon with
/// 14 pt after it, the day in 15 pt on the title's baseline, the match's line in 16 pt under it. All of
/// it grows with the phone's text size.
private struct SearchRow: View {
    let title: Text
    let date: String
    let snippet: Text?
    let action: () -> Void

    @ScaledMetric(relativeTo: .body) private var rowHeight: CGFloat = ChatList.row
    @ScaledMetric(relativeTo: .body) private var iconSize: CGFloat = ChatList.icon
    @ScaledMetric(relativeTo: .body) private var titleSize: CGFloat = ChatList.title
    @ScaledMetric(relativeTo: .body) private var dateSize: CGFloat = ChatList.date
    @ScaledMetric(relativeTo: .body) private var snippetSize: CGFloat = ChatList.snippet

    var body: some View {
        Button(action: action) {
            HStack(alignment: .center, spacing: ChatList.gap) {
                GlyphIcon(.chat, size: iconSize).foregroundStyle(Theme.muted)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(alignment: .firstTextBaseline, spacing: 12) {
                        title.font(.system(size: titleSize, weight: .medium)).textRenderer(MarkRenderer())
                            .lineLimit(1).truncationMode(.tail)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Text(date).font(.system(size: dateSize)).foregroundStyle(Theme.muted).lineLimit(1).fixedSize()
                    }
                    if let snippet {
                        snippet.font(.system(size: snippetSize)).foregroundStyle(Theme.muted).textRenderer(MarkRenderer())
                            .lineLimit(1).truncationMode(.tail)
                    }
                }
            }
            .padding(.vertical, snippet == nil ? 0 : 8)
            .frame(minHeight: rowHeight)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

/// The found words, drawn on a rounded patch.
private struct Mark: TextAttribute {}

private struct MarkRenderer: TextRenderer {
    func draw(layout: Text.Layout, in context: inout GraphicsContext) {
        for line in layout {
            for run in line where run[Mark.self] != nil {
                let box = run.typographicBounds.rect
                context.fill(Path(roundedRect: box, cornerRadius: 3), with: .color(Theme.button))
            }
            context.draw(line)
        }
    }
}
