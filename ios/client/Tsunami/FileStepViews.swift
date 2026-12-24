import SwiftUI
import UIKit

/// How a reply's tool steps are drawn: a row like Reasoning while a file or code is written (the text streaming in under
/// it, wrapped, in an area that scrolls and follows the end), the folded row that opens to the whole text when it is done,
/// and under that the file itself, once, at its latest change.
struct ToolStepView: View, Equatable {
    let event: ToolEvent
    let latestFiles: [String: String]
    let answer: (String, ChatStore.ToolAnswer) -> Void

    /// A step that has not changed is not drawn again (and its call not read again): a finished file higher up in the
    /// reply stays as it is while the next one is written.
    static func == (a: ToolStepView, b: ToolStepView) -> Bool { a.event == b.event && a.latestFiles == b.latestFiles }

    var body: some View {
        let use = event.use
        if event.isAsking == true, let use {
            ToolQuestion(use: use) { answer(event.id, $0) }
        } else if let use, let parts = use.writingParts, Self.isWritten(event, use), !WritingFix.off("writing") {
            WritingRow(use: use, parts: parts, cut: event.refused == true)
        } else {
            FinishedToolRow(event: event, latestFiles: latestFiles)
        }
    }

    /// Still being written (or cut off in the middle of it): not yet a whole call.
    static func isWritten(_ event: ToolEvent, _ use: ToolUse) -> Bool {
        !use.isComplete && (event.isRunning || event.refused == true)
    }
}

/// "Writing hangglide.html" with the dots, and the text under it as Reasoning's text is under Reasoning.
struct WritingRow: View {
    let use: ToolUse
    let parts: ToolWriting.Parts
    let cut: Bool
    @State private var folded = false
    /// A call that was cut off starts folded, like every finished row; a tap opens what was written.
    @State private var openedCut = false

    private var title: String { Self.title(use: use, parts: parts, cut: cut) }
    private var showsText: Bool { cut && !WritingFix.off("cuttitle") ? openedCut : !folded }

    static func title(use: ToolUse, parts: ToolWriting.Parts, cut: Bool) -> String {
        ToolWriting.rowTitle(isCode: use.tool == .code, parts: parts, cut: cut && !WritingFix.off("cuttitle"))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button { withAnimation(.snappy(duration: 0.2)) { if cut && !WritingFix.off("cuttitle") { openedCut.toggle() } else { folded.toggle() } } } label: {
                HStack(spacing: 10) {
                    if cut { GlyphIcon(use.tool == .code ? .code : .file, size: 18) } else { Spinner().frame(width: 18) }
                    Text(title)
                    GlyphIcon(.down, size: 15).rotationEffect(.degrees(showsText ? 180 : 0))
                }
                .scaled(17)
                .lineLimit(1)
                .foregroundStyle(Theme.figure)
                .frame(minHeight: 32)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("tool-writing")
            .accessibilityLabel(title)
            if showsText {
                StreamingText(old: parts.old, text: parts.text, follows: !cut)
                    .padding(.leading, 28)
                    .transition(.opacity)
            }
            if cut {
                Text(use.tool == .code ? "Not run" : "Not saved").scaled(14).foregroundStyle(Theme.muted).padding(.leading, 28)
            }
        }
    }
}

/// The folded row of a tool that is done (or running, or refused): "Wrote hangglide.html", opening to the whole text.
struct FinishedToolRow: View {
    let event: ToolEvent
    let latestFiles: [String: String]
    @State private var isOpen = false

    var body: some View {
        let use = event.use
        VStack(alignment: .leading, spacing: 10) {
            FoldedLine(glyph: use?.tool.glyph ?? .code, title: use?.line(running: event.isRunning, refused: event.refused == true) ?? "Asked for a tool it doesn’t have",
                       isRunning: event.isRunning, isOpen: $isOpen) {
                VStack(alignment: .leading, spacing: 10) {
                    if let use, use.writingParts != nil, !use.detail.isEmpty {
                        // The whole text, from its start, in the same area; it does not follow anything.
                        let parts = use.writingParts
                        StreamingText(old: parts?.old, text: parts?.text ?? use.detail, follows: false)
                    } else if let use, !use.detail.isEmpty {
                        Text(use.detail.prefix(40_000)).font(use.detailIsCode ? .system(size: 13, design: .monospaced) : .system(size: 14)).foregroundStyle(Theme.figure)
                    }
                    if !event.output.isEmpty { Text(event.output.prefix(4000)).font(.system(size: 14)) }
                }
                .lineSpacing(3)
            }
            if let use, use.isFileChange, !event.isRunning, event.refused != true, use.saved(event.output) != nil,
               latestFiles[use.fileName] == event.id {
                FileCard(name: use.fileName, eventID: event.id, ran: Unfixed.on("cardline") ? nil : PageCheck.cardLine(errors: event.pageErrors))
            }
        }
    }
}

/// A file the model made: its icon, name, size; a tap opens it.
struct FileCard: View {
    let name: String
    let eventID: String
    /// What running the page unseen found ("Ran without errors", "1 error"), where it was run.
    var ran: String? = nil
    @State private var info: FileInfo?
    @State private var open = false

    var body: some View {
        // A page the model wrote (a `.html` file) can run: Play is beside the card's own tap, which opens the text,
        // and lightweight pages show a live non-fullscreen preview right inside the card.
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Button { open = true } label: {
                    HStack(spacing: 12) {
                        GlyphIcon(.file, size: 20).foregroundStyle(Theme.text)
                            .frame(width: 40, height: 40)
                            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 10))
                        VStack(alignment: .leading, spacing: 2) {
                            Text(name).scaled(16, .semibold).foregroundStyle(Theme.text).lineLimit(1)
                            Text(info?.detail ?? " ").scaled(14).foregroundStyle(Theme.muted)
                            if let ran { Text(ran).scaled(14).foregroundStyle(Theme.muted).accessibilityIdentifier("file-ran") }
                        }
                        Spacer(minLength: 8)
                        if !ArtifactAccess.isPage(name) { GlyphIcon(.forward, size: 16).foregroundStyle(Theme.muted) }
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("file-card")
                .accessibilityLabel(name)
                if ArtifactAccess.isPage(name) { ArtifactPlay(name: name) }
            }
            if ArtifactAccess.isPage(name) {
                InlineArtifactPreview(name: name, eventID: eventID)
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 12)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 18))
        // Read when the step is done, and again only when the file was written again.
        .task(id: eventID) { info = await FileInfo.read(name) }
        .page(isPresented: $open) { FilePage(name: name) }
    }
}

struct FileInfo: Equatable {
    var lines: Int
    var bytes: Int

    var detail: String {
        let size = ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
        return "\(lines) \(lines == 1 ? "line" : "lines"), \(size)"
    }

    static func read(_ name: String) async -> FileInfo? {
        await Task.detached {
            guard let text = ToolFiles.text(of: name) else { return nil }
            var lines = 0
            for byte in text.utf8 where byte == 10 { lines += 1 }
            if !text.isEmpty, text.utf8.last != 10 { lines += 1 }
            return FileInfo(lines: lines, bytes: text.utf8.count)
        }.value
    }
}

/// A page of the app with the whole text of a file: scrolling, in monospace, wrapped, with Copy and the system's share
/// sheet (to save it to Files, or open it elsewhere). A `.html` file has Play, which runs it full screen.
struct FilePage: View {
    let name: String
    @Environment(\.pageDismiss) private var dismiss
    @State private var text: String?
    @State private var copied = false

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                Text(name).scaled(18, .semibold).lineLimit(1).padding(.horizontal, 100).accessibilityAddTraits(.isHeader)
                HStack(spacing: 0) {
                    Button { dismiss() } label: { GlyphIcon(.back).frame(width: 44, height: 44).contentShape(Rectangle()) }
                        .buttonStyle(Bare()).accessibilityLabel("Back")
                    Spacer()
                    Button {
                        UIPasteboard.general.string = text
                        copied = true
                        Task { try? await Task.sleep(for: .seconds(1.5)); copied = false }
                    } label: { GlyphIcon(copied ? .tick : .copy).frame(width: 44, height: 44).contentShape(Rectangle()) }
                        .buttonStyle(Bare()).accessibilityLabel(copied ? "Copied" : "Copy")
                    if ArtifactAccess.isPage(name) { ArtifactPlay(name: name, compact: true) }
                    if let url = ToolFiles.url(of: name), FileManager.default.fileExists(atPath: url.path) {
                        ShareLink(item: url) { GlyphIcon(.up).frame(width: 44, height: 44).contentShape(Rectangle()) }
                            .accessibilityLabel("Share")
                    }
                }
            }
            .foregroundStyle(Theme.text)
            .frame(height: 44)
            .padding(.horizontal, 10)
            .padding(.top, -6)
            .padding(.bottom, 10)
            if let text {
                FileTextView(text: text)
            } else {
                Spacer()
            }
        }
        .background(Theme.ground.ignoresSafeArea())
        .accessibilityIdentifier("file-page")
        .task { text = await Task.detached { ToolFiles.text(of: name) }.value ?? "" }
    }
}

/// The whole text of a file, in a text view: it lays out only what is on screen, however long the file is.
private struct FileTextView: UIViewRepresentable {
    let text: String

    func makeUIView(context: Context) -> UITextView {
        let view = UITextView()
        view.isEditable = false
        view.backgroundColor = .clear
        view.textContainerInset = UIEdgeInsets(top: 8, left: 16, bottom: 24, right: 16)
        view.textContainer.lineFragmentPadding = 0
        view.layoutManager.allowsNonContiguousLayout = true
        view.accessibilityIdentifier = "file-text"
        return view
    }

    func updateUIView(_ view: UITextView, context: Context) {
        guard view.text != text else { return }
        let style = NSMutableParagraphStyle()
        style.minimumLineHeight = StreamingText.lineHeight
        style.maximumLineHeight = StreamingText.lineHeight
        style.headIndent = 14
        view.attributedText = NSAttributedString(string: text, attributes: [.font: StreamingText.font, .foregroundColor: UIColor(Theme.text), .paragraphStyle: style])
    }
}
