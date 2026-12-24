import SwiftUI
import UIKit
import WebKit

private let greyText = Theme.muted

/// "Play" on a `.html` file the model wrote, on its card and on its page: the file's text as it is now runs full screen.
/// The page opens at once; the memory it needs is made in the background (`ArtifactSession`), and the page starts when it is there.
struct ArtifactPlay: View {
    let name: String
    /// The page's text where it is not a file yet (a ```html block of a reply); nil: the file's own.
    var source: String? = nil
    /// On the file page it is an icon beside Copy and Share; on the card a button.
    var compact = false
    @State private var playing = false
    @State private var preparing = false

    var body: some View {
        Button { start() } label: {
            if compact {
                Group {
                    if preparing { Spinner(size: 18) } else { Image(systemName: "play.fill").font(.system(size: 16)) }
                }
                .frame(width: 44, height: 44).contentShape(Rectangle())
            } else {
                Group {
                    if preparing { Spinner(size: 18) } else { Text("Play").font(.system(size: 15, weight: .semibold)).foregroundStyle(Theme.onMain) }
                }
                .padding(.horizontal, 18).frame(minWidth: 72, minHeight: 40)
                .background(Theme.main, in: Capsule())
                .contentShape(Rectangle())
            }
        }
        .buttonStyle(.plain)
        .disabled(preparing)
        .accessibilityLabel("Play")
        .accessibilityIdentifier("file-play")
        .page(isPresented: $playing) { ArtifactFullView(name: name, source: source) }
    }

    private func start() {
        preparing = true
        let name = name, source = source
        Task {
            let html = if let source { source } else { await Task.detached { ToolFiles.text(of: name) }.value ?? "" }
            ArtifactSession.shared.open(html: html)
            // As it was: the page shows when the room is made (TSUNAMI_UNFIX=playwait), which can take long.
            if Unfixed.on("playwait") { await ArtifactSession.shared.ready() }
            playing = true
            preparing = false
        }
    }
}

/// A compact, non-fullscreen live web view preview rendered inside a file card for lightweight HTML pages.
/// Heavy WebGL/canvas pages keep just the card + Play button so the model stays safe in memory.
struct InlineArtifactPreview: View {
    let name: String
    let eventID: String
    @ObservedObject private var session = ArtifactSession.shared
    @State private var runner: ArtifactRunner?
    @State private var canPreview = false

    var body: some View {
        VStack(spacing: 0) {
            if canPreview, !session.isOpen, let runner {
                ArtifactWebView(runner: runner)
                    .frame(height: 220)
                    .frame(maxWidth: .infinity)
                    .background(Color.white)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.line, lineWidth: 1))
                    .accessibilityIdentifier("artifact-inline-preview")
            } else {
                // Keep a concrete view in the hierarchy so `.task` always runs.
                Color.clear.frame(height: 0)
            }
        }
        .task(id: "\(eventID)-\(session.isOpen)") { await loadIfLight() }
        .onDisappear { runner?.stop(); runner = nil }
    }

    private func loadIfLight() async {
        guard !session.isOpen else {
            runner?.stop()
            runner = nil
            return
        }
        let html = await Task.detached { ToolFiles.text(of: name) }.value ?? ""
        guard !Task.isCancelled, !html.isEmpty, !ArtifactAccess.isHeavyPage(html), !session.isOpen else {
            canPreview = false
            runner?.stop()
            runner = nil
            return
        }
        canPreview = true
        let next = ArtifactRunner(html: html)
        runner?.stop()
        runner = next
        await next.start(frame: CGRect(x: 0, y: 0, width: 360, height: 220))
    }
}

// MARK: Full screen

struct ArtifactFullView: View {
    let name: String
    var source: String? = nil
    @Environment(\.pageDismiss) private var dismiss
    @ObservedObject private var session = ArtifactSession.shared
    @State private var runner: ArtifactRunner?
    @State private var generation = 0
    @State private var html = ""
    @State private var showCode = false
    @State private var asking = false
    @State private var request = ""
    @State private var errors: [String] = []
    @FocusState private var focused: Bool

    var body: some View {
        VStack(spacing: 0) {
            topControls
                .padding(.bottom, 8)
            ZStack {
                Theme.chat
                if let runner {
                    ArtifactWebView(runner: runner)
                        .background(Color.white)
                        .clipShape(RoundedRectangle(cornerRadius: 14))
                        .padding(.horizontal, 8)
                        .accessibilityIdentifier("artifact-page")
                } else {
                    VStack(spacing: 12) {
                        Spinner(size: 28).accessibilityIdentifier("artifact-preparing")
                        if session.freeingMemory {
                            Text("Freeing memory…")
                                .scaled(14)
                                .foregroundStyle(Theme.muted)
                                .accessibilityIdentifier("artifact-freeing-memory")
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            bottomBar
                .padding(.top, 8)
        }
        .background(Theme.ground.ignoresSafeArea())
        .statusBarHidden(false)
        .task(id: generation) { await begin() }
        .onDisappear { finish() }
        .sheet(isPresented: $showCode) { CodeSheet(html: html, name: name) }
        .accessibilityIdentifier("artifact-full")
    }

    /// The file's text as it is now: written again or edited since the card was made, it is the new one.
    private func begin() async {
        runner?.stop()
        errors = []
        let name = name
        if let source { html = source } else { html = await Task.detached { ToolFiles.text(of: name) }.value ?? "" }
        if !ArtifactSession.shared.isOpen { ArtifactSession.shared.open(html: html) }
        // The reply that is written ends and the model goes before the page starts; Close works meanwhile.
        await ArtifactSession.shared.ready()
        guard !Task.isCancelled, ArtifactSession.shared.isOpen else { return }
        let next = ArtifactRunner(html: html)
        runner = next
        await next.start(frame: UIScreen.main.bounds)
        // Keep listening for the whole time the page is up.
        for await list in next.$errors.values { errors = list }
    }

    /// Closing: stop the page; the memory goes back to the model.
    private func finish() {
        runner?.stop()
        runner = nil
        ArtifactSession.shared.close()
    }

    private func circle(_ glyph: Glyph, _ label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            GlyphIcon(glyph).foregroundStyle(Theme.text).frame(width: 44, height: 44).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    private var scrim: Color { Theme.ground.opacity(0.72) }

    private var topControls: some View {
        ZStack {
            Text(name)
                .scaled(16, .semibold)
                .foregroundStyle(Theme.text)
                .lineLimit(1)
                .padding(.horizontal, 120)
            HStack {
                circle(.close, "Close") { dismiss() }.background(scrim, in: Circle())
                Spacer()
                HStack(spacing: 0) {
                    Button { generation += 1 } label: {
                        Image(systemName: "arrow.counterclockwise").font(.system(size: 18, weight: .regular))
                            .foregroundStyle(Theme.text).frame(width: 44, height: 44).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Start again")
                    circle(.code, "See the code") { showCode = true }
                    if let url = ToolFiles.url(of: name), FileManager.default.fileExists(atPath: url.path) {
                        ShareLink(item: url) {
                            Image(systemName: "square.and.arrow.up").font(.system(size: 18)).foregroundStyle(Theme.text)
                                .frame(width: 44, height: 44).contentShape(Rectangle())
                        }
                        .accessibilityLabel("Share")
                    }
                }
                .background(scrim, in: Capsule())
            }
        }
        .padding(.horizontal, 14).padding(.top, 6)
    }

    private var bottomBar: some View {
        VStack(spacing: 8) {
            if let error = errors.first {
                HStack(spacing: 8) {
                    Text(error).font(.system(size: 13, design: .monospaced)).lineLimit(2).foregroundStyle(Theme.figure)
                    Spacer(minLength: 0)
                    Button("Fix it") { fix() }.buttonStyle(.plain)
                        .font(.system(size: 15, weight: .semibold)).foregroundStyle(Theme.onMain)
                        .padding(.horizontal, 16).frame(height: 36).background(Theme.main, in: Capsule())
                }
                .padding(.leading, 16).padding(.trailing, 8).padding(.vertical, 8)
                .background(Theme.card.opacity(0.92), in: RoundedRectangle(cornerRadius: 22))
                .accessibilityIdentifier("artifact-play-error")
            }
            HStack(spacing: 8) {
                if asking {
                    TextField("", text: $request, prompt: Text("Ask for a change").foregroundStyle(Theme.muted))
                        .font(.system(size: 17)).focused($focused).submitLabel(.send).onSubmit(send)
                    Button(action: send) {
                        GlyphIcon(.send, size: 20).foregroundStyle(Theme.onMain)
                            .frame(width: 36, height: 36).background(Theme.main, in: Circle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Send")
                } else {
                    Text("Ask for a change").font(.system(size: 17)).foregroundStyle(Theme.figure)
                    Spacer()
                }
            }
            .padding(.horizontal, 20).padding(.trailing, asking ? -12 : 0)
            .frame(height: 52)
            .background(Theme.card.opacity(0.86), in: Capsule())
            .contentShape(Capsule())
            .onTapGesture { asking = true; focused = true }
            .accessibilityElement(children: asking ? .contain : .ignore)
            .accessibilityLabel("Ask for a change")
            .accessibilityAddTraits(asking ? [] : .isButton)
        }
        .padding(.horizontal, 14).padding(.bottom, 8)
    }

    /// Back to the chat, then the words go as the person's own message; the model is loaded again first.
    private func ask(_ prompt: String) {
        dismiss()
        let session = ArtifactSession.shared
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(400))
            await session.restored()
            session.send(prompt)
        }
    }

    private func send() {
        let text = request.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        ask("\(name): \(text)")
    }

    private func fix() {
        let list = errors.prefix(5).map { "- \($0)" }.joined(separator: "\n")
        ask("\(name) stopped with an error when it ran:\n\(list)\n\nPlease fix it.")
    }
}

private struct CodeSheet: View {
    let html: String
    let name: String
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(name).font(.system(size: 16, weight: .semibold)).lineLimit(1)
                Spacer()
                Button { UIPasteboard.general.string = html } label: {
                    GlyphIcon(.copy).frame(width: 44, height: 44).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Copy")
                Button { dismiss() } label: {
                    GlyphIcon(.close).frame(width: 44, height: 44).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Close the code")
            }
            .foregroundStyle(Theme.text)
            .padding(.leading, 16).padding(.trailing, 6)
            CodeText(text: html).accessibilityIdentifier("artifact-code-text")
        }
        .background(Theme.sheet)
        .presentationDragIndicator(.visible)
    }
}

/// All of the code, in a text view: it lays out only what is on screen, so a long page scrolls
/// as smoothly as a short one.
struct CodeText: UIViewRepresentable {
    let text: String

    func makeUIView(context: Context) -> UITextView {
        let view = UITextView()
        view.isEditable = false
        view.backgroundColor = UIColor(Theme.sheet)
        view.textColor = UIColor(Theme.text)
        view.font = .monospacedSystemFont(ofSize: 12.5, weight: .regular)
        view.textContainerInset = UIEdgeInsets(top: 8, left: 12, bottom: 24, right: 12)
        view.layoutManager.allowsNonContiguousLayout = true
        view.alwaysBounceVertical = true
        return view
    }

    func updateUIView(_ view: UITextView, context: Context) {
        if view.text != text { view.text = text }
    }
}
