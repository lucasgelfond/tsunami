import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// 100% Native SwiftUI chat interface.
struct NativeChatView: View {
    @ObservedObject var chatStore: ChatStore
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    var onOpenModels: () -> Void
    /// A new session, with Select model open.
    var onNewSession: () -> Void
    var onAttach: () -> Void
    @Binding var attachSource: AttachSheet.Source?
    /// Text to put in the composer for the person to edit; taken once.
    @Binding var prefill: String?
    /// A sheet covers the lower half: the empty chat's cup moves above it.
    var sheetIsUp: Bool

    /// Whether the end of the chat is kept in view.
    @State private var follows = true
    @State private var touched = false
    @State private var bringingEndBack: Task<Void, Never>?
    @State private var composerHeight: CGFloat = 0
    @State private var window = ChatWindow()
    /// Earlier messages are being put in above.
    @State private var addingEarlier = false
    @State private var inputText = ""
    @State private var attachments: [Attachment] = []
    /// Attachments being read.
    @State private var readers = 0
    @State private var showCamera = false
    @State private var showPhotos = false
    @State private var showFiles = false
    @State private var photos: [PhotosPickerItem] = []
    @FocusState private var isInputFocused: Bool
    @Environment(\.scenePhase) private var scenePhase
    @State private var memoryWarningDismissed = false
    @State private var sawMemoryWarning = false

    private var liveMemoryPressure: LiveMemoryPressure {
        LiveMemoryPressure.of(availableBytes: engine.availableMemoryBytes, sawSystemWarning: sawMemoryWarning)
    }

    var body: some View {
        let _ = RenderStats.body("chat")
        VStack(spacing: 0) {
            if chatStore.activeMessages.isEmpty {
                emptyState
            } else {
                messageList
            }

            if let banner = chatStore.errorBanner {
                HStack(alignment: .top, spacing: 4) {
                    Text(banner).font(.system(size: 15)).lineSpacing(3).foregroundStyle(.primary)
                        .frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 12)
                    if chatStore.failedIn == chatStore.activeSessionId {
                        Button("Try again") { chatStore.tryAgain(engine: engine) }
                            .font(.system(size: 15, weight: .medium)).foregroundStyle(Theme.main)
                            .frame(minHeight: 44).contentShape(Rectangle()).buttonStyle(.plain)
                    }
                    Button { chatStore.errorBanner = nil } label: {
                        GlyphIcon(.close, size: 18).foregroundStyle(Theme.muted).frame(width: 44, height: 44).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Dismiss")
                }
                .padding(.leading, 16)
                .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
                .padding(.horizontal, 12)
            }

            if let msg = liveMemoryPressure.message(contextTokens: engine.loadedContext ?? engine.loadPlan?.context_tokens), !memoryWarningDismissed, engine.loadedVariant != nil {
                HStack(spacing: 8) {
                    Text(msg)
                        .font(.system(size: 13))
                        .foregroundStyle(liveMemoryPressure == .critical ? Theme.ringRed : Theme.ringOrange)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 4)
                    Button("New chat") {
                        memoryWarningDismissed = true
                        sawMemoryWarning = false
                        chatStore.startNewChat(modelId: engine.chatModel?.id ?? ModelCatalog.suggested.first?.id ?? ModelCatalog.variants.first?.id ?? "")
                    }
                    .font(.system(size: 13, weight: .semibold)).foregroundStyle(Theme.main).buttonStyle(.plain)
                    Button { memoryWarningDismissed = true; sawMemoryWarning = false } label: {
                        GlyphIcon(.close, size: 16).foregroundStyle(Theme.muted).frame(width: 32, height: 32).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Dismiss memory warning")
                }
                .padding(.horizontal, 14).padding(.vertical, 8)
                .background(Theme.card, in: RoundedRectangle(cornerRadius: 16))
                .padding(.horizontal, 12)
                .accessibilityIdentifier("live-memory-pressure-banner")
            }

            // The model loads as the chat opens: its status is the line a waiting message shows, above the message box.
            if engine.state == "loading", !chatStore.isStreaming, chatStore.goingOnAfterLoad == nil {
                LoadWaitLine(engine: engine)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 28).padding(.vertical, 8)
            }

            if let session = chatStore.activeSession, !session.messages.isEmpty,
               !(ChatStore.variant(session.modelId).map(ModelCatalog.isDownloaded) ?? false) {
                missingBar(ChatStore.variant(session.modelId), id: session.modelId)
            } else {
                composerBar
                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { composerHeight = $0 }
            }
        }
        .background(Theme.chat)
        .onAppear { ArtifactSession.shared.bind(chatStore, engine) }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            let avail = UInt64(os_proc_available_memory())
            guard avail < LiveMemoryPressure.safeHeadroomBytes else { return }
            sawMemoryWarning = true
            memoryWarningDismissed = false
        }
        .onChange(of: engine.availableMemoryBytes) { _, avail in
            if avail >= LiveMemoryPressure.safeHeadroomBytes { sawMemoryWarning = false }
        }
        // Opening a chat (the app, another chat or model, a finished download) loads its model if none is in memory,
        // once it has stayed open a moment.
        .task(id: openKey) {
            try? await Task.sleep(for: ChatModels.settleDelay)
            guard !Task.isCancelled else { return }
            chatStore.loadForOpenChat(engine: engine)
        }
    }

    /// Changes whenever what decides the load of the open chat's model does.
    private var openKey: String {
        "\(chatStore.activeSessionId)|\(engine.state)|\(engine.serverStarted)|\(engine.chatModel?.id ?? "")|\(downloads.revision)|\(scenePhase)"
    }

    /// A new session: wrapped in a bouncing ScrollView so swiping down dismisses the keyboard naturally,
    /// just like an active chat.
    private var emptyState: some View {
        GeometryReader { geo in
            ScrollView {
                VStack(spacing: 26) {
                    TsunamiWave(color: Theme.main).frame(width: 146, height: 100)
                    if !sheetIsUp {
                        Text("What’s on your mind?").font(.system(size: 19, weight: .medium)).foregroundStyle(Theme.text).frame(height: 25)
                            .transition(.opacity)
                    }
                }
                .padding(.top, sheetIsUp ? 52 : 0)
                .padding(.bottom, sheetIsUp ? 0 : (isInputFocused ? 24 : 132))
                .frame(maxWidth: .infinity, minHeight: geo.size.height, alignment: sheetIsUp ? .top : .center)
                .contentShape(Rectangle())
            }
            .scrollIndicators(.hidden)
            .scrollBounceBehavior(.always)
            .scrollDismissesKeyboard(.interactively)
            .simultaneousGesture(
                DragGesture(minimumDistance: 24)
                    .onEnded { value in
                        if isInputFocused, value.translation.height > 48, abs(value.translation.height) > abs(value.translation.width) {
                            isInputFocused = false
                        }
                    }
            )
            .onTapGesture { isInputFocused = false }
            .animation(.snappy(duration: 0.25), value: sheetIsUp)
            .animation(.snappy(duration: 0.25), value: isInputFocused)
        }
    }

    /// The last message's reply has not begun and the model is still loading for it: the chat says how the load goes.
    private func waitsForModel(_ msg: ChatMessage) -> Bool {
        chatStore.isStreaming && engine.state == "loading" && msg.id == chatStore.activeMessages.last?.id
            && msg.role == "assistant" && msg.content.isEmpty && msg.reasoning.isEmpty && msg.toolEvents.isEmpty
            && chatStore.goingOnAfterLoad != msg.id
    }

    /// Where the messages that are laid out begin.
    private var firstShown: Int {
        let messages = chatStore.activeMessages
        return window.start(in: chatStore.activeSessionId, count: messages.count,
                            revealed: chatStore.revealed.flatMap { id in messages.firstIndex { $0.id == id } })
    }

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                // Every row is measured, not estimated as in a lazy list (see ChatWindow), so only the latest messages are here.
                VStack(alignment: .leading, spacing: 22) {
                    ForEach(chatStore.activeMessages[firstShown...]) { msg in
                        // One kind of row for every message, so that what is open in it stays open when the reply ends.
                        let writing = chatStore.live?.id == msg.id
                        ReplyRow(
                            stored: msg,
                            live: writing ? chatStore.live ?? LiveReply.idle : LiveReply.idle,
                            isLive: writing,
                            isStreaming: chatStore.isStreaming && (writing || msg.id == chatStore.activeMessages.last?.id),
                            waitsForModel: waitsForModel(msg),
                            seesPictures: engine.seesPictures,
                            answer: chatStore.answer,
                            latestFiles: chatStore.latestFiles,
                            savePage: { chatStore.savePage($1, in: $0) }
                        )
                        .id(msg.id)
                        if chatStore.goingOnAfterLoad == msg.id {
                            LoadWaitLine(engine: engine, reloading: true)
                        } else if waitsForModel(msg) {
                            LoadWaitLine(engine: engine)
                        }
                    }
                    ForEach(chatStore.activeQueuedMessages) { queued in
                        QueuedMessageRow(message: queued, seesPictures: engine.seesPictures) {
                            chatStore.removeQueued(queued.id)
                        }
                        .id(queued.id)
                    }
                    Color.clear
                        .frame(height: 8)
                        .id("bottom_anchor")
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
                .background { HoldsPlace(active: addingEarlier) }
            }
            .scrollBounceBehavior(.always)
            .scrollDismissesKeyboard(.interactively)
            .simultaneousGesture(
                DragGesture(minimumDistance: 24)
                    .onEnded { value in
                        if isInputFocused, value.translation.height > 64, value.predictedEndTranslation.height > 120,
                           abs(value.translation.height) > abs(value.translation.width) * 1.4 {
                            isInputFocused = false
                        }
                    }
            )
            // A tap on the chat (not on a button) lets the keyboard go, like a scroll of it; nothing else does, so the
            // keyboard stays up after Send, whatever else is tapped around the message box.
            .onTapGesture { isInputFocused = false }
            // The list keeps its end in view when its height changes, but not when the height of what is being written
            // grows inside a row it has laid out once, or inside a text view of its own: that is followed here, at most as
            // often as the reply is drawn.
            .background {
                if let live = chatStore.live {
                    FollowLive(live: live, active: follows && chatStore.isStreaming) {
                        guard !ChatFollow.held else { return }
                        var still = Transaction()
                        still.disablesAnimations = true
                        withTransaction(still) { proxy.scrollTo("bottom_anchor", anchor: .bottom) }
                    }
                }
            }
            // The list itself keeps its end in place as a reply grows. Scrolling to it from a
            // change of height would change the height again, without end.
            .defaultScrollAnchor(follows && chatStore.isStreaming ? .bottom : nil, for: .sizeChanges)
            .onScrollGeometryChange(for: Bool.self) { $0.contentOffset.y + $0.contentInsets.top < 1200 } action: { _, nearTop in
                if nearTop, !follows { showEarlier() }
            }
            // The keyboard and a taller message box shrink what is visible without the list's own size changing, so the
            // anchor above does not see it, and the end would slip below the message box.
            .onChange(of: composerHeight) { _, _ in bringEndBack(proxy) }
            .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardDidShowNotification)) { _ in bringEndBack(proxy) }
            .onAppear {
                window.open(chatStore.activeSessionId, count: chatStore.activeMessages.count)
                settle(proxy)
            }
            .onChange(of: chatStore.activeSessionId) { _, chat in
                window.open(chat, count: chatStore.activeMessages.count)
                settle(proxy)
            }
            .onChange(of: chatStore.revealed) { _, _ in settle(proxy) }
            // A reply is followed to its end until the person scrolls away, and again once
            // they are back at the end.
            .onScrollPhaseChange { _, phase, context in
                if phase == .interacting {
                    touched = true
                    follows = false
                }
                // Only after the person's own scrolling: following moves the list too.
                if phase == .idle, touched {
                    touched = false
                    let end = context.geometry
                    follows = end.contentOffset.y + end.containerSize.height >= end.contentSize.height + end.contentInsets.bottom - 40
                    if follows { bringEndBack(proxy) }
                }
            }
            // A tool's question stands at the end, where it can be answered.
            .onChange(of: chatStore.questionOpen) { _, asks in
                if asks, follows { settle(proxy) }
            }
            .onChange(of: chatStore.isStreaming) { _, streaming in
                // The line under a finished reply appears now: bring it into view.
                if !streaming, follows, chatStore.revealed == nil { settle(proxy) }
            }
            .onChange(of: chatStore.activeMessages.count) { _, _ in
                guard chatStore.isStreaming else { return }
                follows = true
                proxy.scrollTo("bottom_anchor", anchor: .bottom)
            }
            .onChange(of: chatStore.activeQueuedMessages.count) { _, count in
                guard count > 0 else { return }
                follows = true
                withAnimation(.snappy(duration: 0.2)) {
                    proxy.scrollTo("bottom_anchor", anchor: .bottom)
                }
            }
        }
    }

    private func showEarlier() {
        guard !addingEarlier else { return }
        var wider = window
        guard wider.showEarlier(from: firstShown) else { return }
        // First the hold, then the rows: it has to be there when they change the height.
        addingEarlier = true
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(30))
            window = wider
            try? await Task.sleep(for: .milliseconds(200))
            addingEarlier = false
        }
    }

    /// Bring the end of the chat back into view after the visible height changed, if the end is followed.
    ///
    /// Never from inside the change itself, never while a finger is on the list, and at most once every 80 ms.
    private func bringEndBack(_ proxy: ScrollViewProxy) {
        guard bringingEndBack == nil else { return }
        bringingEndBack = Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(80))
            bringingEndBack = nil
            guard follows, !touched, chatStore.revealed == nil else { return }
            var still = Transaction()
            still.disablesAnimations = true
            withTransaction(still) { proxy.scrollTo("bottom_anchor", anchor: .bottom) }
        }
    }

    /// Show an opened chat at the message a search found, else where it ends. Again once
    /// the rows above it have their heights.
    private func settle(_ proxy: ScrollViewProxy) {
        let go = {
            if let message = chatStore.revealed {
                proxy.scrollTo(message, anchor: .top)
            } else {
                proxy.scrollTo("bottom_anchor", anchor: .bottom)
            }
        }
        go()
        Task {
            try? await Task.sleep(for: .milliseconds(60))
            go()
        }
    }

    private var composerBar: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Everything above the buttons, the empty space too, puts the cursor in the text.
            VStack(alignment: .leading, spacing: 14) {
            if !attachments.isEmpty || reading {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(attachments) { item in
                            AttachmentChip(attachment: item, textOnly: !engine.seesPictures) {
                                attachments.removeAll { $0.id == item.id }
                            }
                        }
                        if reading { Spinner().frame(width: 44, height: 44) }
                    }
                }
            }
            TextField("", text: $inputText, prompt: Text("Chat with Tsunami").foregroundStyle(Theme.muted), axis: .vertical)
                .accessibilityLabel("Chat with Tsunami")
                .lineLimit(2...6)
                .scaled(18)
                .lineSpacing(4)
                .padding(.vertical, 4)
                .focused($isInputFocused)
            }
            .padding(.top, 12)
            .padding(.horizontal, 18)
            .padding(.bottom, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
            .onTapGesture { isInputFocused = true }
            HStack(spacing: 8) {
                Button {
                    isInputFocused = false
                    onAttach()
                } label: {
                    GlyphIcon(.plus).foregroundStyle(Theme.text)
                        .frame(width: 40, height: 40)
                        .background(Theme.button, in: Circle())
                        .contentShape(Rectangle().inset(by: -2))
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Add camera, photos or files")
                if chatStore.activeChatIsFixed {
                    // One model per chat: its name, and nothing to tap.
                    let name = chatStore.activeModel(engine: engine)?.displayName ?? "none"
                    Text(name)
                        .scaled(14, .medium)
                        .foregroundStyle(Theme.muted)
                        .lineLimit(1)
                        .padding(.leading, 6)
                        .accessibilityElement()
                        .accessibilityLabel("Model: \(name)")
                } else {
                    Button {
                        isInputFocused = false
                        onOpenModels()
                    } label: {
                        HStack(spacing: 5) {
                            Text(engine.chatModel?.displayName ?? "Choose a model").lineLimit(1)
                            GlyphIcon(.down, size: 15).foregroundStyle(Theme.muted)
                        }
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(Theme.text)
                        .padding(.leading, 16)
                        .padding(.trailing, 12)
                        .frame(height: 40)
                        .background(Theme.button, in: Capsule())
                        .contentShape(Rectangle().inset(by: -2))
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Model: \(engine.chatModel?.displayName ?? "none chosen")")
                }
                Spacer(minLength: 0)
                if chatStore.isStreaming {
                    Button {
                        chatStore.stop(engine: engine)
                    } label: {
                        RoundedRectangle(cornerRadius: 3.5).frame(width: 14, height: 14)
                            .foregroundStyle(canSend ? Theme.text : Theme.onMain)
                            .frame(width: 40, height: 40)
                            .background(canSend ? Theme.button : Theme.main, in: Circle())
                            .contentShape(Rectangle().inset(by: -2))
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Stop")
                }
                if !chatStore.isStreaming || canSend {
                    Button {
                        if chatStore.isStreaming { queueCurrent() } else { sendCurrent() }
                    } label: {
                        GlyphIcon(.send, size: 22, line: 3)
                            .foregroundStyle(Theme.onMain)
                            .frame(width: 40, height: 40)
                            .background(Theme.main, in: Circle())
                            .contentShape(Rectangle().inset(by: -2))
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(chatStore.isStreaming ? "Queue" : "Send")
                    .transition(.scale.combined(with: .opacity))
                }
            }
            .animation(.snappy(duration: 0.18), value: canSend && chatStore.isStreaming)
            .padding([.horizontal, .bottom], 10)
        }
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 28))
        .padding(.horizontal, 12)
        .padding(.top, 8)
        .padding(.bottom, 8)
        .simultaneousGesture(
            DragGesture(minimumDistance: 24)
                .onEnded { value in
                    if isInputFocused, value.translation.height > 54, abs(value.translation.height) > abs(value.translation.width) * 1.4 {
                        isInputFocused = false
                    }
                }
        )
        .onChange(of: prefill) { _, text in
            if let text { inputText = text; prefill = nil }
        }
        .onChange(of: attachSource) { _, source in if source != nil { openSource() } }
        .fullScreenCover(isPresented: $showCamera) {
            CameraPicker { image in add { try await AttachmentReader.picture(image, name: "Photo") } }.ignoresSafeArea()
        }
        .photosPicker(isPresented: $showPhotos, selection: $photos, maxSelectionCount: 4, matching: .images)
        .onChange(of: photos) { _, picked in
            photos = []
            for item in picked {
                add {
                    guard let data = try await item.loadTransferable(type: Data.self), let image = UIImage(data: data) else {
                        throw AttachmentReader.Failure(errorDescription: "That picture couldn’t be opened.")
                    }
                    return try await AttachmentReader.picture(image, name: "Photo")
                }
            }
        }
        .fileImporter(isPresented: $showFiles, allowedContentTypes: [.text, .pdf, .image, .json, .sourceCode, .data], allowsMultipleSelection: true) { result in
            for url in (try? result.get()) ?? [] { add { try await AttachmentReader.file(url) } }
        }
    }

    /// The chat's model is not on the phone: its chat stays readable. One card in place of the
    /// message box: get the model again, or start a new session with one that is here.
    private func missingBar(_ variant: ModelVariant?, id: String) -> some View {
        let stage = variant.flatMap { downloads.stage(of: $0) }
        let name = variant?.displayName ?? id
        let failure = variant.flatMap { downloads.error(of: $0) }
        return VStack(spacing: 14) {
            Text(failure ?? "\(name) isn’t on this iPhone").scaled(18).foregroundStyle(Theme.muted).multilineTextAlignment(.center)
            HStack(spacing: 10) {
                if let variant {
                    Button {
                        switch stage {
                        case .running, .waiting, .noNetwork: downloads.stop(variant: variant)
                        default: downloads.download(variant: variant)
                        }
                    } label: {
                        HStack(spacing: 8) {
                            switch stage {
                            case .running(let fraction):
                                RoundedRectangle(cornerRadius: 2).frame(width: 11, height: 11)
                                Text("\(Int(fraction * 100))%").monospacedDigit()
                            case .waiting:
                                RoundedRectangle(cornerRadius: 2).frame(width: 11, height: 11)
                                Text("Waiting")
                            case .noNetwork:
                                RoundedRectangle(cornerRadius: 2).frame(width: 11, height: 11)
                                Text(downloads.waitingText)
                            default:
                                Text("Download \(variant.gib) GiB")
                            }
                        }
                        .scaled(18, .semibold)
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                        .foregroundStyle(Theme.text)
                        .frame(maxWidth: .infinity)
                        .frame(height: 50)
                        .background(Theme.button, in: Capsule())
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel({ switch stage { case .running(let f): "Downloading, \(Int(f * 100))%. Stop"; case .waiting: "Waiting. Stop"; case .noNetwork: "\(downloads.waitingText). Stop"; default: "Download \(variant.gib) GiB" } }())
                }
                Button(action: onNewSession) {
                    Text("New session")
                        .scaled(18, .semibold)
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                        .foregroundStyle(Theme.onMain)
                        .frame(maxWidth: .infinity)
                        .frame(height: 50)
                        .background(Theme.main, in: Capsule())
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("New session")
            }
        }
        .padding(.top, 18)
        .padding([.horizontal, .bottom], 16)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 30))
        .padding(.horizontal, 12)
        .padding(.top, 8)
        .padding(.bottom, -4)
    }

    private func openSource() {
        switch attachSource {
        case .camera: showCamera = true
        case .photos: showPhotos = true
        case .files: showFiles = true
        case nil: break
        }
        attachSource = nil
    }

    private func add(_ read: @escaping () async throws -> Attachment) {
        readers += 1
        Task {
            defer { readers -= 1 }
            do { attachments.append(try await read()) } catch { chatStore.errorBanner = error.localizedDescription }
        }
    }

    private var reading: Bool { readers > 0 }

    private var canSend: Bool {
        !reading && !(inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && attachments.isEmpty)
    }

    private func queueCurrent() {
        let text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard canSend else { return }
        Haptics.firm()
        inputText = ""
        isInputFocused = true
        chatStore.enqueue(prompt: text, attachments: attachments)
        attachments = []
    }

    private func sendCurrent() {
        let text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard canSend else { return }
        guard engine.chatModel != nil else {
            onOpenModels()
            return
        }
        Haptics.firm()
        inputText = ""
        // Like Messages: the person is writing, so the keyboard stays up after Send and the next message needs no tap.
        isInputFocused = true
        chatStore.send(prompt: text, attachments: attachments, engine: engine)
        attachments = []
    }
}

/// A queued follow-up message shown at the bottom of the chat in a lighter muted gray
/// with a cancel X to its right until the current turn finishes and sends it automatically.
private struct QueuedMessageRow: View {
    let message: ChatStore.QueuedMessage
    let seesPictures: Bool
    let onRemove: () -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 8) {
            VStack(alignment: .trailing, spacing: 6) {
                ForEach(message.attachments) { AttachmentChip(attachment: $0, textOnly: !seesPictures).opacity(0.6) }
                if !message.content.isEmpty {
                    Text(message.content)
                        .scaled(18)
                        .lineSpacing(2.5)
                        .foregroundStyle(Theme.muted)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)
                        .background(Theme.inset.opacity(0.42), in: RoundedRectangle(cornerRadius: 22))
                        .overlay(RoundedRectangle(cornerRadius: 22).stroke(Theme.line.opacity(0.35), lineWidth: 0.75))
                }
            }
            Button(action: onRemove) {
                GlyphIcon(.close, size: 17)
                    .foregroundStyle(Theme.muted)
                    .frame(width: 34, height: 34)
                    .background(Theme.inset.opacity(0.35), in: Circle())
                    .contentShape(Rectangle().inset(by: -5))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Remove queued message")
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("queued-message")
    }
}

/// A message's row. While its reply is written, `live` is that reply and this row alone watches its words;
/// otherwise `live` is an idle object that never changes.
private struct ReplyRow: View {
    let stored: ChatMessage
    @ObservedObject var live: LiveReply
    let isLive: Bool
    let isStreaming: Bool
    /// The model is still loading for this reply: the load's status line stands where the waiting sign would be.
    var waitsForModel = false
    let seesPictures: Bool
    let answer: (String, ChatStore.ToolAnswer) -> Void
    let latestFiles: [String: String]
    let savePage: (UUID, String) -> Void

    var body: some View {
        MessageRowView(message: isLive ? live.message : stored, isStreaming: isStreaming, waitsForModel: waitsForModel, seesPictures: seesPictures, answer: answer, latestFiles: latestFiles, savePage: savePage)
    }
}

private struct MessageRowView: View {
    let message: ChatMessage
    let isStreaming: Bool
    var waitsForModel = false
    let seesPictures: Bool
    /// What was said to a tool's question, by its call.
    let answer: (String, ChatStore.ToolAnswer) -> Void
    /// The id of the call that last saved each file of the chat: the file is shown once, under that one.
    let latestFiles: [String: String]
    /// Saves a whole page written in this reply as a file of the chat.
    var savePage: (UUID, String) -> Void = { _, _ in }
    private func save(_ html: String) { savePage(message.id, html) }

    @State private var showThinking = false
    @State private var copied = false

    /// "TTFT 6.2s, 2.3 tok/s decode"
    private var figures: String? {
        let parts = [
            message.ttftMs.map { String(format: "TTFT %.1fs", $0 / 1000) },
            message.tokPerSec.map { String(format: "%.1f tok/s decode", $0) },
        ].compactMap { $0 }
        return parts.isEmpty ? nil : parts.joined(separator: ", ")
    }
    /// A reply that was stopped, failed or cut shows what was measured of it too, after "Stopped".
    private var stopped: Bool { message.cutOff == true }

    private var copyButton: some View { Button("Copy", systemImage: "doc.on.doc", action: copy) }

    /// Before the first step, or after a tool that is done: the model is reading what it did.
    private static func isWaiting(_ message: ChatMessage, _ steps: [ReplyStep]) -> Bool {
        guard let last = steps.last else { return true }
        guard last.kind == .tool, let event = message.tool(last) else { return false }
        return !event.isRunning && event.isAsking != true
    }

    private func copy() {
        UIPasteboard.general.string = message.content
        copied = true
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            copied = false
        }
    }

    var body: some View {
        let _ = RenderStats.body("row")
        if message.role == "user" {
            VStack(alignment: .trailing, spacing: 6) {
                ForEach(message.attachments ?? []) { AttachmentChip(attachment: $0, textOnly: !seesPictures) }
                if !message.content.isEmpty {
                    Text(message.content)
                        .scaled(18)
                        .lineSpacing(2.5)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)
                        .background(Theme.inset, in: RoundedRectangle(cornerRadius: 22))
                        .contentShape(.contextMenuPreview, RoundedRectangle(cornerRadius: 22))
                        .contextMenu { copyButton }
                        .frame(maxWidth: 340, alignment: .trailing)
                }
            }
            .frame(maxWidth: .infinity, alignment: .trailing)
        } else {
            VStack(alignment: .leading, spacing: 22) {
                // What the reply did, in the order it happened: it thinks, writes, uses a tool, thinks again.
                let steps = message.shownSteps
                ForEach(Array(steps.enumerated()), id: \.element.id) { index, step in
                    switch step.kind {
                    case .thinking:
                        ThinkingStep(text: step.text, isOpen: isStreaming && index == steps.count - 1)
                    case .text:
                        MarkdownMessageBody(text: step.text, save: isStreaming ? nil : { save($0) })
                            .contentShape(Rectangle())
                            .contextMenu { copyButton }
                    case .tool:
                        if let event = message.tool(step) { ToolStepView(event: event, latestFiles: latestFiles, answer: answer).equatable() }
                    }
                }

                // The waiting sign: before the first step, and after a tool that is done while the model reads what it did.
                if isStreaming, !waitsForModel, Self.isWaiting(message, steps) {
                    Spinner(size: 18).frame(height: 24).accessibilityLabel("Waiting for the reply")
                }

                // Under a finished reply: what it took, and Copy.
                if !isStreaming, !message.content.isEmpty || (message.cutOff == true && (!message.reasoning.isEmpty || !message.toolEvents.isEmpty)) {
                    // The icon is as tall as the line's capitals and centered on them.
                    let capitals = UIFont.systemFont(ofSize: 14).capHeight
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        if stopped {
                            // Two texts, so that "Stopped" stays a line of its own.
                            HStack(alignment: .firstTextBaseline, spacing: 0) {
                                Text("Stopped").scaled(14)
                                if let figures { Text(", " + figures).scaled(14).monospacedDigit() }
                            }
                        } else if let figures { Text(figures).scaled(14).monospacedDigit() }
                        Button(action: copy) {
                            // The drawing fills 14 of its 24 points.
                            GlyphIcon(copied ? .tick : .copy, size: (capitals + 2) * 24 / 14)
                                .padding(16)
                                .contentShape(Rectangle())
                                .padding(-16)
                        }
                        .buttonStyle(.plain)
                        .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + capitals / 2 }
                        .accessibilityLabel(copied ? "Copied" : "Copy")
                    }
                    .foregroundStyle(Theme.muted)
                    .frame(height: 24)
                    .padding(.top, -12)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// Watches the reply being written, and says when it may have grown: a new step, or more in the last one.
private struct FollowLive: View {
    @ObservedObject var live: LiveReply
    let active: Bool
    let grew: () -> Void

    struct Growth: Equatable {
        var steps = 0, last = 0, tools = 0, asking = false
        init(_ message: ChatMessage) {
            let steps = message.shownSteps
            self.steps = steps.count
            last = steps.last.map { $0.kind == .tool ? (message.tool($0)?.arguments.utf8.count ?? 0) : $0.text.utf8.count } ?? 0
            tools = message.toolEvents.count
            asking = message.toolEvents.contains { $0.isAsking == true }
        }
    }

    var body: some View {
        Color.clear.onChange(of: Growth(live.message)) { _, _ in if active { grew() } }
    }
}

/// Whether the person has a finger on something inside the reply that scrolls by itself (the text of a call being
/// written): the list does not move under it then.
@MainActor enum ChatFollow {
    static var held = false
}

/// A step of thinking: open, with its words coming, while it is the one being written; folded to one line after.
private struct ThinkingStep: View {
    let text: String
    let isOpen: Bool
    @State private var showThinking = false

    var body: some View {
        if isOpen {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    Spinner().frame(width: 18)
                    Text("Reasoning").scaled(17).foregroundStyle(Theme.figure)
                }
                .frame(minHeight: 24)
                Text(text).scaled(16).lineSpacing(5).foregroundStyle(Theme.muted)
                    .padding(.leading, 28)
            }
        } else {
            FoldedLine(glyph: .menu, title: "Reasoning", isOpen: $showThinking) {
                Text(text).scaled(16).lineSpacing(5)
            }
        }
    }
}

/// One grey line that opens onto what is behind it.
struct FoldedLine<Content: View>: View {
    let glyph: Glyph
    let title: String
    var detail = ""
    var isRunning = false
    @Binding var isOpen: Bool
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button { withAnimation(.snappy(duration: 0.2)) { isOpen.toggle() } } label: {
                HStack(spacing: 10) {
                    if isRunning { Spinner(size: 17).frame(width: 18) } else { GlyphIcon(glyph, size: 18) }
                    Text(title)
                    if !detail.isEmpty { Text(detail).foregroundStyle(Theme.muted) }
                    GlyphIcon(.down, size: 15).foregroundStyle(Theme.muted).rotationEffect(.degrees(isOpen ? 180 : 0))
                }
                .scaled(17)
                .lineLimit(1)
                .foregroundStyle(Theme.figure)
                .frame(minHeight: 32)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityHint(isOpen ? "Closes" : "Opens")
            if isOpen {
                content
                    .foregroundStyle(Theme.muted)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.leading, 28)
            }
        }
    }
}

private struct ToolEventCard: View {
    let event: ToolEvent
    @State private var isOpen = false

    var body: some View {
        let use = event.use
        FoldedLine(glyph: use?.tool.glyph ?? .code, title: use?.line(running: event.isRunning, refused: event.refused == true) ?? "Asked for a tool it doesn’t have",
                   isRunning: event.isRunning, isOpen: $isOpen) {
            VStack(alignment: .leading, spacing: 10) {
                if let use, !use.detail.isEmpty {
                    Text(use.detail.prefix(WritingFix.off("whole") ? 4000 : 40_000)).font(use.detailIsCode ? .system(size: 13, design: .monospaced) : .system(size: 14)).foregroundStyle(Theme.figure)
                }
                if !event.output.isEmpty { Text(event.output.prefix(4000)).font(.system(size: 14)) }
            }
            .lineSpacing(3)
        }
    }
}

/// A reply's paragraphs, list items and fenced code, each its own view, so that while it
/// streams only the block being written is drawn again.
private struct MarkdownMessageBody: View {
    let text: String
    /// Saves a whole page written in the reply as a file of the chat; nil while the reply is written.
    var save: ((String) -> Void)? = nil

    fileprivate struct Block: Identifiable, Equatable {
        enum Kind: Equatable { case paragraph, item(String), code(String) }
        let id: Int
        let kind: Kind
        let body: String
        /// A code block whose closing fence has been written.
        var closed = true
        var isItem: Bool { if case .item = kind { true } else { false } }
    }

    /// "- x", "* x" and "1. x" start a list item.
    private static func marker(of line: String) -> (String, String)? {
        let trimmed = line.drop(while: { $0 == " " })
        if let first = trimmed.first, "-*•".contains(first), trimmed.dropFirst().first == " " {
            return ("•", String(trimmed.dropFirst(2)))
        }
        let digits = trimmed.prefix(while: \.isNumber)
        if !digits.isEmpty, digits.count < 4, trimmed.dropFirst(digits.count).hasPrefix(". ") {
            return (digits + ".", String(trimmed.dropFirst(digits.count + 2)))
        }
        return nil
    }

    private var blocks: [Block] {
        var result: [Block] = []
        var inCode = false
        var codeLang = ""
        var buffer: [String] = []

        func add(_ kind: Block.Kind, _ body: String, closed: Bool = true) { result.append(Block(id: result.count, kind: kind, body: body, closed: closed)) }
        var closing = false
        func flush() {
            let joined = buffer.joined(separator: "\n")
            if inCode { if !joined.isEmpty { add(.code(codeLang), joined, closed: closing) } }
            else if !joined.trimmingCharacters(in: .whitespaces).isEmpty { add(.paragraph, joined) }
            buffer.removeAll()
        }

        for line in text.components(separatedBy: "\n") {
            if line.hasPrefix("```") {
                closing = inCode
                flush()
                closing = false
                if inCode { inCode = false; codeLang = "" }
                else { inCode = true; codeLang = String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces) }
            } else if inCode {
                buffer.append(line)
            } else if line.trimmingCharacters(in: .whitespaces).isEmpty {
                flush()
            } else if let (mark, rest) = Self.marker(of: line) {
                flush()
                add(.item(mark), rest)
            } else {
                buffer.append(line)
            }
        }
        flush()
        return result
    }

    var body: some View {
        let began = CFAbsoluteTimeGetCurrent()
        let blocks = blocks
        let _ = RenderStats.cost("markdown blocks", CFAbsoluteTimeGetCurrent() - began)
        VStack(alignment: .leading, spacing: 0) {
            ForEach(blocks) { block in
                BlockView(block: block, save: save)
                    .equatable()
                    .padding(.top, block.id == 0 ? 0 : (block.isItem && blocks[block.id - 1].isItem ? 8 : 16))
            }
        }
    }

    private struct BlockView: View, Equatable {
        let block: Block
        /// Saves a whole page of the reply as a file of the chat.
        var save: ((String) -> Void)?
        static func == (a: BlockView, b: BlockView) -> Bool { a.block == b.block && (a.save == nil) == (b.save == nil) }

        var body: some View {
            switch block.kind {
            case .code(let language): code(language)
            case .item(let mark):
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(mark).frame(minWidth: 18, alignment: .leading)
                    prose
                }
                .scaled(18)
                .padding(.leading, 24)
            case .paragraph: prose.scaled(18)
            }
        }

        private var prose: some View {
            Group {
                if let attr = try? AttributedString(
                    markdown: block.body,
                    options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
                ) { Text(attr) } else { Text(block.body) }
            }
            .lineSpacing(5.5)
            .fixedSize(horizontal: false, vertical: true)
        }

        private func code(_ language: String) -> some View {
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text(language.isEmpty ? "code" : language)
                        .font(.caption2.monospaced().weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    if HtmlPage.isWhole(language: language, code: block.body, closed: block.closed) {
                        // A whole page the model wrote in its reply: it plays as a file does, and can become one.
                        if let save {
                            Button("Save as file") { save(block.body) }
                                .font(.caption.weight(.semibold)).foregroundStyle(Theme.text)
                                .buttonStyle(.plain).frame(minHeight: 32).padding(.horizontal, 8)
                                .accessibilityIdentifier("block-save")
                        }
                        ArtifactPlay(name: "Page", source: block.body, compact: true)
                    }
                    Button {
                        UIPasteboard.general.string = block.body
                    } label: {
                        Image(systemName: "doc.on.doc")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Theme.inset)

                ScrollView(.horizontal, showsIndicators: false) {
                    Text(block.body)
                        .font(.system(.caption, design: .monospaced))
                        .textSelection(.enabled)
                        .padding(10)
                }
            }
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 10))
        }
    }
}


/// While the model loads: one line that says what it is doing (`LoadWaitText`) over a thin bar that always moves
/// (`LoadProgress`). Calm, secondary text; never a percentage.
struct LoadWaitLine: View {
    @ObservedObject var engine: EngineController
    /// A reply already begun waits for its model to come back.
    var reloading = false
    @State private var seen = ""
    @State private var changedAt = Date()
    @State private var bar = LoadProgress.Tracker()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var signature: String {
        "\(engine.stage)|\(engine.phases.map { $0.key + $0.state + $0.detail }.joined())|\(engine.engineLog.count)"
    }

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            let model = engine.chatModel?.displayName ?? "the model"
            let elapsed = engine.loadStarted.map { context.date.timeIntervalSince($0) } ?? 0
            let steps = engine.phases.map { phase in
                LoadProgress.Step(key: phase.key, state: phase.state, detail: phase.detail, fraction: phase.progress,
                                  elapsed: engine.phaseStarted[phase.key].map { context.date.timeIntervalSince($0) } ?? phase.seconds)
            }
            let fraction = bar.value(steps, elapsed: elapsed, load: engine.loadStarted)
            let line = { (model: String) in
                LoadWaitText.line(
                    model: model, stage: engine.stage, steps: steps, firstTime: engine.calibrationRecordCount == 0,
                    sinceChange: context.date.timeIntervalSince(changedAt), reloading: reloading)
            }
            VStack(alignment: .leading, spacing: 8) {
                // Always one line: a name too long for it gives way, so that the time left is never cut off.
                ViewThatFits(in: .horizontal) {
                    words(line(model))
                    words(line("the model")).minimumScaleFactor(0.6)
                }
                LoadBar(fraction: fraction, animated: !reduceMotion)
                    .accessibilityElement(children: .ignore)
                    .accessibilityIdentifier("load-progress")
                    .accessibilityLabel("Loading the model")
                    .accessibilityValue(LoadWaitText.spoken(fraction: fraction))
            }
            .frame(minHeight: 24, alignment: .top)
        }
        .onChange(of: signature) { _, new in seen = new; changedAt = Date() }
        .onAppear { seen = signature; changedAt = Date() }
    }

    private func words(_ text: String) -> some View {
        Text(text).scaled(15).foregroundStyle(Theme.muted).monospacedDigit().lineLimit(1)
            .accessibilityIdentifier("load-wait-stage")
    }
}

/// A thin bar in the memory bar's manner: a rounded track, a quiet fill that grows from the left.
struct LoadBar: View {
    let fraction: Double
    var animated = true

    var body: some View {
        GeometryReader { geometry in
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.barTrack)
                Capsule().fill(Theme.muted)
                    .frame(width: max(4, geometry.size.width * min(max(fraction, 0), 1)))
            }
        }
        .frame(height: 4)
        .animation(animated ? .easeOut(duration: 0.9) : nil, value: fraction)
    }
}

/// While `active`, rows put in above what is being read push nothing down: the scroll view moves by as much as its content
/// grows, in the same pass, so there is no frame in which the list has jumped. (SwiftUI's own size-change anchor holds the
/// end only while the list is at its end.) Goes in the background of the scroll view's content.
private struct HoldsPlace: UIViewRepresentable {
    var active: Bool

    func makeUIView(context: Context) -> Probe { Probe() }
    func updateUIView(_ view: Probe, context: Context) { view.active = active }

    final class Probe: UIView {
        var active = false
        private var watch: NSKeyValueObservation?

        override func didMoveToWindow() {
            super.didMoveToWindow()
            isUserInteractionEnabled = false
            watch = nil
            guard window != nil else { return }
            var above = superview
            while let view = above, !(view is UIScrollView) { above = view.superview }
            watch = (above as? UIScrollView)?.observe(\.contentSize, options: [.old, .new]) { [weak self] scroll, change in
                MainActor.assumeIsolated {
                    guard let self, self.active, let old = change.oldValue?.height, let new = change.newValue?.height, new > old else { return }
                    scroll.contentOffset.y += new - old
                }
            }
        }
    }
}
