import SwiftUI
import UIKit

struct ContentView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var chatStore: ChatStore
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var menu: ModelMenu

    @Environment(\.scenePhase) private var scenePhase
    @State private var showModels = false
    /// The launch in onAppear has run.
    @State private var launched = false
    @State private var modelsOpenOnMore = false
    @State private var showOnboarding = false
    @State private var onboardingStartsOnPick = false
    @State private var showSidebar = false
    @State private var searching = false
    @State private var attaching = false
    @State private var showTools = false
    @State private var showStorage = false
    /// What fills the model's context, for the ring in the top bar and its sheet.
    /// Held, not watched: the ring and the sheet watch it, so that a count does not draw the whole screen again.
    @State private var meter = ContextMeter()
    @State private var showContext = false
    /// iOS started the app unseen: the chat's model is loaded once someone opens it.
    @State private var loadsWhenSeen = false
    @State private var leftAt: Date?
    /// What was picked in the attach sheet, for the chat to open.
    @State private var attachSource: AttachSheet.Source?
    /// What the composer is to start with, from "New chat with this file".
    @State private var composerPrefill: String?

    var body: some View {
        let _ = RenderStats.body("content")
        ZStack(alignment: .leading) {
            SidebarContainer(isOpen: $showSidebar, isCovered: showModels || attaching || searching) {
                ChatSidebarView(
                    chats: chatStore.summaries,
                    activeChatId: chatStore.activeSessionId,
                    onNewChat: { chatStore.startNewChat(modelId: engine.chatModel?.id ?? "") },
                    onSelectChat: { chatStore.selectChat(id: $0.id) },
                    onTogglePin: { chat in withAnimation(.snappy(duration: 0.2)) { chatStore.togglePin(id: chat.id) } },
                    onDeleteChat: { chatStore.deleteChat(id: $0.id, fallbackModelId: engine.loadedVariant?.id ?? ModelCatalog.variants[0].id) },
                    onSearch: { withAnimation(.easeOut(duration: 0.2)) { searching = true } },
                    onStorage: { showStorage = true },
                    onClose: { showSidebar = false }
                )
            } main: {
                VStack(spacing: 0) {
                    topBar

                    NativeChatView(
                        chatStore: chatStore,
                        engine: engine,
                        downloads: downloads,
                        onOpenModels: { modelsOpenOnMore = false; showModels = true },
                        onNewSession: {
                            // Nothing loads until a model is chosen. With none on the phone, Models opens.
                            chatStore.startNewChat(modelId: engine.chatModel?.id ?? "")
                            modelsOpenOnMore = engine.chatModel == nil
                            showModels = true
                        },
                        onAttach: { attaching = true },
                        attachSource: $attachSource,
                        prefill: $composerPrefill,
                        sheetIsUp: showModels || attaching
                    )
                }
            }

            if searching {
                ChatSearchView(
                    sessions: chatStore.sessions.filter { !$0.messages.isEmpty }.sorted { $0.updatedAt > $1.updatedAt },
                    open: { id, message in
                        chatStore.selectChat(id: id, at: message)
                        showSidebar = false
                        withAnimation(.easeOut(duration: 0.2)) { searching = false }
                    },
                    close: { withAnimation(.easeOut(duration: 0.2)) { searching = false } }
                )
                .transition(.opacity)
                .zIndex(3)
            }

            FloatingSheet(isPresented: $showModels) {
                ModelPicker(engine: engine, downloads: downloads, speeds: speeds, menu: menu, startOnMore: modelsOpenOnMore, onUse: { variant in
                    showModels = false
                    chatStore.choose(variant, engine: engine)
                }, close: { showModels = false })
            }
            .zIndex(4)
            FloatingSheet(isPresented: $attaching, bottom: 29, sides: 18) {
                AttachSheet(pick: { attachSource = $0 }, openTools: { showTools = true }, close: { attaching = false })
            }
            .zIndex(4)
        }
        .page(isPresented: $showTools) { ToolLevelsView() }
        .page(isPresented: $showStorage) { StorageScreen(engine: engine, downloads: downloads) }
        .sheet(isPresented: $showContext) { ContextSheet(meter: meter, close: { showContext = false }, file: chatStore.latestWrittenFile) { prefill in
            chatStore.startNewChat(modelId: engine.chatModel?.id ?? "")
            composerPrefill = prefill
        } }
        .onChange(of: showTools) { _, now in if !now { attaching = false } }
        .fullScreenCover(isPresented: $showOnboarding) {
            OnboardingView(engine: engine, downloads: downloads, speeds: speeds, menu: menu, startOnPick: onboardingStartsOnPick) { variant in
                showOnboarding = false
                if engine.chatModel?.id != variant.id || engine.state == "idle" || engine.state == "error" { engine.loadForChat(variant) }
            }
        }
        .onAppear {
            // The launch happens once per start of the app, whatever is shown over it later.
            guard !launched else { return }
            launched = true
            chatStore.models.attach(engine)
            meter.attach(chat: chatStore, engine: engine)
            engine.onModelReady = { _, _ in chatStore.prime(engine: engine) }
            engine.useForChat = { chatStore.choose($0, engine: engine) }
            // iOS may start the app unseen, for the title task: that loads nothing.
            loadsWhenSeen = BackgroundTitles.inBackground
            let mayLoad = !loadsWhenSeen && ModelDeaths.mayLoad()
            engine.bootServer()
            speeds.quants.start()

            // The chat's model is loaded again with the drafter its default profile was waiting for.
            downloads.onDrafterReady = { drafter in
                if let model = engine.chatModel, engine.defaultProfile(of: model)?.drafter == drafter.id { engine.defaultProfileChanged(of: model) }
            }

            // A finished download is ready to use, unless another model already is.
            downloads.onFinished = { fileName in
                if !showOnboarding, let variant = ModelCatalog.variants.first(where: { $0.files.contains { $0.fileName == fileName } }),
                   ModelCatalog.isDownloaded(variant) {
                    // The open chat that waited for it gets it; with a new session open and nothing in
                    // memory, it is simply ready to use.
                    if chatStore.activeChatIsFixed { chatStore.downloaded(variant, engine: engine) }
                    else if !engine.isBusy, engine.state != "ready" || engine.waitsAsDefault(variant) { chatStore.choose(variant, engine: engine) }
                }
            }

            // Load the chat's model now, so it is usually ready by the first message. One
            // that took the app down twice in a row waits until a message asks for it.
            let measuredBefore = UserDefaults.standard.bool(forKey: "tsunami_measured")
            if measuredBefore, mayLoad, let variant = chatStore.launchModel(engine: engine) {
                engine.loadForChat(variant)
                chatStore.goOnAfterLaunch(engine: engine)
            } else if !loadsWhenSeen, !(mayLoad && chatStore.launchModel(engine: engine) != nil) {
                // Nothing loads now (a model that has taken the app down twice, or none on the phone): a reply that was in
                // progress stands as stopped, with what was written, instead of looking as if it still wrote.
                chatStore.endRepliesLeftAtLaunch()
            }
            Task {
                // A phone without its measurements starts at hardware profiling; one that is
                // already measured goes straight to chat (or model selection if none is downloaded)
                // and never re-runs the hardware profile.
                var measured = await HardwareProfile.isMeasured()
                while measured == nil {
                    try? await Task.sleep(for: .milliseconds(150))
                    measured = await HardwareProfile.isMeasured()
                }
                let isMeasured = measured == true
                if isMeasured {
                    UserDefaults.standard.set(true, forKey: "tsunami_measured")
                }
                switch HardwareProfileState.launchRoute(
                    measured: isMeasured,
                    hasModel: engine.chatModel != nil,
                    measuredBefore: measuredBefore
                ) {
                case .runHardware:
                    UserDefaults.standard.set(false, forKey: "tsunami_measured")
                    onboardingStartsOnPick = false
                    showOnboarding = true
                case .pickModel:
                    onboardingStartsOnPick = true
                    showOnboarding = true
                case .chat:
                    if !measuredBefore, mayLoad, let variant = chatStore.launchModel(engine: engine), engine.state == "idle" {
                        engine.loadForChat(variant)
                        chatStore.goOnAfterLaunch(engine: engine)
                    }
                }
            }


            // Debug: devicectl launches can't tap. TSUNAMI_SEND=<text> sends a message;
            // TSUNAMI_MODELS=<search> opens Models on that search.
            let env = LaunchSwitches.environment
            if let text = env["TSUNAMI_SEND"] {
                // Several messages of one chat are separated by "||" and go one after another.
                chatStore.startNewChat(modelId: engine.chatModel?.id ?? "")
                Task {
                    for message in text.components(separatedBy: "||") {
                        chatStore.send(prompt: message, engine: engine)
                        repeat { try? await Task.sleep(for: .milliseconds(500)) } while chatStore.isStreaming || engine.isWarmingPrefix
                    }
                    fputs("tsunami-swift: messages sent\n", stderr)
                }
            }
            // Debug: ask Apple's model for titles beside the load, as earlier builds did.
            if env["TSUNAMI_TITLES"] == "launch" { chatStore.nameChatsNow() }
            if env["TSUNAMI_MODELS"] != nil { showModels = true }
            #if DEBUG
            DebugScreen.seed(engine, menu)
            AreaBenchmark.runIfAsked()
            chatStore.seedSearchChatsIfAsked()
            switch DebugScreen.asked {
            case .sidebar, .sidebarHold: showSidebar = true
            case .searchStart, .search, .searchNone: searching = true
            case .attach: attaching = true
            case .toolLevels: showTools = true
            case .storage: showStorage = true
            case .startMid, .startDone, .startOpen, .onPick, .onDownload, .onReady: showOnboarding = true
            case .chat, .chatMissing, nil: break
            default: showModels = true
            }
            #endif
        }
        .onChange(of: scenePhase) { old, phase in
            // The way out of the pages may have been taken away while the app was away: look, and listen again.
            if phase == .active, FilteringProxy.shared.wasStarted { Task { _ = await FilteringProxy.shared.verify() } }
            // iOS refuses GPU work from the background, and a refused step costs the engine
            // its model: end the reply first, keeping what it has said.
            let away = leftAt.map { Int(Date().timeIntervalSince($0)) }
            fputs("tsunami-swift: scene \(phase)\(phase == .active && away != nil ? " after \(away!) s in the background" : "")\n", stderr)
            if phase == .active {
                leftAt = nil
                speeds.quants.start()
            }
            // The first sign of leaving, while the GPU is still the app's: a reply ends in order now, not when it is too late.
            if old == .active, phase == .inactive { chatStore.mayLeave() }
            if phase == .background {
                leftAt = Date()
                chatStore.suspend()
            }
            ModelDeaths.inFront = phase == .active
            // At launch the app comes to the front without having left it: the load is above.
            let returns = phase == .active && !engine.inFront
            engine.inFront = phase == .active
            if phase == .active, loadsWhenSeen {
                loadsWhenSeen = false
                if engine.state == "idle", ModelDeaths.mayLoad(), let variant = chatStore.launchModel(engine: engine) {
                    engine.loadForChat(variant)
                    chatStore.goOnAfterLaunch(engine: engine)
                }
            } else if returns {
                chatStore.returnedToFront(engine: engine)
            }
        }
        .onChange(of: downloads.revision) { _, _ in
            menu.refresh()
            speeds.quants.start()
        }
        .onChange(of: chatStore.activeSessionId) { _, _ in chatStore.chatOpened(engine: engine) }
        .onChange(of: engine.state) { _, state in
            if state == "error" || state == "stuck", !engine.labBusy { chatStore.errorBanner = engine.loadFailure }
        }
    }

    private var topBar: some View {
        ZStack {
            Text("Tsunami").font(.system(size: 18, weight: .semibold))
            HStack {
                Button {
                    // Before the chat moves aside: let go in the same update, the text field would
                    // take the keyboard back as the sidebar closes.
                    UIApplication.shared.hideKeyboard()
                    Task { showSidebar.toggle() }
                } label: {
                    GlyphIcon(.menu).topCircle()
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Chats")
                Spacer()
                ContextButton(meter: meter) { UIApplication.shared.hideKeyboard(); showContext = true }
            }
        }
        .foregroundStyle(Theme.text)
        .frame(height: 48)
        .padding(.horizontal, 16)
        .padding(.top, -8)
        .padding(.bottom, 8)
        .background(Theme.chat)
    }
}
