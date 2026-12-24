#if DEBUG
import Foundation

/// Simulator only: TSUNAMI_SCREEN=<name> opens one screen in one state, for comparing it
/// with its design.
enum DebugScreen: String {
    case startMid, startEstimate, startDone, startOpen, onPick, onDownload, onReady
    case picker, profiles, profile, profileChanged, profileEdit, profileDraft, profileSaving, profileOver, more, moreDownload, moreRemove, explore, main
    case storage, storageInfo, chat, chatMissing, sidebar, sidebarHold, searchStart, search, searchNone, attach, toolLevels

    /// The profiles the designs show.
    @MainActor static func seed(_ engine: EngineController, _ menu: ModelMenu) {
        guard asked != nil else { return }
        for (model, name, context) in [("Inkling", "Long chats", 24576), ("Qwen", "Long documents", 32768)] {
            guard let item = menu.mine.first(where: { $0.menuTitle.contains(model) }), engine.savedProfiles(of: item).isEmpty else { continue }
            TsunamiStore.shared.saveProfile(
                name: name, modelFileID: EngineController.modelFileID(item), kvCodec: "affine-k8v4", contextTokens: context,
                expertSlots: 11, weightCapBytes: nil, drafter: "none", makeDefault: false)
            if let profile = engine.savedProfiles(of: item).first { Task { _ = await engine.plan(of: item, context: profile.contextTokens, kv: .k8v4, weightCap: nil, background: true) } }
        }
    }

    /// Chats to start with, for pictures and tests. TSUNAMI_CHATS is JSON:
    /// [{"model": "<variant id>", "title": "...", "messages": [["user", "..."], ["assistant", "..."]]}], newest first.
    /// `chatMissing` shows a chat of a model that is not on the phone.
    @MainActor static func chats() -> [ChatSession]? {
        func session(_ index: Int, model: String, title: String, _ messages: [ChatMessage]) -> ChatSession {
            ChatSession(id: "debug_\(index)", title: title, updatedAt: Date().addingTimeInterval(-Double(index) * 60), modelId: model, messages: messages)
        }
        if asked == .chatMissing {
            let qwen = ModelCatalog.suggested.first { $0.menuTitle == "Qwen 4 35B A3B" }?.id ?? ""
            let call = ToolEvent(id: "call_1", name: "run_javascript", arguments: #"{"code":"let total = 0\ntotal"}"#, output: "502810", isRunning: false)
            var reply = ChatMessage(role: "assistant", content: "About $502,800. You put in $180,000, and the rest is growth.", toolEvents: [call], ttftMs: 6200, tokPerSec: 2.3, tokenCount: 40)
            reply.cutOff = nil
            return [session(0, model: qwen, title: "Saving", [ChatMessage(role: "user", content: "If I save $6,000 a year at 6% for 30 years, what do I end up with?"), reply])]
        }
        guard let text = ProcessInfo.processInfo.environment["TSUNAMI_CHATS"],
              let list = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [[String: Any]] else { return nil }
        return list.enumerated().map { index, item in
            let messages = (item["messages"] as? [[String]] ?? []).map { ChatMessage(role: $0[0], content: $0[1], ttftMs: $0[0] == "assistant" ? 900 : nil, tokPerSec: $0[0] == "assistant" ? 20 : nil, tokenCount: 30) }
            return session(index, model: item["model"] as? String ?? "", title: item["title"] as? String ?? "Chat \(index)", messages)
        }
    }

    static let asked = ProcessInfo.processInfo.environment["TSUNAMI_SCREEN"].flatMap(Self.init)
}
#endif
