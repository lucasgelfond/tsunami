import Foundation

/// Which model is in memory for the chat that is open. One place asks the engine for loads and
/// unloads on a chat's behalf, so that the rules hold together:
///  - the old model is unloaded completely before the new one is asked for;
///  - the same model is never loaded again;
///  - opening chats waits half a second on the last one, and only that one counts;
///  - a message waits here until its chat's model is the one that is loaded.
@MainActor
final class ChatModels {
    /// How long a chat stays open before its model is loaded for it.
    nonisolated static var settleDelay: Duration {
        #if DEBUG
        // Simulator tests that switch chats by tapping are slower than half a second.
        if let ms = ProcessInfo.processInfo.environment["TSUNAMI_SETTLE_MS"].flatMap(Int.init) { return .milliseconds(ms) }
        #endif
        return .milliseconds(500)
    }

    /// The model the open chat wants in memory, once it is time to ask for it.
    private(set) var target: ModelVariant?
    private var debounce: Task<Void, Never>?
    private var running: Task<Void, Never>?
    private weak var engine: EngineController?

    /// Called just before the loaded model goes, to end what is using it.
    var willUnload: (() -> Void)?
    /// What went wrong with a switch, in a sentence.
    var problem: ((String) -> Void)?

    /// A switch is under way or about to be asked for.
    var isSettling: Bool { running != nil }

    /// Every load and unload the chats ask for, for the tests: "load qwen…", "unload".
    private(set) var asked: [String] = []

    func attach(_ engine: EngineController) { self.engine = engine }

    /// The chat that is open wants `variant` in memory, in half a second if it is still open.
    func want(_ variant: ModelVariant, engine: EngineController, after delay: Duration = ChatModels.settleDelay) {
        self.engine = engine
        debounce?.cancel()
        // A switch already under way follows the chat that is open now.
        Self.log("chat opened for \(variant.id), in memory: \(engine.loadedVariant?.id ?? "none")")
        if running != nil { target = variant }
        debounce = Task {
            if delay > .zero { try? await Task.sleep(for: delay) }
            guard !Task.isCancelled else { return }
            target = variant
            await settle()
        }
    }

    /// The open chat wants no particular model (a new session): nothing that waits goes ahead.
    func noPreference() {
        debounce?.cancel()
    }

    /// Wait until `variant` is the model in memory (loading or ready), switching to it now.
    func bring(_ variant: ModelVariant, engine: EngineController) async {
        self.engine = engine
        debounce?.cancel()
        target = variant
        chosen(variant, engine: engine)
        await settle()
    }

    /// From here on `variant` is the chat's model, whatever is still in memory: it is what the
    /// button shows, what a first message fixes, and what a return to the app loads.
    func chosen(_ variant: ModelVariant, engine: EngineController) {
        Self.log("model wanted: \(variant.id), in memory: \(engine.loadedVariant?.id ?? "none")")
        engine.wantedModel = variant
        if engine.loadedVariant?.id != variant.id { engine.switchingTo = variant }
    }

    /// The app left the front: nothing waits to start, since iOS refuses the GPU to a load.
    func suspend() { debounce?.cancel() }

    /// Back in front: the open chat's model is brought back if the switch was cut short. Set
    /// as the model the engine itself reloads, so that its own recovery does not load another.
    func returned(to variant: ModelVariant?, engine: EngineController) async {
        self.engine = engine
        // A new session has no model of its own yet: the one last chosen for it counts.
        guard let variant = variant ?? engine.chatModel, ModelCatalog.isDownloaded(variant), !engine.labBusy else {
            engine.switchingTo = nil
            return
        }
        target = variant
        chosen(variant, engine: engine)
        // A switch that waits for the old model to go was begun before the app was left: it
        // ends without loading where that came to its end away from the front.
        await settle()
        if engine.loadedVariant == nil, engine.inFront { await settle() }
    }

    /// Which model was asked for and why, never what is in a chat.
    static func log(_ line: String) { fputs("tsunami-swift: \(line)\n", stderr) }

    private func settle() async {
        if running == nil {
            running = Task {
                await reconcile()
                running = nil
            }
        }
        await running?.value
    }

    /// The choice stays what the button shows until the picked model is in memory (or on its way,
    /// from the engine's own point of view), the pick fails, or another is made. Leaving the app
    /// does not end it: the switch goes on when the app is back.
    private func reconcile() async {
        while let want = target, !Task.isCancelled {
            guard let engine, engine.inFront else { return }
            // A page that is open has the memory; the model is asked for when it is closed.
            guard !ArtifactSession.shared.holding() else { return }
            guard ModelCatalog.isDownloaded(want) else { target = nil; engine.switchingTo = nil; return }
            if engine.loadedVariant?.id != want.id, engine.switchingTo?.id != want.id { engine.switchingTo = want }
            if let current = engine.loadedVariant {
                // Already there, or on its way: no reload.
                if engine.holds(want) { engine.switchingTo = nil; return }
                if engine.state == "unreachable" {
                    if await engine.reach() { await engine.pollStatus() }
                    if engine.state != "unreachable" { continue }
                    problem?(EngineController.unreachableMessage)
                    engine.switchingTo = nil
                    return
                }
                willUnload?()
                asked.append("unload")
                let gone = await engine.unload().value
                guard gone else {
                    problem?(engine.loadFailure ?? "\(current.shortTitle) did not unload. Try again, or close the app.")
                    engine.switchingTo = nil
                    return
                }
                // Another chat may have been opened meanwhile: the loop asks again.
                continue
            }
            asked.append("load \(want.id)")
            engine.loadForChat(want)
            engine.switchingTo = nil // it is the loaded model now
            return
        }
    }
}
