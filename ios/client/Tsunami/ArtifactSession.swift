import SwiftUI
import UIKit

/// What opening a page full screen asks of the rest of the app. The app's own needs come first: a WebGL page next to
/// a large model gets the app ended by iOS, so while a page is open the model is let go of, and it is loaded again
/// when the page is closed. A reply that is being written ends in order first, and goes on after.
///
/// What the engine offers today is a load with a weight cap and an unload, not a call that shrinks the expert cache of a
/// model that is loaded, so the whole model goes (see engine/TODO.md, "Give memory back to the app").
@MainActor
final class ArtifactSession: ObservableObject {
    static let shared = ArtifactSession()

    @Published private(set) var isOpen = false
    @Published private(set) var freeingMemory = false
    private weak var chat: ChatStore?
    private weak var engine: EngineController?
    /// A reply was ended for the page, or the model let go of: both are put back at the close.
    private var paused = false
    private var released = false
    private var restoring: Task<Void, Never>?
    private var preparing: Task<Void, Never>?
    /// Something that would load the model, or go on with a reply, was held back while the page was open.
    private var blocked = false

    func bind(_ chat: ChatStore, _ engine: EngineController) {
        self.chat = chat
        self.engine = engine
    }

    /// A page is wanted: it is open from this moment. When the loaded model is large or memory is tight, making room
    /// (ending the reply that is being written, letting go of the model) runs in the background so Play never hangs;
    /// small models with plenty of free memory stay loaded so Play opens immediately and Close doesn't reload.
    func open(html: String = "") {
        guard !isOpen else { return }
        isOpen = true
        let before = restoring
        let shouldUnload = needsRoom(for: html)
        freeingMemory = shouldUnload
        preparing = Task {
            // A restore of an earlier page is finished first.
            await before?.value
            if shouldUnload { await makeRoom() }
            freeingMemory = false
        }
    }

    private func needsRoom(for html: String) -> Bool {
        guard let engine, !Unfixed.on("memory"), let variant = engine.loadedVariant,
              ["ready", "loading"].contains(engine.state) else { return false }
        let available = Int64(os_proc_available_memory())
        return ArtifactAccess.needsUnload(loadedBytes: variant.approxBytes, availableBytes: available, html: html)
    }

    private func makeRoom() async {
        if let chat, await chat.pauseForPage() { paused = true }
        if let engine, !Unfixed.on("memory"), engine.loadedVariant != nil, ["ready", "loading"].contains(engine.state) {
            released = true
            _ = await engine.unload().value
        }
    }

    /// Ends when the room for the page is made (or was not needed): only then does the page start.
    func ready() async { await preparing?.value }

    /// Whether a page holds the memory: nothing loads the model then. What was held back is done at the close.
    func holding() -> Bool {
        guard isOpen, released || freeingMemory, !Unfixed.on("pageguard") else { return false }
        blocked = true
        return true
    }

    /// The page is gone: once the room is made (or given up), the model comes back, and the reply that was ended goes on.
    func close() {
        guard isOpen else { return }
        isOpen = false
        freeingMemory = false
        let preparation = preparing
        restoring = Task {
            await preparation?.value
            guard (paused || released || blocked), !isOpen, let chat, let engine else { return }
            paused = false
            released = false
            blocked = false
            chat.returnedToFront(engine: engine)
            // The load is asked for; what follows (a reply, a question) waits for it as it always does.
            try? await Task.sleep(for: .milliseconds(300))
        }
    }

    /// The person's words from the page, sent to the chat it came from.
    func send(_ prompt: String) {
        guard let chat, let engine else { return }
        chat.send(prompt: prompt, engine: engine)
    }

    /// For what is sent while the page closes: the model is asked for first.
    func restored() async { await restoring?.value }
}
