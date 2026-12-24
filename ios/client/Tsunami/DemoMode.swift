import Foundation

/// Demo mode, for recording the clips and App Store pictures (dev/demo.sh, dev/screenshots.sh).
///
/// Only a launch variable turns it on, and only Debug builds and builds with the DEMO
/// compilation condition contain it at all:
///   TSUNAMI_DEMO=1      prepared chats, own settings; the phone's models and engine cache are used.
///   TSUNAMI_DEMO=fresh  as if the app were new: also no models and an empty engine cache, so the
///                         hardware profile runs and a model has to be downloaded.
///   TSUNAMI_DEMO=own    prepared chats and a Models folder of the demo's own: APFS clones (copy-on-write, no space) of the
///                         phone's model files, except those whose names contain a word of TSUNAMI_DEMO_SKIP (comma
///                         separated), so a clip can download a model the phone already has. The phone's own files are
///                         only read; the clones, and what a clip downloads, are deleted with the demo's folder.
///   TSUNAMI_DEMO_MODEL=<variant id>  the model the chat starts with.
///
/// Everything it writes is inside Application Support/TsunamiDemo. The phone's own chats
/// (Documents/tsunami_chats.json), profiles (Documents/tsunami.sqlite), settings (the app's
/// UserDefaults) and models (Documents/Models) are never read, changed, moved or deleted.
/// The only deletion is of this folder's own contents, when a demo launch starts over.
enum DemoMode {
    static var isOn: Bool { directory != nil }
    /// Chats, profiles and the log of a demo; nil outside demo mode.
    static var directory: URL? { state?.directory }
    /// Models of a `fresh` demo (empty at launch); nil: use the phone's.
    static var modelsDirectory: URL? { (state?.fresh == true || state?.own == true) ? state?.directory.appendingPathComponent("Models", isDirectory: true) : nil }
    /// The engine's cache of a `fresh` demo; nil: use the phone's.
    static var engineCacheDirectory: URL? { state?.fresh == true ? state?.directory.appendingPathComponent("TsunamiCache", isDirectory: true) : nil }

    #if DEBUG || DEMO
    /// TSUNAMI_PORT: where the stand-in engine listens, so several simulators can each have their own.
    static let enginePort: UInt16? = ProcessInfo.processInfo.environment["TSUNAMI_PORT"].flatMap { UInt16($0) }
    private struct State { let directory: URL; let fresh: Bool; var own = false }
    private static var state: State?

    /// First thing at launch, before anything reads settings or chats.
    static func start() {
        let env = ProcessInfo.processInfo.environment
        guard let flavor = env["TSUNAMI_DEMO"], !flavor.isEmpty, flavor != "0" else { return }
        let fm = FileManager.default
        let support = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let folder = support.appendingPathComponent("TsunamiDemo", isDirectory: true)
        // Start over: this folder is the demo's own, so clearing it can touch nothing of the phone's.
        precondition(folder.lastPathComponent == "TsunamiDemo")
        try? fm.removeItem(at: folder)
        try? fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let fresh = flavor == "fresh"
        let own = flavor == "own"
        state = State(directory: folder, fresh: fresh, own: own)
        if fresh { for sub in ["Models", "TsunamiCache"] { try? fm.createDirectory(at: folder.appendingPathComponent(sub), withIntermediateDirectories: true) } }
        if own { Self.cloneModels(into: folder.appendingPathComponent("Models", isDirectory: true), skipping: (env["TSUNAMI_DEMO_SKIP"] ?? "").split(separator: ",").map(String.init)) }

        // Settings: `UserDefaults.standard` becomes a suite of the demo's own.
        let suite = "online.lucasgelfond.tsunami.demo"
        UserDefaults.standard.removePersistentDomain(forName: suite)
        let defaults = UserDefaults(suiteName: suite)!
        // The model the chat starts with: a variant id, or its everyday name ("Qwen 4 35B A3B"), which the App Store
        // build and the personal build spell with different ids.
        if let model = Self.startingModel() { defaults.set(model, forKey: "tsunami_selected_model") }
        let method = class_getClassMethod(UserDefaults.self, NSSelectorFromString("standardUserDefaults"))!
        let block: @convention(block) (AnyObject) -> UserDefaults = { _ in defaults }
        method_setImplementation(method, imp_implementationWithBlock(block))

        if !fresh { Self.writePreparedChats(to: folder.appendingPathComponent("tsunami_chats.json")) }
        TapDots.install()
        fputs("tsunami-demo: on (\(flavor)), data in \(folder.path)\n", stderr)
    }

    /// Chats for the sidebar and search: believable, and nothing personal. They carry no
    /// speeds: any speed on screen comes from a model during the recording. The first,
    /// empty one is what the app opens on.
    private static func writePreparedChats(to url: URL) {
        let model = startingModel() ?? ModelCatalog.suggested.first?.id ?? "unknown"
        let now = Date()
        func chat(_ title: String, hoursAgo: Double, pinned: Bool = false, _ turns: [(String, String)]) -> ChatSession {
            let start = now.addingTimeInterval(-hoursAgo * 3600)
            var messages: [ChatMessage] = []
            for (i, turn) in turns.enumerated() {
                messages.append(ChatMessage(role: "user", content: turn.0, createdAt: start.addingTimeInterval(Double(i) * 90)))
                messages.append(ChatMessage(role: "assistant", content: turn.1, createdAt: start.addingTimeInterval(Double(i) * 90 + 20)))
            }
            return ChatSession(id: UUID().uuidString, title: title, updatedAt: start.addingTimeInterval(Double(turns.count) * 90), modelId: model, messages: messages, pinned: pinned ? true : nil)
        }
        let sessions = [
            ChatSession(id: UUID().uuidString, title: "New Chat", updatedAt: now, modelId: model, messages: []),
            chat("Three days in Lisbon", hoursAgo: 2, pinned: true, [
                ("Plan three days in Lisbon for someone who likes food and walking.",
                 "Day 1: Alfama on foot, lunch at a tasca, sunset at Miradouro da Senhora do Monte. Day 2: Belem for the pasteis, then the LX Factory. Day 3: a day trip to Sintra.")]),
            chat("Sourdough starter tips", hoursAgo: 5, [
                ("My sourdough starter smells like nail polish remover. Is it dead?",
                 "No, it is hungry. That smell is acetone from a starter that has run out of food. Feed it more often and keep it a little warmer.")]),
            chat("Rust or Python for a CLI", hoursAgo: 26, [
                ("Should I write a small command line tool in Rust or Python?",
                 "Python if you want it working this afternoon, Rust if you want one fast binary with nothing to install.")]),
            chat("Why is the sky blue", hoursAgo: 30, [
                ("Why is the sky blue?", "Air scatters short wavelengths of sunlight more than long ones, so blue light reaches your eyes from every direction.")]),
            chat("Cover letter feedback", hoursAgo: 52, [
                ("Can you tighten this opening line: I am writing to express my interest in the role.",
                 "Try: I would like to join your team as a designer, and here is why I think I would be good at it.")]),
            chat("Names for a houseplant", hoursAgo: 80, [
                ("Funny names for a fern?", "Fernando, Ferndinand, Fernie Sanders, Leaf Erikson.")]),
            chat("Compound interest, quickly", hoursAgo: 120, [
                ("Explain compound interest in two sentences.",
                 "Interest earns interest: each period it is added to the balance, and the next period is calculated on the larger sum. Over decades that snowballs.")]),
        ]
        let encoder = JSONEncoder()
        if let data = try? encoder.encode(sessions) { try? data.write(to: url, options: .atomic) }
    }

    /// Clones the phone's model files (clonefile: instant, no space, and the originals are only read). A file that cannot be
    /// cloned is left out rather than copied.
    private static func cloneModels(into target: URL, skipping words: [String]) {
        let fm = FileManager.default
        try? fm.createDirectory(at: target, withIntermediateDirectories: true)
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let source = docs.appendingPathComponent("Models", isDirectory: true)
        for name in (try? fm.contentsOfDirectory(atPath: source.path)) ?? [] where !words.contains(where: { name.contains($0) }) {
            if clonefile(source.appendingPathComponent(name).path, target.appendingPathComponent(name).path, 0) != 0 {
                fputs("tsunami-demo: could not clone \(name)\n", stderr)
            }
        }
    }

    private static func env(_ key: String) -> String? { ProcessInfo.processInfo.environment[key] }

    private static func startingModel() -> String? {
        guard let asked = env("TSUNAMI_DEMO_MODEL") else { return nil }
        return ModelCatalog.suggested.first { $0.id == asked || $0.menuTitle == asked }?.id ?? asked
    }
    #else
    static var enginePort: UInt16? { nil }
    private struct State { let directory: URL; let fresh: Bool; var own = false }
    private static var state: State? { nil }
    static func start() {}
    #endif
}

#if DEBUG || DEMO
import UIKit

/// A soft white dot where a finger is, for the recording. Drawn in a window of its own that
/// ignores touches, so it never changes what a tap does.
enum TapDots {
    private static var window: UIWindow?
    private static var dots: [ObjectIdentifier: UIView] = [:]

    static func install() {
        let swap: (Selector, Selector) -> Void = { original, replacement in
            guard let a = class_getInstanceMethod(UIApplication.self, original), let b = class_getInstanceMethod(UIApplication.self, replacement) else { return }
            method_exchangeImplementations(a, b)
        }
        swap(#selector(UIApplication.sendEvent(_:)), #selector(UIApplication.demo_sendEvent(_:)))
    }

    private static func overlay() -> UIWindow? {
        if let window { return window }
        guard let scene = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first(where: { $0.activationState == .foregroundActive }) else { return nil }
        let made = PassThroughWindow(windowScene: scene)
        made.windowLevel = .alert + 100
        made.backgroundColor = .clear
        made.rootViewController = UIViewController()
        made.rootViewController?.view.backgroundColor = .clear
        made.isHidden = false
        window = made
        return made
    }

    static func show(_ touches: Set<UITouch>) {
        guard let host = overlay() else { return }
        for touch in touches {
            let key = ObjectIdentifier(touch)
            let point = touch.location(in: nil)
            switch touch.phase {
            case .began:
                let dot = UIView(frame: CGRect(x: 0, y: 0, width: 54, height: 54))
                dot.backgroundColor = UIColor.white.withAlphaComponent(0.42)
                dot.layer.cornerRadius = 27
                dot.layer.shadowColor = UIColor.white.cgColor
                dot.layer.shadowOpacity = 0.7
                dot.layer.shadowRadius = 10
                dot.layer.shadowOffset = .zero
                dot.center = point
                dot.alpha = 0
                dot.transform = CGAffineTransform(scaleX: 0.6, y: 0.6)
                host.addSubview(dot)
                dots[key] = dot
                UIView.animate(withDuration: 0.12) { dot.alpha = 1; dot.transform = .identity }
            case .moved:
                dots[key]?.center = point
            case .ended, .cancelled:
                guard let dot = dots.removeValue(forKey: key) else { continue }
                dot.center = point
                // Long enough to be seen in a frame of the recording.
                UIView.animate(withDuration: 0.35, delay: 0.12, options: [], animations: { dot.alpha = 0; dot.transform = CGAffineTransform(scaleX: 1.35, y: 1.35) }) { _ in dot.removeFromSuperview() }
            default: break
            }
        }
    }
}

private final class PassThroughWindow: UIWindow {
    override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? { nil }
}

extension UIApplication {
    /// After the swap this is `sendEvent`, and the call inside is the original.
    @objc fileprivate func demo_sendEvent(_ event: UIEvent) {
        if event.type == .touches, let touches = event.allTouches { TapDots.show(touches) }
        demo_sendEvent(event)
    }
}
#endif
