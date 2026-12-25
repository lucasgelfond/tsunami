import SwiftUI

@main
struct TsunamiApp: App {
    @StateObject private var engine: EngineController
    @StateObject private var speeds: SpeedEstimates
    @StateObject private var downloads: DownloadManager
    @StateObject private var menu: ModelMenu
    @StateObject private var chatStore: ChatStore

    init() {
        Self.migrateLegacyStorageIfNeeded()
        DemoMode.start()
        Self.redirectStderrToDocuments()
        #if DEBUG
        // Simulator: TSUNAMI_ADD_FILES=<names> puts empty 20 MB model files on the phone.
        // A size can follow a name ("name:12954108000"), for models that count as whole only at their exact size.
        for entry in (ProcessInfo.processInfo.environment["TSUNAMI_ADD_FILES"] ?? "").split(separator: ",") {
            let parts = entry.split(separator: ":")
            let url = ModelCatalog.localURL(for: String(parts[0]))
            if !FileManager.default.fileExists(atPath: url.path), FileManager.default.createFile(atPath: url.path, contents: nil),
               let handle = try? FileHandle(forWritingTo: url) {
                try? handle.truncate(atOffset: parts.count > 1 ? UInt64(parts[1]) ?? 20 << 20 : 20 << 20)
                try? handle.close()
            }
        }
        // Simulator: TSUNAMI_STORAGE_SEED=artifact=<bytes>,state=<bytes> fills the artifact cache, and makes the saved
        // conversation states' folder (which the KV cache on disk makes), with files of those sizes.
        // TSUNAMI_STORAGE_RESET=1 first takes both away, so that a test starts from none.
        if ProcessInfo.processInfo.environment["TSUNAMI_STORAGE_RESET"] != nil {
            try? FileManager.default.removeItem(at: StorageDisk.conversationStateDirectory)
            try? FileManager.default.removeItem(at: ArtifactWebCache.seedFile)
        }
        for entry in (ProcessInfo.processInfo.environment["TSUNAMI_STORAGE_SEED"] ?? "").split(separator: ",") {
            let parts = entry.split(separator: "="), size = parts.count > 1 ? UInt64(parts[1]) ?? 0 : 0
            let folder = parts.first == "state" ? StorageDisk.conversationStateDirectory : ArtifactWebCache.seedFile.deletingLastPathComponent()
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let file = parts.first == "state" ? folder.appendingPathComponent("seed.body") : ArtifactWebCache.seedFile
            if !FileManager.default.fileExists(atPath: file.path), FileManager.default.createFile(atPath: file.path, contents: nil), let handle = try? FileHandle(forWritingTo: file) {
                try? handle.truncate(atOffset: size); try? handle.close()
            }
        }
        // Simulator: TSUNAMI_REMOVE_FILES=<names> takes model files off the phone, so that a test can download them.
        for name in (ProcessInfo.processInfo.environment["TSUNAMI_REMOVE_FILES"] ?? "").split(separator: ",") {
            try? FileManager.default.removeItem(at: ModelCatalog.localURL(for: String(name)))
        }
        // Simulator: TSUNAMI_FORGET_PROFILES=1 starts with no profiles, drafters or kept plans, and with none of the models that search or a quant list added.
        if ProcessInfo.processInfo.environment["TSUNAMI_FORGET_PROFILES"] == "1" {
            for quant in ModelCatalog.variants {
                for profile in TsunamiStore.shared.profiles(modelFileID: EngineController.modelFileID(quant)) { TsunamiStore.shared.deleteProfile(profile.id) }
                if quant.id.hasPrefix("hf:") { quant.downloadFiles.forEach { try? FileManager.default.removeItem(at: ModelCatalog.localURL(for: $0.fileName)) } }
            }
            UserDefaults.standard.removeObject(forKey: "tsunami_default_quants")
            Drafters.forget()
            try? FileManager.default.removeItem(at: QuantPlanner.store)
        }
        // Simulator: TSUNAMI_FORGET_TUNING=1 makes every model one this phone has not tuned.
        if ProcessInfo.processInfo.environment["TSUNAMI_FORGET_TUNING"] == "1" { TsunamiStore.shared.forgetKernelsTuned() }
        #endif
        tsunami_install_objc_exception_logger()
        FrameWatch.shared.start()
        Task { @MainActor in TapVisualizer.startIfRequested() }
        ModelCatalog.settleQwen()
        let engine = EngineController()
        let downloads = DownloadManager()
        _engine = StateObject(wrappedValue: engine)
        _downloads = StateObject(wrappedValue: downloads)
        _menu = StateObject(wrappedValue: ModelMenu())
        _speeds = StateObject(wrappedValue: SpeedEstimates(engine: engine))
        let chatStore = ChatStore()
        _chatStore = StateObject(wrappedValue: chatStore)
        BackgroundTitles.register(chatStore) { engine.state != "idle" || engine.loadedVariant != nil }
    }

    /// Release builds launched from the home screen have no console, so engine
    /// `eprintln!`s, Rust panics and Swift diagnostics would vanish. Append them to
    /// Documents/tsunami-stderr.log (pull with `devicectl device copy from`).
    /// One-time seamless migration for installs upgrading from Ristretto 1.0 to Tsunami:
    /// preserves chats, profiles, hardware calibration, engine cache, and preferences.
    private static func migrateLegacyStorageIfNeeded() {
        let fm = FileManager.default
        if let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            for (old, new) in [("ristretto_chats.json", "tsunami_chats.json"), ("ristretto.sqlite", "tsunami.sqlite"), ("ristretto.sqlite-wal", "tsunami.sqlite-wal"), ("ristretto.sqlite-shm", "tsunami.sqlite-shm")] {
                let src = docs.appendingPathComponent(old), dst = docs.appendingPathComponent(new)
                if fm.fileExists(atPath: src.path), !fm.fileExists(atPath: dst.path) { try? fm.moveItem(at: src, to: dst) }
            }
        }
        if let support = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            let src = support.appendingPathComponent("RistrettoCache", isDirectory: true)
            let dst = support.appendingPathComponent("TsunamiCache", isDirectory: true)
            if fm.fileExists(atPath: src.path), !fm.fileExists(atPath: dst.path) { try? fm.moveItem(at: src, to: dst) }
        }
        let defaults = UserDefaults.standard
        for (key, value) in defaults.dictionaryRepresentation() where key.hasPrefix("ristretto_") {
            let newKey = "tsunami_" + key.dropFirst("ristretto_".count)
            if defaults.object(forKey: newKey) == nil { defaults.set(value, forKey: newKey) }
        }
    }

    private static func redirectStderrToDocuments() {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let logURL = docs.appendingPathComponent("tsunami-stderr.log")
        if let attrs = try? FileManager.default.attributesOfItem(atPath: logURL.path),
           let size = attrs[.size] as? Int, size > 4 << 20 {
            // The one before is kept, as what went wrong last may be in it.
            let before = docs.appendingPathComponent("tsunami-stderr.old.log")
            try? FileManager.default.removeItem(at: before)
            try? FileManager.default.moveItem(at: logURL, to: before)
        }
        guard freopen(logURL.path, "a", stderr) != nil else { return }
        setvbuf(stderr, nil, _IONBF, 0)
        fputs("\n=== Tsunami launch \(Date()) ===\n", stderr)
    }

    var body: some Scene {
        WindowGroup {
            ContentView(
                engine: engine,
                downloads: downloads,
                chatStore: chatStore,
                speeds: speeds,
                menu: menu
            )
            .preferredColorScheme(.dark)
            .tint(Theme.main)
            #if !APP_STORE
            .task {
                if LaunchSwitches.environment["TSUNAMI_NO_ANIM"] == "1" { LaunchSwitches.stopAnimations() }
                // Debug: TSUNAMI_AUTODOWNLOAD=<variant id> starts that model's download at
                // launch (devicectl launches can't tap the UI), keeping the screen awake.
                if let id = LaunchSwitches.environment["TSUNAMI_AUTODOWNLOAD"],
                   let variant = ModelCatalog.variants.first(where: { $0.id == id }) {
                    UIApplication.shared.isIdleTimerDisabled = true
                    fputs("tsunami autodownload \(id)\n", stderr)
                    downloads.download(variant: variant, includeDraft: false)
                }
            }
            #endif
        }
    }
}
