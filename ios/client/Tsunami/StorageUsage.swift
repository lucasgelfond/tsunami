import Foundation
import CoreGraphics

/// What the Storage page says and shows, apart from how it is drawn: sizes, the bar, the questions and the two
/// explanations. Pure Foundation, so the UI tests compile it too.
enum StorageText {
    /// "24.4 GB", "412 MB", "18 MB": decimal, as the phone's own Settings counts.
    static func size(_ bytes: Int64) -> String {
        let value = Double(max(bytes, 0))
        if value >= 1e9 { return String(format: "%.1f GB", value / 1e9) }
        if value >= 1e6 { return String(format: "%.0f MB", value / 1e6) }
        if value >= 1e3 { return String(format: "%.0f KB", value / 1e3) }
        return "0 MB"
    }

    static func free(_ bytes: Int64) -> String { "\(size(bytes)) free on iPhone" }

    /// What the (i) beside each cache says.
    static let conversationStateInfo = "We save the KV cache of recent conversations so that resumption is as quick as possible (ie not dependent on pre-filling the whole conversation)."
    static let artifactCacheInfo = "Artifacts often fetch large libraries over the web. This caches them across future runs."
}

/// One model on the phone.
struct StorageModelRow: Identifiable, Equatable {
    let id: String
    let name: String
    let quant: String
    let bytes: Int64
}

enum StorageCache: String, Equatable { case conversationState, artifacts
    var title: String { self == .conversationState ? "Conversation state" : "Artifact cache" }
}

/// What a Remove or Clear asks before it does anything.
enum StorageAsk: Equatable {
    case remove(StorageModelRow)
    case clear(StorageCache, bytes: Int64)

    var title: String {
        switch self {
        case .remove(let row): "Remove \(row.name) (\(row.quant))?"
        case .clear(let cache, _): "Clear \(cache.title.lowercased())?"
        }
    }

    var message: String {
        switch self {
        case .remove(let row):
            "This removes the model's files from this iPhone and frees \(StorageText.size(row.bytes)). You can download it again later."
        case .clear(.artifacts, let bytes):
            "This removes \(StorageText.size(bytes)) of libraries that pages saved. They are fetched again when a page needs them."
        case .clear(.conversationState, let bytes):
            "This removes \(StorageText.size(bytes)) of saved conversation state. A conversation then takes longer to resume, once, until it is saved again."
        }
    }

    var button: String { if case .remove = self { "Remove" } else { "Clear" } }
}

/// The figures on the top card.
struct StorageSummary: Equatable {
    var models: Int64
    var cache: Int64
    var free: Int64

    var used: Int64 { models + cache }
    var headline: String { StorageText.size(used) }
    var freeText: String { StorageText.free(free) }

    /// The widths of the two parts of the bar in a track `width` points across. The bar is Tsunami's own things and
    /// the phone's free space, nothing else: the rest of the track is the free space. The cache is never thinner than
    /// `minimumCache` where there is any.
    func bar(width: CGFloat, spacing: CGFloat = 2, minimumCache: CGFloat = 3) -> (models: CGFloat, cache: CGFloat) {
        let all = Double(used + max(free, 0))
        guard all > 0 else { return (0, 0) }
        let models = models > 0 ? width * CGFloat(Double(models) / all) : 0
        let cache = cache > 0 ? max(minimumCache, width * CGFloat(Double(cache) / all)) : 0
        return (models, cache)
    }

    /// The label inside the models part, when it has room for it.
    func modelsLabel(width: CGFloat) -> String? { models > 0 && width >= 56 ? StorageText.size(models) : nil }
}

enum StorageDisk {
    /// Bytes of a file or of everything under a folder.
    static func bytes(at url: URL) -> Int64 {
        let fm = FileManager.default
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDirectory) else { return 0 }
        if !isDirectory.boolValue { return ((try? fm.attributesOfItem(atPath: url.path))?[.size] as? Int64) ?? 0 }
        guard let walker = fm.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else { return 0 }
        var total: Int64 = 0
        for case let file as URL in walker {
            let values = try? file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
            if values?.isRegularFile == true { total += Int64(values?.fileSize ?? 0) }
        }
        return total
    }

    /// What the iPhone has room for, for what matters to the person (iOS counts what it can purge as free).
    static func freeBytes() -> Int64 {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        if let value = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage { return value }
        return 0
    }

    /// Where the saved conversation states are (the KV cache on disk), and whether it exists yet.
    static var conversationStateDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("TsunamiCache", isDirectory: true).appendingPathComponent("chat-states", isDirectory: true)
    }
}
