import Foundation
import WebKit

/// What a page loaded from the web, kept by WebKit's own HTTP disk cache so that the next run does not fetch it again (a library at
/// a pinned version comes with a long max-age, so WebKit answers from disk, offline too, https as well).
///
/// Artifact pages share one data store of their own (a fixed identifier, iOS 17+). On each run everything in it is removed except
/// the disk cache, so cookies, local storage and the like never carry from one page to the next. The cache's size is WebKit's to
/// manage (the app cannot cap it); Clear in Storage empties it.
enum ArtifactWebCache {
    static let identifier = UUID(uuidString: "5B6F3C1E-7A24-4D8E-9C0B-52A1D6E0F4B7")!

    @MainActor static func store() -> WKWebsiteDataStore { WKWebsiteDataStore(forIdentifier: identifier) }

    /// Every kind of data WebKit keeps except the disk cache.
    static func typesToPurge() -> Set<String> { WKWebsiteDataStore.allWebsiteDataTypes().subtracting([WKWebsiteDataTypeDiskCache]) }
    /// What Clear removes.
    static let typesToClear: Set<String> = [WKWebsiteDataTypeDiskCache]

    @MainActor static func purgeAllButDiskCache(_ store: WKWebsiteDataStore) async {
        await store.removeData(ofTypes: typesToPurge(), modifiedSince: .distantPast)
    }

    @MainActor static func clear() async {
        await store().removeData(ofTypes: typesToClear, modifiedSince: .distantPast)
    }

    /// The disk cache inside one of the store's folders: its `NetworkCache` folder. (Seen in the simulator: the store's folder is
    /// `Library/WebKit/<bundle>/WebsiteDataStore/<identifier, lower case>`, and next to the cache it holds files that Clear does not
    /// remove, such as ResourceLoadStatistics, a few hundred kB: they are not the cache.) A folder under a `Caches` folder that has
    /// no `NetworkCache` of its own is all cache.
    static func cacheBytes(in folder: URL) -> Int64 {
        let inner = folder.appendingPathComponent("NetworkCache", isDirectory: true)
        if FileManager.default.fileExists(atPath: inner.path) { return StorageDisk.bytes(at: inner) }
        return folder.pathComponents.contains("Caches") ? StorageDisk.bytes(at: folder) : 0
    }

    /// What the store's disk cache takes: in every folder named by the store's identifier (WebKit names the store's folders so),
    /// its cache. Nil where no such folder is found, so that the size cannot be measured; 0 where there is one with no cache in it.
    static func bytes(library: URL = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask).first!) -> Int64? {
        let fm = FileManager.default
        guard let walker = fm.enumerator(at: library, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else { return nil }
        var found: [URL] = []
        for case let url as URL in walker {
            if url.lastPathComponent.caseInsensitiveCompare(identifier.uuidString) == .orderedSame { found.append(url); walker.skipDescendants() }
            else if walker.level > 5 { walker.skipDescendants() }
        }
        return found.isEmpty ? nil : found.reduce(0) { $0 + cacheBytes(in: $1) }
    }

    /// Simulator only: a file that stands for the cache's size, for the Storage page's pictures and tests.
    static var seedFile: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!.appendingPathComponent("StorageSeed", isDirectory: true).appendingPathComponent("artifact.bin")
    }
}
