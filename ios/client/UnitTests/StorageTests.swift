import WebKit
import XCTest
@testable import TsunamiCore

// What the Storage page says (StorageUsage.swift) and the artifact pages' disk cache (ArtifactWebCache.swift), on the Mac.

final class StorageFiguresTests: XCTestCase {
    func testTheHeadlineAndTheFreeSpaceFromKnownSizes() {
        let summary = StorageSummary(models: 23_800_000_000, cache: 600_000_000, free: 61_200_000_000)
        XCTAssertEqual(summary.headline, "24.4 GB")
        XCTAssertEqual(summary.freeText, "61.2 GB free")
        XCTAssertEqual(StorageText.size(412_000_000), "412 MB")
        XCTAssertEqual(StorageText.size(18_000_000), "18 MB")
        XCTAssertEqual(StorageText.size(0), "0 MB")
    }

    func testTheBarIsOurModelsOurCacheAndTheFreeSpaceOnly() {
        let summary = StorageSummary(models: 23_800_000_000, cache: 600_000_000, free: 61_200_000_000)
        let widths = summary.bar(width: 340)
        // Models: 23.8 of the 85.6 GB that are ours or free.
        XCTAssertEqual(widths.models, 340 * 23.8 / 85.6, accuracy: 0.01)
        // 0.6 GB would be 2.4 pt: it is 3.
        XCTAssertEqual(widths.cache, 3)
        XCTAssertEqual(summary.modelsLabel(width: widths.models), "23.8 GB")
        // A cache that is wide enough is in proportion.
        let big = StorageSummary(models: 10_000_000_000, cache: 20_000_000_000, free: 70_000_000_000).bar(width: 300)
        XCTAssertEqual(big.cache, 60, accuracy: 0.01)
        XCTAssertEqual(big.models, 30, accuracy: 0.01)
        // No cache, no part; no models, no part and no label.
        let none = StorageSummary(models: 0, cache: 0, free: 1_000_000_000)
        XCTAssertEqual(none.bar(width: 300).models, 0)
        XCTAssertEqual(none.bar(width: 300).cache, 0)
        XCTAssertNil(none.modelsLabel(width: 0))
        XCTAssertNil(summary.modelsLabel(width: 20), "a sliver has no room for its label")
    }

    func testQuantsStandUnderTheirModelWithATotalOnlyForSeveral() {
        let small = StorageModelRow(id: "a", name: "Qwen 4 35B A3B", quant: "IQ2_XXS", bytes: 23_400_000_000, model: "unsloth/Qwen")
        let other = StorageModelRow(id: "b", name: "LFM 3 1.7B", quant: "Q4_K_M", bytes: 1_100_000_000, model: "LiquidAI/LFM")
        let large = StorageModelRow(id: "c", name: "Qwen 4 35B A3B", quant: "IQ2_XS", bytes: 24_500_000_000, model: "unsloth/Qwen")
        let groups = StorageModelGroup.of([small, other, large])
        XCTAssertEqual(groups.map(\.name), ["Qwen 4 35B A3B", "LFM 3 1.7B"])
        XCTAssertEqual(groups[0].quants, [small, large])
        XCTAssertEqual(groups[0].total, 47_900_000_000)
        XCTAssertNil(groups[1].total)
    }

    func testRemovingAndClearingAskWhatGoesItsSizeAndThatItCanComeBack() {
        let row = StorageModelRow(id: "x", name: "Qwen 4 35B A3B", quant: "IQ2_XS", bytes: 22_800_000_000)
        let remove = StorageAsk.remove(row)
        XCTAssertEqual(remove.title, "Remove Qwen 4 35B A3B IQ2_XS?")
        XCTAssertTrue(remove.message.contains("22.8 GB"))
        XCTAssertTrue(remove.message.contains("download it again"))
        XCTAssertEqual(remove.button, "Remove")
        let one = StorageModelRow(id: "x", name: "Qwen 4 35B A3B", quant: "IQ2_XS", bytes: 24_500_000_000, profiles: ["Default"])
        XCTAssertEqual(StorageAsk.remove(one).message, "Frees 24.5 GB. Default uses it. It stays, and needs it downloaded again.")
        let two = StorageModelRow(id: "x", name: "Qwen 4 35B A3B", quant: "IQ2_XS", bytes: 24_500_000_000, profiles: ["Default", "Fast replies"])
        XCTAssertEqual(StorageAsk.remove(two).message, "Frees 24.5 GB. Default and Fast replies use it. They stay, and need it downloaded again.")
        let clear = StorageAsk.clear(.artifacts, bytes: 18_000_000)
        XCTAssertEqual(clear.title, "Clear artifact cache?")
        XCTAssertTrue(clear.message.contains("18 MB"))
        XCTAssertEqual(clear.button, "Clear")
        XCTAssertEqual(StorageAsk.clear(.conversationState, bytes: 412_000_000).title, "Clear conversation state?")
    }
}

final class ArtifactWebCacheTests: XCTestCase {
    func testEverythingButTheDiskCacheIsRemovedOnEachRun() {
        let purged = ArtifactWebCache.typesToPurge()
        XCTAssertFalse(purged.contains(WKWebsiteDataTypeDiskCache), "the disk cache is what is kept")
        for kept in [WKWebsiteDataTypeCookies, WKWebsiteDataTypeLocalStorage, WKWebsiteDataTypeSessionStorage, WKWebsiteDataTypeIndexedDBDatabases, WKWebsiteDataTypeMemoryCache] {
            XCTAssertTrue(purged.contains(kept), kept)
        }
        XCTAssertEqual(purged.union([WKWebsiteDataTypeDiskCache]), WKWebsiteDataStore.allWebsiteDataTypes())
    }

    func testClearRemovesTheDiskCacheAndNothingElse() {
        XCTAssertEqual(ArtifactWebCache.typesToClear, [WKWebsiteDataTypeDiskCache])
    }

    func testTheStoreHasOneFixedIdentifier() {
        XCTAssertEqual(ArtifactWebCache.identifier.uuidString, "5B6F3C1E-7A24-4D8E-9C0B-52A1D6E0F4B7")
    }

    func testTheSizeIsThatOfTheCacheInTheFoldersNamedByTheIdentifierAndUnknownWithoutThem() throws {
        let fm = FileManager.default
        let library = fm.temporaryDirectory.appendingPathComponent("lib-" + UUID().uuidString)
        defer { try? fm.removeItem(at: library) }
        try fm.createDirectory(at: library.appendingPathComponent("WebKit"), withIntermediateDirectories: true)
        XCTAssertNil(ArtifactWebCache.bytes(library: library), "no folder: cannot be measured")
        // As WebKit lays it out (the identifier in lower case): the cache and, beside it, what Clear leaves.
        let store = library.appendingPathComponent("WebKit/app/WebsiteDataStore/\(ArtifactWebCache.identifier.uuidString.lowercased())")
        let cache = store.appendingPathComponent("NetworkCache/Version 17/Records")
        try fm.createDirectory(at: cache, withIntermediateDirectories: true)
        try fm.createDirectory(at: store.appendingPathComponent("ResourceLoadStatistics"), withIntermediateDirectories: true)
        try Data(repeating: 1, count: 1000).write(to: cache.appendingPathComponent("a"))
        try Data(repeating: 1, count: 7000).write(to: store.appendingPathComponent("ResourceLoadStatistics/stats"))
        try Data(repeating: 1, count: 9000).write(to: library.appendingPathComponent("WebKit/other"))
        XCTAssertEqual(ArtifactWebCache.bytes(library: library), 1000, "the cache, not the rest of the store's folder")
        // A folder of that name under Caches with no NetworkCache of its own is all cache.
        let caches = library.appendingPathComponent("Caches/WebKit/\(ArtifactWebCache.identifier.uuidString)")
        try fm.createDirectory(at: caches, withIntermediateDirectories: true)
        try Data(repeating: 1, count: 500).write(to: caches.appendingPathComponent("b"))
        XCTAssertEqual(ArtifactWebCache.bytes(library: library), 1500)
        // A store with nothing cached is 0, not unknown.
        try fm.removeItem(at: library.appendingPathComponent("Caches"))
        try fm.removeItem(at: store.appendingPathComponent("NetworkCache"))
        XCTAssertEqual(ArtifactWebCache.bytes(library: library), 0)
    }
}
