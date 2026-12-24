import XCTest
@testable import TsunamiCore

final class ProgramSeedTests: XCTestCase {
    private var root: URL!
    private let fm = FileManager.default

    override func setUpWithError() throws {
        root = fm.temporaryDirectory.appendingPathComponent("program-seed-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
    }
    override func tearDownWithError() throws { try? fm.removeItem(at: root) }

    private func folder(_ name: String, files: [String]) throws -> URL {
        let url = root.appendingPathComponent(name, isDirectory: true)
        try fm.createDirectory(at: url.appendingPathComponent("artifacts/metal"), withIntermediateDirectories: true)
        for file in files { try Data(file.utf8).write(to: url.appendingPathComponent("artifacts/metal/\(file)")) }
        return url
    }

    func testAFirstLaunchStartsFromTheShippedPrograms() throws {
        let seed = try folder("seed", files: ["a", "b"])
        let support = root.appendingPathComponent("support"), caches = root.appendingPathComponent("caches")
        XCTAssertEqual(ProgramSeed.prepare(support: support, caches: caches, seed: seed), .seeded)
        XCTAssertTrue(fm.fileExists(atPath: ProgramSeed.store(in: support).appendingPathComponent("artifacts/metal/b").path))
        XCTAssertTrue(fm.fileExists(atPath: seed.appendingPathComponent("artifacts/metal/a").path), "the shipped copy stays")
    }

    func testAStoreThatIsThereIsNeverReplacedByTheSeed() throws {
        let seed = try folder("seed", files: ["shipped"])
        let support = root.appendingPathComponent("support"), caches = root.appendingPathComponent("caches")
        let store = ProgramSeed.store(in: support)
        try fm.createDirectory(at: store.appendingPathComponent("artifacts"), withIntermediateDirectories: true)
        try Data("mine".utf8).write(to: store.appendingPathComponent("artifacts/mine"))
        XCTAssertEqual(ProgramSeed.prepare(support: support, caches: caches, seed: seed), .kept)
        XCTAssertTrue(fm.fileExists(atPath: store.appendingPathComponent("artifacts/mine").path))
        XCTAssertFalse(fm.fileExists(atPath: store.appendingPathComponent("artifacts/metal/shipped").path))
    }

    /// An earlier build kept the store in Library/Caches; what it compiled there is not compiled again.
    func testTheStoreAnEarlierBuildLeftInCachesMovesAndWinsOverTheSeed() throws {
        let seed = try folder("seed", files: ["shipped"])
        let support = root.appendingPathComponent("support"), caches = try folder("caches", files: ["compiled"])
        let earlier = caches.appendingPathComponent("seismic/programs")
        try fm.createDirectory(at: earlier, withIntermediateDirectories: true)
        try fm.moveItem(at: caches.appendingPathComponent("artifacts"), to: earlier.appendingPathComponent("artifacts"))
        XCTAssertEqual(ProgramSeed.prepare(support: support, caches: caches, seed: seed), .moved)
        XCTAssertTrue(fm.fileExists(atPath: ProgramSeed.store(in: support).appendingPathComponent("artifacts/metal/compiled").path))
        XCTAssertFalse(fm.fileExists(atPath: earlier.path))
    }

    func testNothingShippedAndNothingStoredLeavesItToTheEngine() throws {
        let support = root.appendingPathComponent("support"), caches = root.appendingPathComponent("caches")
        XCTAssertEqual(ProgramSeed.prepare(support: support, caches: caches, seed: nil), .nothing)
        let empty = root.appendingPathComponent("empty"); try fm.createDirectory(at: empty, withIntermediateDirectories: true)
        XCTAssertEqual(ProgramSeed.prepare(support: support, caches: caches, seed: empty), .nothing, "an empty seed is no seed")
        try Data().write(to: empty.appendingPathComponent(".gitkeep"))
        XCTAssertEqual(ProgramSeed.prepare(support: support, caches: caches, seed: empty), .nothing, "a placeholder is no seed")
    }
}
