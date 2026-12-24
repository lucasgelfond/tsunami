import Foundation

/// Where the engine keeps the GPU programs it compiles for this iPhone, and what a first launch puts there.
///
/// Compiling a model's Metal programs is 25 s of a first load (LFM 3 on an iPhone 16 Pro Max). The engine stores each compile
/// (a binary archive under a content address that names the OS build, the chip and the program's text), so a second load
/// compiles nothing. Two things make the first one shorter:
///  - the store sits in Application Support, with the other measurements, not in Library/Caches, where iOS may empty it when the
///    phone is short of space and the next load compiles everything again;
///  - an app that ships a store harvested from a phone of the same chip and OS (`ProgramSeed/`, from `dev/seed-programs.sh`)
///    starts with it. A program it does not hold (another chip, another OS build, a changed engine or model) is compiled from
///    source as before: the keys decide, nothing here does.
/// Pure Foundation, so that `run.sh unit` tests it.
enum ProgramSeed {
    enum Action: Equatable { case kept, moved, seeded, nothing }

    /// What the engine reads as its cache directory (`XDG_CACHE_HOME`): the store is `seismic/programs` under it.
    static func cacheHome(in support: URL) -> URL { support.appendingPathComponent("TsunamiCache/programs-home", isDirectory: true) }

    static func store(in support: URL) -> URL { cacheHome(in: support).appendingPathComponent("seismic/programs", isDirectory: true) }

    /// Make the store's place ready: keep one that is there, else move the one an earlier build left in Library/Caches, else copy
    /// the shipped seed, else leave it to the engine. `caches`: the app's Library/Caches; `seed`: the folder shipped in the app.
    @discardableResult
    static func prepare(support: URL, caches: URL, seed: URL?, fm: FileManager = .default) -> Action {
        let target = store(in: support)
        if hasFiles(target, fm) { return .kept }
        try? fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        let earlier = caches.appendingPathComponent("seismic/programs", isDirectory: true)
        if hasFiles(earlier, fm) {
            try? fm.removeItem(at: target)
            if (try? fm.moveItem(at: earlier, to: target)) != nil { return .moved }
        }
        if let seed, hasFiles(seed, fm) {
            try? fm.removeItem(at: target)
            // On APFS a copy is a clone: no space until something changes.
            if (try? fm.copyItem(at: seed, to: target)) != nil { return .seeded }
        }
        return .nothing
    }

    private static func hasFiles(_ url: URL, _ fm: FileManager) -> Bool {
        guard let names = try? fm.contentsOfDirectory(atPath: url.path) else { return false }
        return names.contains { !$0.hasPrefix(".") }
    }
}
