import CoreML
import Foundation

/// A small model that guesses the next tokens for a larger one to check: its files on Hugging Face, and where it runs.
struct Drafter: Identifiable, Hashable, Codable {
    /// Its main file, "owner/repository/path": what a profile keeps.
    let id: String
    let label: DrafterLabel
    /// The repository of the model it drafts for.
    let target: String
    /// A Core ML one has its GGUF among them: the engine reads the target's layers by it.
    let files: [ModelFile]

    var owner: String { id.split(separator: "/").first.map(String.init) ?? "" }
    var bytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
    /// Those it drafts with: a Core ML one's GGUF is only read for the target's layers.
    var draftingBytes: Int64 { (coreMLFiles.isEmpty ? files : coreMLFiles).reduce(0) { $0 + $1.bytes } }
    var gguf: ModelFile? { files.first { $0.fileName.hasSuffix(".gguf") } }
    var coreMLFiles: [ModelFile] { label.hardware == .neuralEngine ? files.filter { $0 != gguf } : [] }

    /// Compiled for this phone, with the settings and codebooks the engine reads beside it.
    var folder: URL {
        URL.applicationSupportDirectory.appending(path: "Drafters").appending(path: id.replacingOccurrences(of: "/", with: "--"))
    }
    private var isCompiled: Bool { FileManager.default.fileExists(atPath: folder.path) }
    var isOnPhone: Bool {
        guard let gguf else { return false }
        return FileManager.default.fileExists(atPath: ModelCatalog.localURL(for: gguf.fileName).path) && (coreMLFiles.isEmpty || isCompiled)
    }
    var missingFiles: [ModelFile] {
        files.filter { !(isCompiled && coreMLFiles.contains($0)) && !FileManager.default.fileExists(atPath: ModelCatalog.localURL(for: $0.fileName).path) }
    }

    /// Core ML compiles for the phone it is on. The folder appears whole, or not at all.
    func compile() async throws {
        guard !coreMLFiles.isEmpty, !isCompiled else { return }
        let fm = FileManager.default
        let work = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? fm.removeItem(at: work) }
        for file in coreMLFiles {
            // ".../resolve/main/drafter.mlpackage/Manifest.json" → "drafter.mlpackage/Manifest.json"
            let place = work.appending(path: file.url.pathComponents.drop { $0 != "resolve" }.dropFirst(2).joined(separator: "/"))
            try fm.createDirectory(at: place.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.linkItem(at: ModelCatalog.localURL(for: file.fileName), to: place)
        }
        let package = work.appending(path: "drafter.mlpackage")
        let compiled = try await MLModel.compileModel(at: package)
        try fm.moveItem(at: compiled, to: work.appending(path: "drafter.mlmodelc"))
        try fm.removeItem(at: package)
        try fm.createDirectory(at: folder.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.moveItem(at: work, to: folder)
        for file in coreMLFiles { try? fm.removeItem(at: ModelCatalog.localURL(for: file.fileName)) }
    }
}

/// The drafters the app knows, and how fast each was here.
@MainActor
enum Drafters {
    /// What a profile keeps where it has no drafter.
    static let none = "none"
    /// Profiles from before there was a choice: the model's own.
    private static let builtInChoice = "dflash2"
    private static let savedKey = "tsunami_drafters", speedKey = "tsunami_drafter_speedups"

    /// Chosen or downloaded ones.
    private(set) static var saved: [Drafter] = UserDefaults.standard.data(forKey: savedKey).flatMap { try? JSONDecoder().decode([Drafter].self, from: $0) } ?? [] {
        didSet { UserDefaults.standard.set(try? JSONEncoder().encode(saved), forKey: savedKey) }
    }
    static func keep(_ drafter: Drafter) {
        guard !saved.contains(drafter) else { return }
        saved = saved.filter { $0.id != drafter.id } + [drafter]
    }

    static func builtIn(for model: ModelVariant) -> Drafter? {
        guard let draft = model.draft, let label = DrafterLabel(fileName: draft.fileName, hardware: .gpu) else { return nil }
        let path = draft.hfURL.pathComponents.dropFirst()
        return Drafter(id: (path.prefix(2) + path.dropFirst(4)).joined(separator: "/"), label: label, target: model.repository,
                       files: [ModelFile(fileName: draft.fileName, url: draft.hfURL, bytes: draft.approxBytes)])
    }
    /// Those known without a search.
    static func known(for model: ModelVariant) -> [Drafter] {
        let own = builtIn(for: model)
        return [own].compactMap { $0 } + saved.filter { $0.target == model.repository && $0.id != own?.id }
    }
    static func find(_ choice: String, for model: ModelVariant) -> Drafter? {
        choice == builtInChoice ? builtIn(for: model) : known(for: model).first { $0.id == choice }
    }

    // MARK: speed

    private static func speedID(_ drafter: Drafter, _ model: ModelVariant) -> String { "\(model.id)|\(drafter.id)" }
    /// What it was here.
    static func measured(_ drafter: Drafter, for model: ModelVariant) -> DrafterSpeedup? {
        let here = (UserDefaults.standard.dictionary(forKey: speedKey) as? [String: Double])?[speedID(drafter, model)]
        return here.map { DrafterSpeedup(ratio: $0, isMeasured: true) }
    }
    /// Nothing chosen, nothing timed.
    static func forget() {
        saved = []
        UserDefaults.standard.removeObject(forKey: speedKey)
    }
    static func record(_ ratio: Double, of drafter: Drafter, for model: ModelVariant) {
        var all = UserDefaults.standard.dictionary(forKey: speedKey) as? [String: Double] ?? [:]
        all[speedID(drafter, model)] = ratio
        UserDefaults.standard.set(all, forKey: speedKey)
    }

    // MARK: Hugging Face

    /// The settings a Core ML drafter's repository has for this app, in `drafter.json`: without them it is another app's.
    private struct Settings: Decodable {
        let target: String
        let method: String
        let bits: Int
        /// "owner/repository/file" of the same drafter as GGUF.
        let gguf: String
    }

    /// Drafters for `model`: its maker's first, then the most downloaded. `text` in place of the model's name.
    static func search(_ text: String, for model: ModelVariant) async throws -> [Drafter] {
        let name = text.isEmpty ? model.menuTitle : text
        async let flash = HuggingFace.repositories("\(name) dflash", tag: "gguf", architecture: "dflash")
        async let spark = HuggingFace.repositories("\(name) dspark", tag: "gguf", architecture: "dflash")
        async let core = HuggingFace.repositories("\(name) dflash", tag: "coreml", architecture: nil)
        let (gguf, coreML) = try await (flash + spark, core)
        var seen = Set<String>()
        let ordered = gguf.filter { seen.insert($0.id).inserted }
            .sorted { ($0.owner == model.owner ? 1 : 0, $0.downloads) > ($1.owner == model.owner ? 1 : 0, $1.downloads) }
            .prefix(10)
        return await withTaskGroup(of: (Int, [Drafter]).self) { group in
            for (place, repo) in coreML.prefix(5).enumerated() { group.addTask { (place, await coreMLDrafter(in: repo, for: model).map { [$0] } ?? []) } }
            for (place, repo) in ordered.enumerated() { group.addTask { (100 + place, await ggufDrafters(in: repo, for: model)) } }
            return await group.reduce(into: [(Int, [Drafter])]()) { $0.append($1) }.sorted { $0.0 < $1.0 }.flatMap(\.1)
        }
    }

    private static func ggufDrafters(in repo: HuggingFace.Repo, for model: ModelVariant) async -> [Drafter] {
        let files = (try? await HuggingFace.files(of: repo.id)) ?? []
        return files.sorted { $0.size < $1.size }.compactMap { file in
            guard file.path.hasSuffix(".gguf"), let label = DrafterLabel(fileName: (file.path as NSString).lastPathComponent, hardware: .gpu),
                  let local = HuggingFace.file(repo: repo.id, path: file.path, size: file.size) else { return nil }
            let own = builtIn(for: model)
            let id = "\(repo.id)/\(file.path)"
            return id == own?.id ? own : Drafter(id: id, label: label, target: model.repository, files: [local])
        }
    }

    private static func coreMLDrafter(in repo: HuggingFace.Repo, for model: ModelVariant) async -> Drafter? {
        guard let files = try? await HuggingFace.files(of: repo.id), files.contains(where: { $0.path == "drafter.json" }),
              let settings = try? await HuggingFace.contents(Settings.self, of: "drafter.json", in: repo.id),
              plain(settings.target.split(separator: "/").last ?? "") == plain(model.menuTitle),
              let kind = DrafterLabel(fileName: settings.method, hardware: .neuralEngine)?.kind else { return nil }
        let parts = settings.gguf.split(separator: "/", maxSplits: 2).map(String.init)
        guard parts.count == 3, let twin = try? await HuggingFace.files(of: parts[0] + "/" + parts[1]).first(where: { $0.path == parts[2] }),
              let gguf = HuggingFace.file(repo: parts[0] + "/" + parts[1], path: twin.path, size: twin.size) else { return nil }
        let own = files.filter { $0.path.hasPrefix("drafter.") || $0.path == "codebooks.bin" }.compactMap { HuggingFace.file(repo: repo.id, path: $0.path, size: $0.size) }
        return Drafter(id: "\(repo.id)/drafter.mlpackage", label: DrafterLabel(kind: kind, bits: settings.bits, hardware: .neuralEngine),
                       target: model.repository, files: own + [gguf])
    }

    /// "LFM3-1.7B" and "LFM 3 1.7B" are the same name.
    private static func plain(_ name: some StringProtocol) -> String { name.lowercased().filter { $0.isLetter || $0.isNumber || $0 == "." } }
}
