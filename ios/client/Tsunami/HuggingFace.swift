import Foundation

/// Hugging Face's public API, called from the phone.
enum HuggingFace {
    struct Repo: Identifiable, Hashable {
        let id: String
        let commit: String
        let downloads: Int
        var owner: String { id.split(separator: "/").first.map(String.init) ?? id }
        var title: String { ModelName.title(repository: id) }
    }

    /// GGUF repositories matching `text` of the `architectures` the engine runs, most
    /// downloaded first.
    static func search(_ text: String, architectures: Set<String>) async throws -> [Repo] {
        struct Found: Decodable {
            struct GGUF: Decodable { let architecture: String?; let total: Int64? }
            let id: String
            let sha: String?
            let downloads: Int?
            let gguf: GGUF?
            let gated: Gated?
        }
        /// `false`, or the kind of gate as a string.
        struct Gated: Decodable {
            let closed: Bool
            init(from decoder: Decoder) throws {
                let value = try decoder.singleValueContainer()
                closed = (try? value.decode(Bool.self)) ?? true
            }
        }
        var url = URLComponents(string: "https://huggingface.co/api/models")!
        url.queryItems = [
            .init(name: "search", value: text), .init(name: "filter", value: "gguf"),
            .init(name: "sort", value: "downloads"), .init(name: "direction", value: "-1"),
            .init(name: "limit", value: "40"),
        ] + ["sha", "downloads", "gguf", "gated"].map { .init(name: "expand[]", value: $0) }
        let found: [Found] = try await get(url.url!)
        return found.compactMap { repo in
            guard let commit = repo.sha, repo.gated?.closed != true,
                  // Adapters and voices say the base's architecture but hold few weights.
                  (repo.gguf?.total ?? 0) > 100_000_000,
                  let architecture = repo.gguf?.architecture, architectures.contains(architecture) else { return nil }
            return Repo(id: repo.id, commit: commit, downloads: repo.downloads ?? 0)
        }
    }

    struct File: Decodable { let type: String; let path: String; let size: Int64 }
    static func files(of repository: String, at commit: String = "main") async throws -> [File] {
        let listed: [File] = try await get(URL(string: "https://huggingface.co/api/models/\(repository)/tree/\(commit)?recursive=true")!)
        return listed.filter { $0.type == "file" }
    }

    /// A small JSON file of `repository`.
    static func contents<T: Decodable>(_ type: T.Type, of path: String, in repository: String) async throws -> T {
        try await get(URL(string: "https://huggingface.co/\(repository)/resolve/main/\(path)")!)
    }

    /// Open repositories with `tag` matching `text`, of one GGUF architecture where it is given, most downloaded first.
    static func repositories(_ text: String, tag: String, architecture: String?) async throws -> [Repo] {
        struct Found: Decodable {
            struct GGUF: Decodable { let architecture: String? }
            let id: String
            let downloads: Int?
            let gguf: GGUF?
        }
        var url = URLComponents(string: "https://huggingface.co/api/models")!
        url.queryItems = [
            .init(name: "search", value: text), .init(name: "filter", value: tag), .init(name: "gated", value: "false"),
            .init(name: "sort", value: "downloads"), .init(name: "direction", value: "-1"), .init(name: "limit", value: "30"),
        ] + ["downloads", "gguf"].map { .init(name: "expand[]", value: $0) }
        let found: [Found] = try await get(url.url!)
        return found.filter { architecture == nil || $0.gguf?.architecture == architecture }.map { Repo(id: $0.id, commit: "main", downloads: $0.downloads ?? 0) }
    }

    /// The single-file model quants in `repo`, smallest first.
    static func quants(of repo: Repo) async throws -> [ModelVariant] {
        let listed = try await files(of: repo.id, at: repo.commit)
        // One entry per model: a single file, or a split's files in order.
        var models: [[File]] = []
        var splits: [String: [File]] = [:]
        for file in listed {
            let name = (file.path as NSString).lastPathComponent.lowercased()
            guard name.hasSuffix(".gguf"), !name.hasPrefix("mtp"),
                  !["mmproj", "imatrix", "dflash", "dspark", "draft", "lora", "ngram", "-ple-"].contains(where: name.contains) else { continue }
            if let tail = file.path.range(of: #"-\d{5}-of-\d{5}\.gguf$"#, options: .regularExpression) {
                splits[String(file.path[..<tail.lowerBound]) + file.path[tail].suffix(14), default: []].append(file)
            } else {
                models.append([file])
            }
        }
        for (key, files) in splits where Int(key.suffix(10).prefix(5)) == files.count {
            // A set with a part missing here (kept elsewhere by its author) cannot be loaded.
            models.append(files.sorted { $0.path < $1.path })
        }
        // The smallest projector: 8-bit where there is one.
        let projector = listed
            .filter { ($0.path as NSString).lastPathComponent.lowercased().hasPrefix("mmproj") && $0.path.hasSuffix(".gguf") }
            .min { $0.size < $1.size }
            .flatMap { file(repo: repo.id, path: $0.path, size: $0.size) }
        func size(_ files: [File]) -> Int64 { files.reduce(0) { $0 + $1.size } }
        let largest = models.map(size).max() ?? 0
        // A quant repeated in a subfolder is an older or experimental build of it, unless
        // the repository gives each quant its own folder.
        var seen = Set<String>()
        return models
            .filter { size($0) > largest / 20 }
            .sorted { ($0[0].path.split(separator: "/").count, size($0)) < ($1[0].path.split(separator: "/").count, size($1)) }
            .compactMap { files -> ModelVariant? in
                var found = variant(repo: repo.id, files: files.map { (path: $0.path, size: $0.size) }, title: repo.title)
                found?.projector = projector
                return found
            }
            .filter { seen.insert($0.quantLabel).inserted }
            .sorted { $0.approxBytes < $1.approxBytes }
    }

    static func file(repo: String, path: String, size: Int64) -> ModelFile? {
        guard let escaped = path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let url = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(escaped)") else { return nil }
        return ModelFile(fileName: "\(repo)/\(path)".replacingOccurrences(of: "/", with: "--"), url: url, bytes: size)
    }

    static func variant(
        repo: String, files: [(path: String, size: Int64)], title: String
    ) -> ModelVariant? {
        // Two repositories often use the same file name.
        let local = files.compactMap { file(repo: repo, path: $0.path, size: $0.size) }
        guard let first = local.first, local.count == files.count else { return nil }
        let stem = ((files[0].path as NSString).lastPathComponent as NSString).deletingPathExtension
            .replacingOccurrences(of: #"-\d{5}-of-\d{5}$"#, with: "", options: .regularExpression)
        let bytes = files.reduce(0) { $0 + $1.size }
        return ModelVariant(
            id: "hf:\(repo)/\(files[0].path)",
            family: ModelFamily(rawValue: "\(title) (\(repo.split(separator: "/").first ?? ""))"),
            title: title,
            subtitle: repo,
            quantLabel: ModelName.quant(in: stem) ?? stem,
            fileName: first.fileName,
            displaySize: String(format: "%.1f GiB", Double(bytes) / 1_073_741_824),
            approxBytes: bytes,
            recommended: false,
            tags: [],
            r2URL: first.url,
            hfURL: first.url,
            draft: nil,
            defaultContextTokens: 32768,
            parts: local
        )
    }

    /// The repository and files a model downloads from.
    static func source(of variant: ModelVariant) -> (repository: String, files: [String])? {
        let paths = variant.files.map { $0.url.path.split(separator: "/").map(String.init) }
        guard let first = paths.first, paths.allSatisfy({ $0.count >= 5 && $0[2] == "resolve" }) else { return nil }
        return ("\(first[0])/\(first[1])", paths.map { $0[4...].joined(separator: "/") })
    }

    /// Every quant in the repository of `known`, smallest first; those the app knows as it knows them.
    static func siblings(of known: [ModelVariant]) async throws -> [ModelVariant] {
        guard let first = known.first else { return [] }
        let commit = try await commit(of: first.repository)
        let found = try await quants(of: Repo(id: first.repository, commit: commit, downloads: 0))
        return found.map { quant in
            if let same = known.first(where: { source(of: $0)?.files == source(of: quant)?.files }) { return same }
            var quant = quant
            quant.base = first.base
            quant.draft = first.draft
            return quant
        }
    }

    /// How often `repository` was downloaded in the last month.
    static func downloads(of repository: String) async -> Int? {
        struct Answer: Decodable { let downloads: Int }
        guard let url = URL(string: "https://huggingface.co/api/models/\(repository)?expand[]=downloads"),
              let (data, _) = try? await URLSession.shared.data(from: url) else { return nil }
        return (try? JSONDecoder().decode(Answer.self, from: data))?.downloads
    }

    /// The commit `repository` is at now.
    static func commit(of repository: String) async throws -> String {
        struct Model: Decodable { let sha: String }
        let model: Model = try await get(URL(string: "https://huggingface.co/api/models/\(repository)?expand[]=sha")
            ?? URL(string: "https://huggingface.co/api/models/\(repository)")!)
        return model.sha
    }

    private static func get<T: Decodable>(_ url: URL) async throws -> T {
        #if DEBUG
        // Simulator: TSUNAMI_HUB=<url> answers in Hugging Face's place (dev/sim/engine.py).
        let url = ProcessInfo.processInfo.environment["TSUNAMI_HUB"].flatMap { URL(string: url.absoluteString.replacingOccurrences(of: "https://huggingface.co", with: $0)) } ?? url
        #endif
        let (data, response) = try await URLSession.shared.data(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
        return try JSONDecoder().decode(T.self, from: data)
    }
}

extension ModelVariant {
    /// Where the engine's planner reads this model's header: the phone, else Hugging Face.
    func planningSource(commit: String? = nil) async throws -> [String: Any] {
        if ModelCatalog.isDownloaded(self) { return ["path": ModelCatalog.localURL(for: fileName).path] }
        guard let source = HuggingFace.source(of: self) else { throw URLError(.badURL) }
        var revision = commit
        if revision == nil { revision = try await HuggingFace.commit(of: source.repository) }
        return ["repository": source.repository, "revision": revision ?? "main", "files": source.files]
    }
}
