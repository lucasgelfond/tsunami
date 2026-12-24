import Foundation

struct DraftSpec: Identifiable, Hashable, Codable {
    let id: String
    let fileName: String
    let displaySize: String
    let approxBytes: Int64
    let r2URL: URL
    let hfURL: URL
}

/// One file of a model: its name on the phone, where it comes from and its exact size.
struct ModelFile: Hashable, Codable {
    let fileName: String
    let url: URL
    let bytes: Int64
}

struct ModelVariant: Identifiable, Hashable, Codable {
    let id: String
    let family: ModelFamily
    let title: String
    let subtitle: String
    let quantLabel: String
    let fileName: String
    let displaySize: String
    let approxBytes: Int64
    let recommended: Bool
    let tags: [String]
    let r2URL: URL
    let hfURL: URL
    var draft: DraftSpec?
    let defaultContextTokens: Int
    /// A multi-part GGUF's files in order, the first named `fileName`.
    var parts: [ModelFile]? = nil
    /// Its vision projector, which lets it see pictures.
    var projector: ModelFile? = nil
    /// The model it was made from, where its name does not say.
    var base: String? = nil

    /// The model's everyday name: what it was made from, or its own.
    var menuTitle: String { base ?? shortTitle }
    /// Who published it on Hugging Face.
    var owner: String { hfURL.path.split(separator: "/").first.map(String.init) ?? "" }

    /// Every file a load needs.
    var files: [ModelFile] { parts ?? [ModelFile(fileName: fileName, url: hfURL, bytes: approxBytes)] }
    /// What a download brings: the model, and its projector.
    var downloadFiles: [ModelFile] { files + [projector].compactMap { $0 } }
    var gib: String { String(format: "%.1f", Double(approxBytes) / 1_073_741_824) }

    /// The GGUF ships its own multi-token-prediction head (`<arch>.nextn_predict_layers`
    /// with `blk.N.nextn.*` tensors). Checked from the published headers: the Qwen4
    /// 35B-A3B quants have one (`qwen4exp.nextn_predict_layers = 1`, `blk.40.nextn.*`);
    /// Inkling 2 Mini does not. With it, drafting needs no separate model in memory,
    /// and the engine uses the head's guesses to read the next pass's experts early.
    var hasEmbeddedMTP: Bool {
        #if APP_STORE
        // Read from the header of unsloth's UD-IQ2_XS: qwen4exp.nextn_predict_layers = 1.
        return hfURL.path.hasPrefix("/unsloth/Qwen4-35B-A3B-GGUF/")
        #else
        return family == .qwen4Uncensored || hfURL.path.hasPrefix("/unsloth/Qwen4-35B-A3B-GGUF/")
        #endif
    }

    /// The model's name and size, for the top of the chat: no finetune or quant.
    var shortTitle: String { ModelName.short(title) }
}

/// The quants of one model. Models found on Hugging Face add their own.
struct ModelFamily: Hashable, Identifiable, Codable {
    let rawValue: String

    #if !APP_STORE
    static let qwen4Uncensored = ModelFamily(rawValue: "Qwen4 35B-A3B Uncensored")
    static let inkling2Mini = ModelFamily(rawValue: "Inkling 2 Mini")
    #endif

    static var allCases: [ModelFamily] {
        var seen = Set<ModelFamily>()
        return ModelCatalog.variants.map(\.family).filter { seen.insert($0).inserted }
    }

    var id: String { rawValue }

    var tagline: String {
        #if !APP_STORE
        switch self {
        case .qwen4Uncensored:
            return "35B total / 3B active MoE • Abliterated (0 refusals) • Engram SSD offload"
        case .inkling2Mini:
            return "26.4B total / 5.4B active looped MoE • Strong coding & reasoning"
        default:
            return "From Hugging Face"
        }
        #else
        return "From Hugging Face"
        #endif
    }
}

enum ModelCatalog {
    #if !APP_STORE
    static let r2Base = "https://magnitude-ios-models.lucasgelfond.workers.dev/models"

    static let qwen4DFlash2 = DraftSpec(
        id: "qwen4-dflash2",
        fileName: "Qwen4-35B-A3B-DFlash2-BF16.gguf",
        displaySize: "0.74 GB",
        approxBytes: 795_000_000,
        r2URL: URL(string: "\(r2Base)/Qwen4-35B-A3B-DFlash2-BF16.gguf")!,
        hfURL: URL(string: "https://huggingface.co/magnitudedev/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-DFlash2-BF16.gguf")!
    )

    static let inklingDFlash2 = DraftSpec(
        id: "inkling-dflash2",
        fileName: "Inkling-2-Mini-DFlash2-BF16.gguf",
        displaySize: "0.92 GB",
        approxBytes: 988_000_000,
        r2URL: URL(string: "\(r2Base)/Inkling-2-Mini-DFlash2-BF16.gguf")!,
        hfURL: URL(string: "https://huggingface.co/magnitudedev/Inkling-2-Mini-DFlash2-GGUF/resolve/main/Inkling-2-Mini-DFlash2-BF16.gguf")!
    )
    #endif

    static let nanbeigeDFlash2 = DraftSpec(
        id: "nanbeige-dflash2",
        fileName: "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf",
        displaySize: "0.49 GB",
        approxBytes: 514_000_000,
        r2URL: {
            #if APP_STORE
            return URL(string: "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/resolve/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf")!
            #else
            return URL(string: "\(r2Base)/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf")!
            #endif
        }(),
        hfURL: URL(string: "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/resolve/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf")!
    )

    /// Every model the app knows: the built-in ones and those downloaded from search.
    static var variants: [ModelVariant] {
        builtIn + suggested + added.filter { model in !suggested.contains { $0.id == model.id } }
    }

    #if APP_STORE
    /// What Models offers before any search, best choice for an iPhone first in each family:
    /// the makers' own originals, with file names and sizes as Hugging Face lists them.
    static let suggested: [ModelVariant] = [
        hf("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
           [("Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf", 9_792_516_224)],
           title: "Inkling 2 Mini", base: "Inkling 2 Mini", projector: ("mmproj-Inkling-2-Mini-BF16.gguf", 641_806_176)),
        hf("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
           [("Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf", 8_975_863_424)],
           title: "Inkling 2 Mini", base: "Inkling 2 Mini", projector: ("mmproj-Inkling-2-Mini-BF16.gguf", 641_806_176)),
        hf("unsloth/Qwen4-35B-A3B-GGUF",
           [("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", 12_954_108_000),
            ("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf", 11_520_258_240)],
           title: "Qwen4 35B A3B", base: "Qwen 4 35B A3B", projector: ("mmproj-F16.gguf", 899_283_200)),
        hf("Nanbeige/Nanbeige4.3-3B-GGUF",
           [("Nanbeige4.3-3B-Q4_K_M.gguf", 2_793_675_360)],
           title: "Nanbeige 4.3 3B", base: "Nanbeige 4.3 3B", draft: nanbeigeDFlash2),
        hf("LiquidAI/LFM3-1.7B-GGUF",
           [("LFM3-1.7B-Q4_K_M.gguf", 1_099_627_808)],
           title: "LFM3 1.7B", base: "LFM 3 1.7B"),
        hf("LiquidAI/LFM3-1.7B-GGUF",
           [("LFM3-1.7B-QAD-Q4_0.gguf", 1_049_615_680)],
           title: "LFM3 1.7B", base: "LFM 3 1.7B"),
    ].compactMap { $0 }
    #else
    /// What Models offers before any search, best choice for an iPhone first in each family.
    static let suggested: [ModelVariant] = [
        hf("jimbothigpen/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-GGUF",
           [("Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-Q2_K_XL-attnQ8_0.gguf", 10_074_949_792)],
           title: "Caveling 2 Mini", base: "Inkling 2 Mini", projector: ("mmproj-Inkling-2-Mini-Q8_0.gguf", 345_910_944)),
        hf("jimbothigpen/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-GGUF",
           [("Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-IQ2_S-attnQ8_0.gguf", 9_275_328_160)],
           title: "Caveling 2 Mini", base: "Inkling 2 Mini", projector: ("mmproj-Inkling-2-Mini-Q8_0.gguf", 345_910_944)),
        hf("SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
           [("UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf", 12_954_108_000),
            ("UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00002-of-00002.gguf", 11_520_258_240)],
           title: "Qwen4 35B A3B Abliterated", base: "Qwen 4 35B A3B", projector: ("mmproj-BF16.gguf", 902_822_144)),
        hf("Nanbeige/Nanbeige4.3-3B-GGUF",
           [("Nanbeige4.3-3B-Q4_K_M.gguf", 2_793_675_360)],
           title: "Nanbeige 4.3 3B", base: "Nanbeige 4.3 3B", draft: nanbeigeDFlash2),
        hf("Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF",
           [("LFM3-1.7B-Heretic-Abliterated-Q4_K_M.gguf", 1_099_627_040)],
           title: "LFM3 1.7B Abliterated", base: "LFM 3 1.7B"),
        hf("Vortecks/LFM3-1.7B-Heretic-Abliterated-GGUF",
           [("LFM3-1.7B-Heretic-Abliterated-Q4_0.gguf", 1_049_614_880)],
           title: "LFM3 1.7B Abliterated", base: "LFM 3 1.7B"),
    ].compactMap { $0 }
    #endif

    /// The makers' own Qwen, which the uncensored one of earlier builds gives way to.
    static let originalQwen: ModelVariant? = {
        #if APP_STORE
        return suggested.first { $0.menuTitle == "Qwen 4 35B A3B" }
        #else
        return hf("unsloth/Qwen4-35B-A3B-GGUF",
                  [("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", 12_954_108_000),
                   ("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf", 11_520_258_240)],
                  title: "Qwen4 35B A3B", base: "Qwen 4 35B A3B", projector: ("mmproj-F16.gguf", 899_283_200))
        #endif
    }()

    /// The model that the chats of the uncensored Qwen go on with: the original, in the released
    /// App Store build at once. Every other build moves them only when the original is whole on
    /// the phone and no uncensored file is left, as they move only once: an App Store build made
    /// for tests or pictures, opened by mistake on a phone with chats, must leave them alone.
    static var qwenToMoveTo: ModelVariant? {
        #if APP_STORE && !DEBUG && !DEMO
        return originalQwen
        #else
        let uncensored = ["Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf", "Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf"]
        guard let originalQwen, isOnPhone(originalQwen),
              !uncensored.contains(where: { FileManager.default.fileExists(atPath: localURL(for: $0).path) }) else { return nil }
        return originalQwen
        #endif
    }

    /// At launch, before anything asks for a model: the original Qwen takes the uncensored one's
    /// place in the list and as the model last used.
    static func settleQwen() {
        #if !APP_STORE
        guard let original = qwenToMoveTo else { return }
        remember(original)
        let key = "tsunami_selected_model"
        if let last = UserDefaults.standard.string(forKey: key), builtIn.contains(where: { $0.family == .qwen4Uncensored && $0.id == last }) {
            UserDefaults.standard.set(original.id, forKey: key)
        }
        #endif
    }

    private static func hf(
        _ repo: String, _ files: [(String, Int64)], title: String, base: String,
        projector: (String, Int64)? = nil, draft: DraftSpec? = nil
    ) -> ModelVariant? {
        var variant = HuggingFace.variant(repo: repo, files: files.map { (path: $0.0, size: $0.1) }, title: title)
        variant?.base = base
        variant?.projector = projector.flatMap { HuggingFace.file(repo: repo, path: $0.0, size: $0.1) }
        variant?.draft = draft
        return variant
    }

    private static let addedKey = "tsunami_added_models"
    private static var added: [ModelVariant] = UserDefaults.standard.data(forKey: addedKey)
        .flatMap { try? JSONDecoder().decode([ModelVariant].self, from: $0) } ?? []

    /// Remember a model found by search, so it can be loaded on later launches.
    static func remember(_ variant: ModelVariant) {
        guard !variants.contains(where: { $0.id == variant.id }) else { return }
        added.append(variant)
        UserDefaults.standard.set(try? JSONEncoder().encode(added), forKey: addedKey)
    }

    #if APP_STORE
    private static let builtIn: [ModelVariant] = []
    #else
    private static let builtIn: [ModelVariant] = [
        ModelVariant(
            id: "qwen4-35b-a3b-uncensored-iq2_xs",
            family: .qwen4Uncensored,
            title: "Qwen4 35B-A3B Uncensored",
            subtitle: "Fastest 35B MoE streaming on 8 GB iPhone (79.8% match)",
            quantLabel: "AD-IQ2_XS",
            fileName: "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf",
            displaySize: "22.6 GiB",
            approxBytes: 24_235_000_000,
            recommended: true,
            tags: ["Uncensored", "DFlash2", "R2 Edge"],
            r2URL: URL(string: "\(r2Base)/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf")!,
            hfURL: URL(string: "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf")!,
            draft: qwen4DFlash2,
            defaultContextTokens: 32768
        ),
        ModelVariant(
            id: "qwen4-35b-a3b-uncensored-iq3_s",
            family: .qwen4Uncensored,
            title: "Qwen4 35B-A3B Uncensored",
            subtitle: "Higher accuracy (~3-bit, 86.5% match, ~30% larger reads)",
            quantLabel: "AD-IQ3_S",
            fileName: "Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf",
            displaySize: "29.0 GiB",
            approxBytes: 31_085_000_000,
            recommended: false,
            tags: ["Uncensored", "DFlash2", "Higher Quality"],
            r2URL: URL(string: "\(r2Base)/Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf")!,
            hfURL: URL(string: "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf")!,
            draft: qwen4DFlash2,
            defaultContextTokens: 32768
        ),
        ModelVariant(
            id: "inkling-2-mini-iq2_s",
            family: .inkling2Mini,
            title: "Inkling 2 Mini",
            subtitle: "Smallest of the GSQ-RCO quants",
            quantLabel: "IQ2_S",
            fileName: "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
            displaySize: "8.4 GiB",
            approxBytes: 8_975_863_424,
            recommended: false,
            tags: ["Compact", "DFlash2"],
            // Not on the R2 mirror.
            r2URL: URL(string: "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf")!,
            hfURL: URL(string: "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf")!,
            draft: inklingDFlash2,
            defaultContextTokens: 32768
        ),
        ModelVariant(
            id: "inkling-2-mini-q2_k_xl",
            family: .inkling2Mini,
            title: "Inkling 2 Mini",
            subtitle: "Compact looped MoE with GSQ-RCO quantization",
            quantLabel: "Q2_K_XL",
            fileName: "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf",
            displaySize: "9.1 GiB",
            approxBytes: 9_792_000_000,
            recommended: true,
            tags: ["Compact", "DFlash2", "R2 Edge"],
            r2URL: URL(string: "\(r2Base)/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf")!,
            hfURL: URL(string: "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf")!,
            draft: inklingDFlash2,
            defaultContextTokens: 32768
        ),
        ModelVariant(
            id: "inkling-2-mini-iq3_s",
            family: .inkling2Mini,
            title: "Inkling 2 Mini",
            subtitle: "Higher-precision 3-bit looped MoE",
            quantLabel: "IQ3_S",
            fileName: "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            displaySize: "10.6 GiB",
            approxBytes: 11_425_000_000,
            recommended: false,
            tags: ["DFlash2", "Higher Quality"],
            r2URL: URL(string: "\(r2Base)/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")!,
            hfURL: URL(string: "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")!,
            draft: inklingDFlash2,
            defaultContextTokens: 32768
        ),
    ]
    #endif

    static var modelsDirectory: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = DemoMode.modelsDirectory ?? docs.appendingPathComponent("Models", isDirectory: true)
        if !FileManager.default.fileExists(atPath: dir.path) {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var mutableDir = dir
            try? mutableDir.setResourceValues(values)
        }
        return dir
    }

    static func localURL(for fileName: String) -> URL {
        modelsDirectory.appendingPathComponent(fileName)
    }

    /// Which models are complete on the phone, kept until a file changes: views ask for
    /// every row on every redraw.
    private static var complete: [String: Bool] = [:]
    static func filesChanged() { complete = [:] }

    static func isDownloaded(_ variant: ModelVariant) -> Bool {
        if let known = complete[variant.id] { return known }
        let whole = variant.files.allSatisfy { isComplete($0, exact: variant.parts != nil) }
        complete[variant.id] = whole
        return whole
    }

    /// The same, always from the files: for use off the main thread.
    static func isOnPhone(_ variant: ModelVariant) -> Bool {
        variant.files.allSatisfy { isComplete($0, exact: variant.parts != nil) }
    }

    /// The projector is on the phone, so the model can be loaded with it.
    static func hasVision(_ variant: ModelVariant) -> Bool {
        variant.projector.map { isComplete($0, exact: true) } ?? false
    }

    /// `exact`: the size is Hugging Face's own, not a rounded one.
    static func isComplete(_ file: ModelFile, exact: Bool) -> Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: localURL(for: file.fileName).path),
              let size = attrs[.size] as? Int64 else { return false }
        return exact ? size == file.bytes : size > 10_000_000 // a finished download, not an empty placeholder
    }

    static func isDraftDownloaded(_ draft: DraftSpec) -> Bool {
        let url = localURL(for: draft.fileName)
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? Int64 else { return false }
        return size > 50_000_000
    }
}

/// Readable names out of Hugging Face repository and file names.
enum ModelName {
    private static let packaging: Set<String> = [
        "gguf", "i1", "imatrix", "ud", "ad", "gsq", "rco", "mtp", "qat", "dflash2", "bit",
    ]
    private static let modifiers: Set<String> = [
        "it", "instruct", "chat", "uncensored", "abliterated", "heretic", "unbound", "thinking",
        "reasoning", "distill", "distilled", "qat", "gguf", "mtp",
    ]
    private static let quantPattern = #"(?i)(?<![A-Za-z0-9])((?:I|P|T)?Q\d[A-Za-z0-9_]*|BF16|F16|F32)(?![A-Za-z0-9])"#

    /// "unsloth/Qwen3.5-4B-GGUF" → "Qwen3.5 4B".
    static func title(repository: String) -> String {
        var name = repository.split(separator: "/").last.map(String.init) ?? repository
        // bartowski prefixes the original owner: "Qwen_Qwen3.5-4B-GGUF".
        name = name.replacingOccurrences(of: #"^[A-Za-z][A-Za-z.\-]*_(?=[A-Za-z])"#, with: "", options: .regularExpression)
        let words = name.split(separator: "-").map(String.init).filter {
            !packaging.contains($0.lowercased()) && quant(in: $0) != $0
        }
        let title = words.joined(separator: " ").replacingOccurrences(of: "_", with: " ")
        return title.isEmpty ? name : title.prefix(1).uppercased() + title.dropFirst()
    }

    /// The words before the first finetune word, with the version apart from the name:
    /// "Qwen4 35B-A3B Uncensored" → "Qwen 4 35B A3B".
    static func short(_ title: String) -> String {
        let words = title.split(whereSeparator: { $0 == " " || $0 == "-" }).map(String.init)
        let name = words.prefix { !modifiers.contains($0.lowercased()) }
        guard !name.isEmpty else { return title }
        return name.joined(separator: " ")
            .replacingOccurrences(of: #"^([A-Za-z]{3,})(\d)"#, with: "$1 $2", options: .regularExpression)
    }

    /// The quant a file name or a search states: "Inkling-2-Mini-UD-Q4_K_XL.gguf" → "Q4_K_XL".
    static func quant(in text: String) -> String? {
        guard let regex = try? NSRegularExpression(pattern: quantPattern),
              let match = regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).first,
              let range = Range(match.range(at: 1), in: text) else { return nil }
        return String(text[range])
    }
}
