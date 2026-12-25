import Foundation

/// One quant of a model with its saved profiles.
struct QuantProfiles: Identifiable {
    let quant: ModelVariant
    let isHere: Bool
    let profiles: [TsunamiStore.Profile]
    var id: String { quant.id }
}

/// A model as the lists show it: its quants on the phone, and those only a profile still names.
struct ModelGroup: Identifiable {
    /// Its repository.
    let id: String
    let quants: [QuantProfiles]
    var name: String { quants[0].quant.displayName }
    var isHere: Bool { quants.contains(where: \.isHere) }
}

extension ModelVariant {
    /// What the quants of one model share: where they come from.
    var repository: String { HuggingFace.source(of: self)?.repository ?? id }
    /// Everything its download brings, in bytes.
    var downloadBytes: Int64 { downloadFiles.reduce(0) { $0 + $1.bytes } }
}

extension EngineController {
    /// The models with a quant on the phone or a saved profile, in the order of `mine`.
    func groups(_ mine: [ModelVariant]) -> [ModelGroup] {
        let _ = profilesRevision
        var order: [String] = []
        var quants: [String: [QuantProfiles]] = [:]
        let here = Set(mine.map(\.id))
        for quant in mine + ModelCatalog.variants.filter({ !here.contains($0.id) }) {
            let saved = savedProfiles(of: quant)
            guard here.contains(quant.id) || !saved.isEmpty else { continue }
            let repository = quant.repository
            if quants[repository] == nil { order.append(repository) }
            quants[repository, default: []].append(.init(quant: quant, isHere: here.contains(quant.id), profiles: saved))
        }
        return order.map { ModelGroup(id: $0, quants: quants[$0] ?? []) }
    }

    private static let defaultsKey = "tsunami_default_quants"
    /// The quants made default, newest first, by repository. One still to download waits at the front.
    private static var defaults: [String: [String]] {
        get { UserDefaults.standard.dictionary(forKey: defaultsKey) as? [String: [String]] ?? [:] }
        set { UserDefaults.standard.set(newValue, forKey: defaultsKey) }
    }

    /// The quant a model is used with: the last one made default that is on the phone, else the chat's, else the first.
    func defaultQuant(of group: ModelGroup) -> ModelVariant? {
        let here = group.quants.filter(\.isHere).map(\.quant)
        let chosen = Self.defaults[group.id]?.lazy.compactMap { id in here.first { $0.id == id } }.first
        return chosen ?? here.first { $0.id == chatModel?.id } ?? here.first
    }

    /// Whether this quant, now on the phone, was made default before it was downloaded.
    func waitsAsDefault(_ quant: ModelVariant) -> Bool {
        chatModel?.id != quant.id && chatModel?.repository == quant.repository && Self.defaults[quant.repository]?.first == quant.id
    }

    /// Use the model with this profile (none: the automatic setting) at this quant from now on. A quant that is not on
    /// the phone takes over once it is.
    func makeDefault(_ profile: TsunamiStore.Profile?, of quant: ModelVariant) {
        setDefaultProfile(profile, of: quant)
        let others = Self.defaults[quant.repository]?.filter { $0 != quant.id } ?? []
        Self.defaults[quant.repository] = [quant.id] + others
        guard ModelCatalog.isDownloaded(quant) else { return }
        if waitsAsDefault(quant) { useForChat?(quant) } else { defaultProfileChanged(of: quant) }
    }
}
