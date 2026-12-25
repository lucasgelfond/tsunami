import Foundation

/// A model's saved profiles and what its default one means for context and speed.
extension EngineController {
    func savedProfiles(of variant: ModelVariant) -> [TsunamiStore.Profile] {
        TsunamiStore.shared.profiles(modelFileID: Self.modelFileID(variant)).sorted { $0.id < $1.id }
    }

    func defaultProfile(of variant: ModelVariant) -> TsunamiStore.Profile? {
        savedProfiles(of: variant).first(where: \.isDefault)
    }

    /// None: the setting the engine picks by itself.
    func setDefaultProfile(_ profile: TsunamiStore.Profile?, of variant: ModelVariant) {
        TsunamiStore.shared.setDefaultProfile(profile?.id, modelFileID: Self.modelFileID(variant))
        profilesRevision += 1
    }

    /// A new default profile of the chat's model takes effect now.
    func defaultProfileChanged(of variant: ModelVariant) {
        if chatModel?.id == variant.id, state == "ready" || state == "loading" { loadForChat(variant) }
    }

    func rename(_ profile: TsunamiStore.Profile, to name: String) {
        TsunamiStore.shared.renameProfile(profile.id, to: name, modelFileID: profile.modelFileID)
        profilesRevision += 1
    }

    func deleteProfile(_ profile: TsunamiStore.Profile) {
        TsunamiStore.shared.deleteProfile(profile.id)
        profilesRevision += 1
    }

    /// Save a setting, planned and checked before, as a profile of `variant`, in place of
    /// `old` if given.
    func saveProfile(
        of variant: ModelVariant, name: String, context: Int, kv: KVPrecision, slots: Int?, weightCap: UInt64?,
        drafter: String = "none", replacing old: TsunamiStore.Profile?, makeDefault: Bool
    ) -> TsunamiStore.Profile? {
        if let old, old.name != name || old.modelFileID != Self.modelFileID(variant) { TsunamiStore.shared.deleteProfile(old.id) }
        let id = TsunamiStore.shared.saveProfile(
            name: name, modelFileID: Self.modelFileID(variant), kvCodec: kv.rawValue, contextTokens: context,
            expertSlots: slots, weightCapBytes: weightCap, drafter: drafter, makeDefault: makeDefault)
        profilesRevision += 1
        return savedProfiles(of: variant).first { $0.id == id }
    }

    /// What a menu row shows: the default profile's name, context and speed.
    func figures(for variant: ModelVariant, speeds: SpeedEstimates) -> ModelFigures {
        let _ = profilesRevision
        guard let profile = defaultProfile(of: variant) else { return automaticFigures(of: variant) }
        return figures(of: profile, model: variant)
    }

    func automaticFigures(of variant: ModelVariant) -> ModelFigures {
        let estimate = estimateOf?(variant.id)
        return ModelFigures(
            profile: "Default",
            context: estimate.flatMap { $0.fits ? $0.context_tokens : nil },
            speed: chatSpeeds[variant.id]
                ?? estimate.flatMap { e in e.decode_tokens_per_second.map { corrected($0, streamed: e.streamed) } }
        )
    }

    func figures(of profile: TsunamiStore.Profile, model variant: ModelVariant) -> ModelFigures {
        var speed = chatSpeeds[Self.speedKey(variant.id, profile: profile.name)]
        if speed == nil { speed = plannedSpeeds[Self.planKey(profile, model: variant)].map { corrected($0.speed, streamed: $0.streamed) } }
        return ModelFigures(profile: profile.name, context: profile.contextTokens, speed: speed)
    }

    /// Where a profile's predicted speed is kept: its setting, so a changed one asks again.
    static func planKey(_ profile: TsunamiStore.Profile, model variant: ModelVariant) -> String {
        "\(variant.id)|\(profile.contextTokens)|\(profile.kvCodec)|\(profile.weightCapBytes ?? 0)"
    }

    /// Where a measured speed is kept: a model at one profile (none: its default setting).
    static func speedKey(_ variantID: String, profile: String?) -> String {
        profile.map { "\(variantID)|\($0)" } ?? variantID
    }
}
