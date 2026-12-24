import Foundation
import UIKit

/// One persisted Metal kernel profile & benchmark attempt for a specific
/// (deviceIdentifier, modelId, quantLabel) tuple.
struct SavedMetalProfile: Identifiable, Codable, Hashable {
    let id: UUID
    let deviceIdentifier: String
    let modelId: String
    let quantLabel: String
    let name: String
    let createdAt: Date
    let attemptIndex: Int
    let decodeMedianUs: Double
    let decodeBandwidthGBs: Double
    let prefillMedianUs: Double
    let estDecodeTokPerSec: Double
    let estPrefillTokPerSec: Double
    let maxAbsError: Float
    let verified: Bool
    let compileMs: Double
    let mslSource: String
    let notes: String
}

/// Persists per-device, per-model-quant Metal kernel optimization histories and
/// selects the fastest verified decode profile by default.
@MainActor
final class ProfileStore: ObservableObject {
    @Published private(set) var profiles: [SavedMetalProfile] = []
    @Published var selectedProfileByVariant: [String: UUID] = [:]

    let deviceIdentifier: String
    private let fileURL: URL

    init() {
        self.deviceIdentifier = Self.hardwareModelIdentifier()
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("Profiles", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        self.fileURL = dir.appendingPathComponent("metal_profiles.json")
        load()
    }

    func profiles(for variant: ModelVariant) -> [SavedMetalProfile] {
        profiles
            .filter {
                $0.deviceIdentifier == deviceIdentifier &&
                $0.modelId == variant.id &&
                $0.quantLabel == variant.quantLabel
            }
            .sorted { a, b in
                if a.verified != b.verified { return a.verified && !b.verified }
                return a.decodeMedianUs < b.decodeMedianUs
            }
    }

    func fastestDecode(for variant: ModelVariant) -> SavedMetalProfile? {
        profiles(for: variant).filter(\.verified).min(by: { $0.decodeMedianUs < $1.decodeMedianUs })
    }

    func fastestPrefill(for variant: ModelVariant) -> SavedMetalProfile? {
        profiles(for: variant).filter(\.verified).min(by: { $0.prefillMedianUs < $1.prefillMedianUs })
    }

    func activeProfile(for variant: ModelVariant) -> SavedMetalProfile? {
        if let id = selectedProfileByVariant[variant.id],
           let found = profiles(for: variant).first(where: { $0.id == id }) {
            return found
        }
        return fastestDecode(for: variant)
    }

    func select(_ profile: SavedMetalProfile, for variant: ModelVariant) {
        selectedProfileByVariant[variant.id] = profile.id
    }

    func record(_ profile: SavedMetalProfile, autoSelectIfFastestDecode: Bool = true) {
        profiles.append(profile)
        save()
        if autoSelectIfFastestDecode && profile.verified {
            let matching = profiles.filter {
                $0.deviceIdentifier == profile.deviceIdentifier &&
                $0.modelId == profile.modelId &&
                $0.quantLabel == profile.quantLabel &&
                $0.verified
            }
            if let best = matching.min(by: { $0.decodeMedianUs < $1.decodeMedianUs }),
               best.id == profile.id {
                selectedProfileByVariant[profile.modelId] = profile.id
            }
        }
    }

    func clear(for variant: ModelVariant) {
        profiles.removeAll {
            $0.deviceIdentifier == deviceIdentifier &&
            $0.modelId == variant.id &&
            $0.quantLabel == variant.quantLabel
        }
        selectedProfileByVariant.removeValue(forKey: variant.id)
        save()
    }

    private func load() {
        guard let data = try? Data(contentsOf: fileURL),
              let decoded = try? JSONDecoder().decode([SavedMetalProfile].self, from: data) else {
            return
        }
        profiles = decoded
    }

    private func save() {
        guard let data = try? JSONEncoder().encode(profiles) else { return }
        try? data.write(to: fileURL, options: .atomic)
    }

    private static func hardwareModelIdentifier() -> String {
        var sysinfo = utsname()
        uname(&sysinfo)
        let mirror = Mirror(reflecting: sysinfo.machine)
        let id = mirror.children.reduce(into: "") { acc, el in
            guard let v = el.value as? Int8, v != 0 else { return }
            acc.append(Character(UnicodeScalar(UInt8(v))))
        }
        return id.isEmpty ? UIDevice.current.model : id
    }
}
