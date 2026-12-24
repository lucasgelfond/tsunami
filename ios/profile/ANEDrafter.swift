import CoreML
import Foundation

/// Public Core ML Apple Neural Engine (ANE) speculative drafter loader.
/// Uses `MLComputeUnits.cpuAndNeuralEngine` (100% App Store & TestFlight safe).
/// Looks for a compiled Core ML DFlash2 package (`<model>-DFlash2.mlmodelc`) in Documents/Models;
/// when not present, Tsunami transparently falls back to DFlash2 GGUF on Metal via Magnitude.
final class ANEDrafter {
    enum Status: Equatable {
        case unavailable(String)
        case ready(String)
    }

    private(set) var model: MLModel?
    private(set) var status: Status = .unavailable("Using Metal DFlash2 GGUF (no .mlmodelc drafter found)")

    func prepare(for variant: ModelVariant) -> Status {
        // A model from search has no drafter of its own.
        guard let draft = variant.draft else {
            model = nil
            status = .unavailable("No drafter for this model")
            return status
        }
        let baseName = draft.fileName.replacingOccurrences(of: "-BF16.gguf", with: ".mlmodelc")
        let compiledURL = ModelCatalog.modelsDirectory.appendingPathComponent(baseName)

        guard FileManager.default.fileExists(atPath: compiledURL.path) else {
            model = nil
            status = .unavailable("Place \(baseName) in Files→Tsunami→Models for ANE drafting (Metal DFlash2 active)")
            return status
        }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        do {
            self.model = try MLModel(contentsOf: compiledURL, configuration: config)
            self.status = .ready("Core ML ANE Drafter active (\(baseName))")
        } catch {
            self.model = nil
            self.status = .unavailable("ANE load failed: \(error.localizedDescription)")
        }
        return status
    }
}
