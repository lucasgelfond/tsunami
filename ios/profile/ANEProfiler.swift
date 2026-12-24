import CoreML
import Foundation

struct ANEBenchResult: Codable, Hashable {
    let aneMedianUs: Double
    let cpuMedianUs: Double
    let speedupVsCPU: Double
    let aneGflops: Double
    let loadMs: Double
    let estDFlashDraftMs: Double
    /// How many independent runs were averaged, and their spread.
    var runs: Int = 1
    var aneStdUs: Double = 0
    var cpuStdUs: Double = 0
    var aneRunMediansUs: [Double] = []
    var measuredAt: Date = Date()
}

/// Real on-device Apple Neural Engine (ANE) profiler using public Core ML (`ANEProbe.mlmodelc`).
/// Compares `.cpuAndNeuralEngine` vs `.cpuOnly` on a 4-layer 512x512 FP16 network (~2.1M FLOPs/pass).
final class ANEProfiler {
    private static let flopsPerPass: Double = 4.0 * 2.0 * 512.0 * 512.0 // 2,097,152 FLOPs

    /// `runs` independent timed passes per compute unit (each the median of 40
    /// predictions after warmup), averaged: one pass is noisy on a phone that is
    /// also thermally managing and scheduling other work.
    static func benchmark(runs: Int = 10, progress: ((Int, Int) -> Void)? = nil) throws -> ANEBenchResult {
        guard let modelURL = Bundle.main.url(forResource: "ANEProbe", withExtension: "mlmodelc") else {
            throw NSError(
                domain: "TsunamiANE",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "ANEProbe.mlmodelc not found in app bundle."]
            )
        }

        let inputArray = try MLMultiArray(shape: [512], dataType: .float16)
        let ptr = inputArray.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<512 {
            ptr[i] = Float16(sin(Double(i) * 0.07) * 0.5)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: inputArray)])

        func timeUnits(_ units: MLComputeUnits, step: Int) throws -> (medians: [Double], loadMs: Double) {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = units
            let t0 = CFAbsoluteTimeGetCurrent()
            let model = try MLModel(contentsOf: modelURL, configuration: cfg)
            let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

            // Warmup (triggers ANE compilation & residency)
            for _ in 0..<8 {
                _ = try model.prediction(from: provider)
            }

            var medians: [Double] = []
            for run in 0..<max(runs, 1) {
                var samples: [Double] = []
                samples.reserveCapacity(40)
                for _ in 0..<40 {
                    let s = CFAbsoluteTimeGetCurrent()
                    _ = try model.prediction(from: provider)
                    samples.append((CFAbsoluteTimeGetCurrent() - s) * 1_000_000.0)
                }
                samples.sort()
                medians.append(samples[samples.count / 2])
                progress?(step * runs + run + 1, 2 * runs)
            }
            return (medians, loadMs)
        }

        func meanStd(_ xs: [Double]) -> (Double, Double) {
            let mean = xs.reduce(0, +) / Double(max(xs.count, 1))
            let variance = xs.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(max(xs.count - 1, 1))
            return (mean, variance.squareRoot())
        }

        let aneRuns = try timeUnits(.cpuAndNeuralEngine, step: 0)
        let cpuRuns = try timeUnits(.cpuOnly, step: 1)
        let (aneMean, aneStd) = meanStd(aneRuns.medians)
        let (cpuMean, cpuStd) = meanStd(cpuRuns.medians)
        let ane = (medianUs: aneMean, loadMs: aneRuns.loadMs)
        let cpu = (medianUs: cpuMean, loadMs: cpuRuns.loadMs)
        let speedup = cpu.medianUs / max(ane.medianUs, 1.0)
        let gflops = (Self.flopsPerPass / (max(ane.medianUs, 1.0) / 1_000_000.0)) / 1e9
        // Rough scaling from 4-layer 512-dim probe to a 5-layer DFlash2 drafter step
        let estDraftMs = (ane.medianUs / 1000.0) * 6.5

        return ANEBenchResult(
            aneMedianUs: ane.medianUs,
            cpuMedianUs: cpu.medianUs,
            speedupVsCPU: speedup,
            aneGflops: gflops,
            loadMs: ane.loadMs,
            estDFlashDraftMs: estDraftMs,
            runs: max(runs, 1),
            aneStdUs: aneStd,
            cpuStdUs: cpuStd,
            aneRunMediansUs: aneRuns.medians
        )
    }
}
