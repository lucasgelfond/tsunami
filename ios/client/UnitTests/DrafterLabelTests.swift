import XCTest
@testable import TsunamiCore

/// The names are of files on Hugging Face.
final class DrafterLabelTests: XCTestCase {
    func testACoreMLDrafterSaysItsBitsAndCoreML() {
        let label = DrafterLabel(kind: "DFlash 2", bits: 8, hardware: .neuralEngine)
        let expected = "DFlash 2 (8-bit, CoreML)"
        XCTAssertEqual(label.text, expected)
    }

    func testAGPUDrafterSaysItsBitsAndGPU() {
        let label = DrafterLabel(kind: "DFlash", bits: 2, hardware: .gpu)
        let expected = "DFlash (2-bit, GPU)"
        XCTAssertEqual(label.text, expected)
    }

    func testTheKindAndBitsAreReadFromTheFileName() {
        let expected = [
            "LFM3-1.7B-DFlash2-BF16.gguf": "DFlash 2 (16-bit, GPU)",
            "LFM3-1.7B-DFlash2-Q8_0.gguf": "DFlash 2 (8-bit, GPU)",
            "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf": "DFlash 2 (4-bit, GPU)",
            "dflash2-Qwen4-35B-A3B-Q8_0.gguf": "DFlash 2 (8-bit, GPU)",
            "Qwen4-35B-A3B-DFlash2-MXFP4.gguf": "DFlash 2 (4-bit, GPU)",
            "LFM3-1.7B-DFlash-IQ2_XS.gguf": "DFlash (2-bit, GPU)",
            "dspark_qwen3_8b-Q4_0.gguf": "DSpark (4-bit, GPU)",
        ]
        for (fileName, text) in expected {
            let label = DrafterLabel(fileName: fileName, hardware: .gpu)
            XCTAssertEqual(label?.text, text, fileName)
        }
    }

    func testBitsAreLeftOutWhereTheNameDoesNotSay() {
        let label = DrafterLabel(fileName: "dflash-Paretrix-Balanced.gguf", hardware: .gpu)
        let expected = "DFlash (GPU)"
        XCTAssertEqual(label?.text, expected)
    }

    func testAModelIsNoDrafter() {
        let label = DrafterLabel(fileName: "Nanbeige4.3-3B-Q4_K_M.gguf", hardware: .gpu)
        XCTAssertNil(label)
    }

    func testASpeedupMeasuredHereIsAPlainPercentage() {
        let speedup = DrafterSpeedup(ratio: 1.45, isMeasured: true)
        let expected = "+45%"
        XCTAssertEqual(speedup.text, expected)
    }

    func testASlowdownIsNegative() {
        let speedup = DrafterSpeedup(ratio: 0.9, isMeasured: true)
        let expected = "−10%"
        XCTAssertEqual(speedup.text, expected)
    }

    func testASpeedupFromAnotherDeviceIsMarkedApproximate() {
        let speedup = DrafterSpeedup(ratio: 2.7, isMeasured: false)
        let expected = "~+170%"
        XCTAssertEqual(speedup.text, expected)
    }

    func testEstimatesAreCloseToWhatWeTimed() {
        let model: Int64 = 1_049_615_680
        let timed: [(kind: String, bits: Int, hardware: DrafterLabel.Hardware, bytes: Int64, ratio: Double)] = [
            ("DFlash 2", 16, .gpu, 686_000_000, 2.66),
            ("DFlash 2", 8, .neuralEngine, 644_000_000, 2.23),
            ("DSpark", 16, .gpu, 663_701_152, 2.25),
            ("DSpark", 8, .gpu, 356_502_304, 2.31),
        ]
        for (kind, bits, hardware, bytes, ratio) in timed {
            let label = DrafterLabel(kind: kind, bits: bits, hardware: hardware)
            let estimate = DrafterSpeedup.estimate(label, bytes: bytes, modelBytes: model)
            XCTAssertEqual(estimate?.ratio ?? 0, ratio, accuracy: 0.1, label.text)
        }
    }

    func testAKindWeHaveNotTimedHasNoEstimate() {
        let label = DrafterLabel(kind: "DFlash", bits: 8, hardware: .gpu)
        let estimate = DrafterSpeedup.estimate(label, bytes: 400_000_000, modelBytes: 1_000_000_000)
        XCTAssertNil(estimate)
    }
}
