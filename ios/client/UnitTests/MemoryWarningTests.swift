import XCTest
@testable import TsunamiCore

/// The profile page's warning of less than 1 GB free memory: orange below 1 GB, red below 0.5 GB, nothing from 1 GB, and saving stays allowed.
final class MemoryWarningTests: XCTestCase {
    func testTheThresholdsAre1GBAndHalfAGB() {
        XCTAssertEqual(MemoryWarning.text, "At least 1 GB of free memory is recommended")
        XCTAssertNil(MemoryWarning.of(freeBytes: 5e9))
        XCTAssertNil(MemoryWarning.of(freeBytes: 1.0e9), "1 GB is enough")
        XCTAssertNil(MemoryWarning.of(freeBytes: 1.2e9))
        XCTAssertEqual(MemoryWarning.of(freeBytes: 0.9e9), .orange)
        XCTAssertEqual(MemoryWarning.of(freeBytes: 0.5e9), .orange, "0.5 GB is not below 0.5 GB")
        XCTAssertEqual(MemoryWarning.of(freeBytes: 0.4e9), .red)
        XCTAssertEqual(MemoryWarning.of(freeBytes: 0), .red)
        XCTAssertEqual(MemoryWarning.of(freeBytes: -0.3e9), .red, "a setting that is over has less than nothing free")
    }

    /// The page says "1.0 GB free" for 0.96 GB: the warning goes by the figure that is shown, so the two never disagree.
    func testTheWarningGoesByTheFigureTheCardShows() {
        XCTAssertNil(MemoryWarning.of(freeBytes: 0.96e9), "the card says 1.0 GB")
        XCTAssertEqual(MemoryWarning.of(freeBytes: 0.94e9), .orange, "the card says 0.9 GB")
        XCTAssertEqual(MemoryWarning.of(freeBytes: 0.46e9), .orange, "the card says 0.5 GB")
        XCTAssertEqual(MemoryWarning.of(freeBytes: 0.44e9), .red, "the card says 0.4 GB")
    }

    func testDrafterBudgetChecksNanbeigeAndQwenOn8GBiPhone() {
        let budget = 5.73e9
        let margin = 0.6e9
        // Nanbeige 4.3 3B (~3.1 GB total) + Q4_K_M DFlash2 (~0.51 GB) fits with ~1.5 GB free.
        XCTAssertTrue(DrafterBudget.fits(budget: budget, margin: margin, baseUsed: 3.1e9, drafter: 0.514e9))
        XCTAssertEqual(DrafterBudget.freeBytes(budget: budget, margin: margin, baseUsed: 3.1e9, drafter: 0.514e9), 1.516e9, accuracy: 1e6)
        // Qwen 4 35B at 48K (~4.59 GB) + DFlash2 (~0.795 GB) + margin (0.6 GB) overflows budget.
        XCTAssertFalse(DrafterBudget.fits(budget: budget, margin: margin, baseUsed: 4.59e9, drafter: 0.795e9))
    }

    func testLiveMemoryPressureAndLargeMoEContextWarning() {
        XCTAssertEqual(LiveMemoryPressure.of(availableBytes: 0), .normal)
        XCTAssertEqual(LiveMemoryPressure.of(availableBytes: 1_500_000_000), .normal)
        XCTAssertEqual(LiveMemoryPressure.of(availableBytes: 1_650_000_000, sawSystemWarning: true), .normal, "1.65 GB headroom must not trigger a critical warning from a transient OS notification")
        XCTAssertEqual(LiveMemoryPressure.of(availableBytes: 750_000_000), .warning)
        XCTAssertEqual(LiveMemoryPressure.of(availableBytes: 750_000_000, sawSystemWarning: true), .critical)
        XCTAssertEqual(LiveMemoryPressure.of(availableBytes: 300_000_000), .critical)
        XCTAssertNotNil(LiveMemoryPressure.warning.message)
        XCTAssertNotNil(LiveMemoryPressure.critical.message)
        XCTAssertNil(LiveMemoryPressure.normal.message)

        // Never tell a user at 24K context to "lower context to 32K".
        let msgAt48K = LiveMemoryPressure.critical.message(contextTokens: 49_152) ?? ""
        XCTAssertTrue(msgAt48K.contains("32K"))
        let msgAt24K = LiveMemoryPressure.critical.message(contextTokens: 24_576) ?? ""
        XCTAssertFalse(msgAt24K.contains("32K"), "must not suggest lowering to 32K when already at 24K")
        let msgAt8K = LiveMemoryPressure.critical.message(contextTokens: 8_192) ?? ""
        XCTAssertFalse(msgAt8K.contains("32K"))
        XCTAssertFalse(msgAt8K.contains("Lower context"))

        // Qwen 4 35B (24.2 GB) at 48K on an 8 GB phone warns; 32K does not; small model at 64K does not.
        XCTAssertTrue(LiveMemoryPressure.shouldWarnLargeContext(modelBytes: 24_235_000_000, contextTokens: 49_152, deviceTotalBytes: 8_000_000_000))
        XCTAssertFalse(LiveMemoryPressure.shouldWarnLargeContext(modelBytes: 24_235_000_000, contextTokens: 32_768, deviceTotalBytes: 8_000_000_000))
        XCTAssertFalse(LiveMemoryPressure.shouldWarnLargeContext(modelBytes: 2_793_675_360, contextTokens: 65_536, deviceTotalBytes: 8_000_000_000))
    }
}
