import XCTest
@testable import TsunamiCore

/// Large downloads wait for Wi-Fi unless the switch "Download over mobile data" in Settings is on.
final class DownloadPolicyTests: XCTestCase {
    private let model: Int64 = 4_000_000_000
    private func defaults() -> UserDefaults {
        let suite = "DownloadPolicyTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        addTeardownBlock { defaults.removePersistentDomain(forName: suite) }
        return defaults
    }

    func testByDefaultAModelDoesNotUseMobileData() {
        let defaults = defaults()
        XCTAssertFalse(DownloadPolicy.allowsCellular(defaults))
        let config = DownloadPolicy.configuration(forBytes: model, allowsCellular: DownloadPolicy.allowsCellular(defaults))
        XCTAssertFalse(config.allowsCellularAccess)
        XCTAssertFalse(config.allowsExpensiveNetworkAccess)
        XCTAssertTrue(config.waitsForConnectivity, "it waits for Wi-Fi, it does not fail")
    }

    func testTheSwitchLetsItUseMobileDataAndOffTakesItBack() {
        let defaults = defaults()
        defaults.set(true, forKey: DownloadPolicy.cellularKey)
        var config = DownloadPolicy.configuration(forBytes: model, allowsCellular: DownloadPolicy.allowsCellular(defaults))
        XCTAssertTrue(config.allowsCellularAccess)
        XCTAssertTrue(config.allowsExpensiveNetworkAccess)
        XCTAssertTrue(config.waitsForConnectivity)
        defaults.set(false, forKey: DownloadPolicy.cellularKey)
        config = DownloadPolicy.configuration(forBytes: model, allowsCellular: DownloadPolicy.allowsCellular(defaults))
        XCTAssertFalse(config.allowsCellularAccess)
    }

    /// The projector (about 350 MB) and drafters count; a small file does not.
    func testOnlyLargeFilesWait() {
        XCTAssertFalse(DownloadPolicy.configuration(forBytes: 345_910_944, allowsCellular: false).allowsCellularAccess)
        XCTAssertFalse(DownloadPolicy.configuration(forBytes: 100_000_000, allowsCellular: false).allowsCellularAccess)
        XCTAssertTrue(DownloadPolicy.configuration(forBytes: 99_999_999, allowsCellular: false).allowsCellularAccess)
    }

    /// The key is the one in the Settings bundle, whose switch is off to begin with.
    func testTheSettingsBundleSwitch() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Tsunami/Settings.bundle/Root.plist")
        let plist = try XCTUnwrap(NSDictionary(contentsOf: root))
        let rows = try XCTUnwrap(plist["PreferenceSpecifiers"] as? [[String: Any]])
        let row = try XCTUnwrap(rows.first { $0["Key"] as? String == DownloadPolicy.cellularKey })
        XCTAssertEqual(row["Type"] as? String, "PSToggleSwitchSpecifier")
        XCTAssertEqual(row["Title"] as? String, "Download over mobile data")
        XCTAssertEqual(row["DefaultValue"] as? Bool, false)
    }

    func testWhatARowSays() {
        XCTAssertEqual(DownloadPolicy.waitingText(allowsCellular: false), "Waiting for Wi-Fi")
        XCTAssertEqual(DownloadPolicy.waitingText(allowsCellular: true), "Waiting for network")
    }

    /// A download that loses its network part-way waits to go on; other failures are still errors.
    func testLosingTheNetworkIsNotAnError() {
        for code in [NSURLErrorNotConnectedToInternet, NSURLErrorDataNotAllowed, NSURLErrorNetworkConnectionLost, NSURLErrorInternationalRoamingOff] {
            XCTAssertTrue(DownloadPolicy.isLostNetwork(NSError(domain: NSURLErrorDomain, code: code)), "\(code)")
        }
        XCTAssertFalse(DownloadPolicy.isLostNetwork(NSError(domain: NSURLErrorDomain, code: NSURLErrorTimedOut)))
        XCTAssertFalse(DownloadPolicy.isLostNetwork(NSError(domain: NSURLErrorDomain, code: NSURLErrorBadServerResponse)))
        XCTAssertFalse(DownloadPolicy.isLostNetwork(NSError(domain: NSCocoaErrorDomain, code: NSURLErrorNotConnectedToInternet)))
    }
}
