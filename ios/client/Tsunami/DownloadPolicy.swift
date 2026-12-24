import Foundation

/// Where a download may go: large files wait for Wi-Fi unless the person allows mobile data
/// (the switch "Download over mobile data" in the app's page in the iOS Settings app, off by default).
enum DownloadPolicy {
    /// The Settings bundle's key for the switch.
    static let cellularKey = "tsunami_cellular_downloads"
    /// Files smaller than this go over any network: a drafter's config or the like is not what a data plan is for.
    static let largeBytes: Int64 = 100_000_000

    static func allowsCellular(_ defaults: UserDefaults = .standard) -> Bool { defaults.bool(forKey: cellularKey) }

    /// Large files (everything the app downloads as a model, drafter or projector) go over Wi-Fi only,
    /// and wait for it rather than fail. Personal hotspots count as mobile data.
    static func configuration(forBytes bytes: Int64, allowsCellular: Bool) -> URLSessionConfiguration {
        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = true
        config.httpMaximumConnectionsPerHost = 4
        let open = allowsCellular || bytes < largeBytes
        config.allowsCellularAccess = open
        config.allowsExpensiveNetworkAccess = open
        return config
    }

    /// What a row says while its download has not started for want of a network.
    static func waitingText(allowsCellular: Bool) -> String { allowsCellular ? "Waiting for network" : "Waiting for Wi-Fi" }

    /// A download that was under way lost its network: it waits for one, it did not fail.
    static func isLostNetwork(_ error: NSError) -> Bool {
        error.domain == NSURLErrorDomain && [NSURLErrorNotConnectedToInternet, NSURLErrorDataNotAllowed,
                                             NSURLErrorNetworkConnectionLost, NSURLErrorInternationalRoamingOff].contains(error.code)
    }
}
