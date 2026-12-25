import Foundation
import Network

/// Whether the network the phone is on costs nothing by the megabyte: Wi-Fi that is not a hotspot, and not in Low Data Mode.
final class NetworkCost: @unchecked Sendable {
    static let shared = NetworkCost()
    private let monitor = NWPathMonitor()
    var isFree: Bool { monitor.currentPath.status == .satisfied && !monitor.currentPath.isExpensive && !monitor.currentPath.isConstrained }
    private init() { monitor.start(queue: DispatchQueue(label: "network-cost")) }
}
