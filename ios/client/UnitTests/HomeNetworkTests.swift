import XCTest
@testable import TsunamiCore

/// Which addresses count as this phone or the network it is on, for the page reader.
final class HomeNetworkTests: XCTestCase {
    private func isHome(_ address: String) -> Bool {
        var four = in_addr(), six = in6_addr()
        if inet_pton(AF_INET, address, &four) == 1 { return HomeNetwork.isHome(withUnsafeBytes(of: &four) { Array($0) }) }
        XCTAssertEqual(inet_pton(AF_INET6, address, &six), 1, address)
        return HomeNetwork.isHome(withUnsafeBytes(of: &six) { Array($0) })
    }

    func testThisPhoneAndTheNetworkItIsOn() {
        for address in ["127.0.0.1", "0.0.0.0", "10.1.2.3", "172.16.0.1", "172.31.255.255", "192.168.1.1", "169.254.1.1", "100.64.0.1", "224.0.0.251", "255.255.255.255",
                        "::1", "::", "fe80::1", "fd00::1", "ff02::fb", "::ffff:192.168.1.1", "64:ff9b::7f00:1", "64:ff9b::c0a8:101"] {
            XCTAssertTrue(isHome(address), address)
        }
    }

    /// 64:ff9b:: is how a mobile network without IPv4 writes a public IPv4 address; 198.18 is what some VPN apps answer.
    func testThePublicWeb() {
        for address in ["1.1.1.1", "140.82.114.4", "172.32.0.1", "172.15.0.1", "192.169.0.1", "100.128.0.1", "100.63.0.1", "198.18.0.7",
                        "2606:4700:4700::1111", "64:ff9b::8c52:7204", "::ffff:1.1.1.1"] {
            XCTAssertFalse(isHome(address), address)
        }
    }

    func testNames() async throws {
        let home = await HomeNetwork.has(URL(string: "https://localtest.me/")!)
        XCTAssertTrue(home, "a public name for 127.0.0.1")
        let web = await HomeNetwork.has(URL(string: "https://example.com/")!)
        XCTAssertFalse(web)
    }
}
