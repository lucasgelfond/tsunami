import XCTest
@testable import TsunamiCore

final class ArtifactGuardTests: XCTestCase {
    func testPrivateAndLocalAddressesAreRefused() {
        let refused = [
            "127.0.0.1", "127.1", "localhost", "LOCALHOST", "foo.localhost", "[::1]", "::1", "0.0.0.0", "2130706433", "0x7f000001", "0177.0.0.1",
            "10.1.2.3", "172.16.0.1", "172.31.255.255", "192.168.0.1", "169.254.1.1", "100.64.0.1", "router", "printer.local", "nas.lan",
            "intranet.internal", "fe80::1", "fd00::1", "::ffff:127.0.0.1", "::ffff:192.168.1.1", "[fc00::1]", "224.0.0.1", "", "foo.",
        ]
        for host in refused { XCTAssertTrue(ArtifactGuard.isPrivate(host: host), host) }
    }

    func testPublicAddressesPass() {
        // 198.18.0.0/15: some VPN apps answer every name with an address from it, and then no page would load.
        XCTAssertFalse(ArtifactGuard.isPrivate(host: "198.18.0.1"))
        XCTAssertFalse(ArtifactGuard.isPrivate(host: "198.19.255.1"))
        for host in ["example.com", "cdn.jsdelivr.net", "unpkg.com", "8.8.8.8", "172.32.0.1", "172.15.0.1", "100.63.0.1", "1.1.1.1", "2606:4700:4700::1111", "sub.example.co.uk"] {
            XCTAssertFalse(ArtifactGuard.isPrivate(host: host), host)
        }
    }

    func testUrls() {
        let yes = ["https://cdn.jsdelivr.net/npm/x.js", "http://example.com/a", "wss://example.com/s", "data:text/plain,hi", "about:blank", "blob:https://example.com/1"]
        let no = ["http://127.0.0.1:18421/api/model/status", "http://localhost:18421/", "https://192.168.1.5/", "file:///etc/passwd", "ftp://example.com/", "javascript:alert(1)",
                  "http://[::1]:18421/", "http://2130706433:18421/", "ws://10.0.0.1:80/", "tel:123", "http://printer/", "https://intranet.local/x"]
        for url in yes { XCTAssertTrue(ArtifactGuard.allows(URL(string: url)), url) }
        for url in no { XCTAssertFalse(ArtifactGuard.allows(URL(string: url)), url) }
        XCTAssertFalse(ArtifactGuard.allows(nil))
    }

    /// The rule list as WebKit reads it, tried on addresses: every port and every spelling of this
    /// phone is stopped (the engine's port can change from launch to launch), and the public web is not.
    func testRuleListStopsEveryPortAndSpellingAndNothingPublic() throws {
        let rules = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(ArtifactGuard.ruleListJSON.utf8)) as? [[String: Any]])
        let filters = try rules.map { try NSRegularExpression(pattern: try XCTUnwrap(($0["trigger"] as? [String: String])?["url-filter"]), options: [.caseInsensitive]) }
        func blocked(_ url: String) -> Bool {
            filters.contains { $0.firstMatch(in: url, range: NSRange(url.startIndex..., in: url)) != nil }
        }
        let hosts = ["127.0.0.1", "127.1", "localhost", "foo.localhost", "[::1]", "[fe80::1]", "2130706433", "0x7f000001", "0177.0.0.1", "0.0.0.0", "10.0.0.5", "192.168.1.2",
                     "172.16.0.1", "172.31.9.9", "169.254.1.1", "100.64.0.1", "100.127.0.1", "printer", "nas.local", "x.internal", "x.lan"]
        for scheme in ["http", "https", "ws", "wss"] {
            for port in ["", ":1", ":80", ":18421", ":18422", ":65535"] {
                for host in hosts {
                    for user in ["", "user:pw@"] {
                        let url = "\(scheme)://\(user)\(host)\(port)/api/model/status"
                        XCTAssertTrue(blocked(url), "not stopped: \(url)")
                    }
                }
            }
        }
        for url in ["file:///private/var/x", "ftp://example.com/x"] { XCTAssertTrue(blocked(url), url) }
        let fine = ["https://cdn.jsdelivr.net/npm/three@0.160/build/three.min.js", "http://example.com:8080/a", "https://1.1.1.1/", "https://8.8.8.8:443/", "wss://example.com/s",
                    "https://unpkg.com/a@1.2.3/b.js", "https://page.tsunami.invalid/", "https://example.com/?u=http://127.0.0.1:18421/", "https://172.32.0.1/", "https://sub.example.co.uk:8443/x"]
        for url in fine { XCTAssertFalse(blocked(url), "stopped by mistake: \(url)") }
    }

    /// A device on the home network can have a public IPv6 address: what lies in a network of the phone's own is a neighbour.
    func testNeighboursOnOwnNetworksAreRefused() {
        let networks: [(address: [UInt8], prefix: Int)] = [
            ([0x26, 0x06, 0x47, 0x00, 0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, 0, 0, 0, 0x05], 64),
            ([203, 0, 113, 7], 24),
        ]
        XCTAssertTrue(ArtifactGuard.isOnOwnNetwork("2606:4700:1122:3344::99", networks: networks), "a neighbour with a public IPv6 address")
        XCTAssertTrue(ArtifactGuard.isOnOwnNetwork("203.0.113.200", networks: networks), "a neighbour with a public IPv4 address")
        XCTAssertFalse(ArtifactGuard.isOnOwnNetwork("2606:4700:1122:3345::1", networks: networks))
        XCTAssertFalse(ArtifactGuard.isOnOwnNetwork("203.0.114.1", networks: networks))
        XCTAssertFalse(ArtifactGuard.isOnOwnNetwork("8.8.8.8", networks: networks))
        XCTAssertFalse(ArtifactGuard.isOnOwnNetwork("8.8.8.8", networks: [([0, 0, 0, 0], 0)]), "a /0 is no network")
        XCTAssertFalse(ArtifactGuard.isOnOwnNetwork("198.18.5.5", networks: [([198, 18, 0, 1], 15)]), "a VPN's tunnel with fake addresses is not a neighbour")
        // The real ones: every address of every interface of this machine is refused.
        for network in ArtifactGuard.ownNetworks() where network.prefix > 0 {
            var text = [CChar](repeating: 0, count: 64)
            let family = network.address.count == 4 ? AF_INET : AF_INET6
            _ = network.address.withUnsafeBytes { inet_ntop(family, $0.baseAddress, &text, 64) }
            XCTAssertTrue(ArtifactGuard.isOnOwnNetwork(String(cString: text)), String(cString: text))
            XCTAssertFalse(FilteringProxy.Policy.standard.allows(String(cString: text)), String(cString: text))
        }
    }

    func testRuleListIsValidJSON() throws {
        let rules = try JSONSerialization.jsonObject(with: Data(ArtifactGuard.ruleListJSON.utf8)) as? [[String: Any]]
        XCTAssertGreaterThan(rules?.count ?? 0, 40)
        let filters = (rules ?? []).compactMap { ($0["trigger"] as? [String: String])?["url-filter"] }
        XCTAssertTrue(filters.contains { $0.contains("127") })
        XCTAssertTrue(filters.allSatisfy { !$0.contains("|") }, "a content rule cannot alternate")
    }
}
