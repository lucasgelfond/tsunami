import Foundation

/// Whether a public name leads to this phone or the network it is on. Asked before each address
/// a page is opened at, redirects too. The name is looked up again by the web view, so one that
/// changes in between still gets through.
enum HomeNetwork {
    static func has(_ url: URL) async -> Bool {
        guard let host = url.host(percentEncoded: false) else { return true }
        return await Task.detached { addresses(of: host).contains(where: isHome) }.value
    }

    /// A name with no address leads nowhere; the web view says so in its own words.
    private static func addresses(of name: String) -> [[UInt8]] {
        var hints = addrinfo(), found: UnsafeMutablePointer<addrinfo>?
        hints.ai_socktype = SOCK_STREAM
        guard getaddrinfo(name, nil, &hints, &found) == 0 else { return [] }
        defer { freeaddrinfo(found) }
        return sequence(first: found, next: { $0?.pointee.ai_next }).compactMap { $0.flatMap { bytes($0.pointee.ai_addr) } }
    }

    private static func bytes(_ address: UnsafeMutablePointer<sockaddr>?) -> [UInt8]? {
        guard let address else { return nil }
        switch Int32(address.pointee.sa_family) {
        case AF_INET: return address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin_addr) { Array($0) } }
        case AF_INET6: return address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin6_addr) { Array($0) } }
        default: return nil
        }
    }

    /// 4 bytes or 16, as they travel.
    static func isHome(_ a: [UInt8]) -> Bool {
        if a.count == 4 {
            switch (a[0], a[1]) {
            case (0, _), (10, _), (127, _), (224..., _), (169, 254), (192, 168), (172, 16...31), (100, 64...127): return true
            // Not 198.18.0.0/15: some VPN apps answer every name with an address from it.
            default: return a[0] == 192 && a[1] == 0 && a[2] == 0
            }
        }
        guard a.count == 16 else { return true }
        // An IPv4 address inside: written as IPv6, or through a mobile network's translator (64:ff9b::/96).
        if a[0..<10].allSatisfy({ $0 == 0 }), a[10] == 0xFF, a[11] == 0xFF { return isHome(Array(a[12...])) }
        if a[0..<12].elementsEqual([0, 0x64, 0xFF, 0x9B, 0, 0, 0, 0, 0, 0, 0, 0]) { return isHome(Array(a[12...])) }
        // Public addresses are 2000::/3; the rest is this phone, this network or no one.
        if a[0] & 0xE0 != 0x20 { return true }
        // At home every device can have a public one: those that begin like one of this phone's own.
        return ownNetworks().contains { $0.elementsEqual(a[0..<8]) }
    }

    private static func ownNetworks() -> [[UInt8]] {
        var first: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&first) == 0 else { return [] }
        defer { freeifaddrs(first) }
        return sequence(first: first, next: { $0?.pointee.ifa_next }).compactMap { $0.flatMap { bytes($0.pointee.ifa_addr) } }
            .filter { $0.count == 16 && $0[0] & 0xE0 == 0x20 }.map { Array($0[0..<8]) }
    }
}
