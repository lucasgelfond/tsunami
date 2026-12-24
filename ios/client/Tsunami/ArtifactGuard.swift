import Foundation

/// Where a page may and may not reach. Pure Foundation, so the UI tests can compile it too.
enum ArtifactGuard {
    /// The page's own address: a name that cannot be looked up, so nothing is reachable at it.
    static let origin = URL(string: "https://page.tsunami.invalid/")!

    /// Whether a web address points at this phone, or a network that is not the public one.
    static func isPrivate(host raw: String) -> Bool {
        var host = raw.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "."))
        if host.hasPrefix("["), host.hasSuffix("]") { host = String(host.dropFirst().dropLast()) }
        if host.isEmpty { return true }
        if host.contains(":") { return isPrivate(v6: host) }
        // Any spelling of a number: 127.1, 2130706433, 0x7f000001, 0177.0.0.1.
        var address = in_addr()
        if inet_aton(host, &address) != 0 {
            let value = UInt32(bigEndian: address.s_addr)
            return isPrivate(v4: value)
        }
        if !host.contains(".") { return true }
        for suffix in ["localhost", "local", "internal", "lan", "home", "home.arpa", "corp", "intranet", "private"] where host == suffix || host.hasSuffix("." + suffix) { return true }
        return false
    }

    /// One rule for what is home, shared with the page reader: HomeNetwork.isHome. IPv4, mapped and NAT64 addresses
    /// are judged by the address inside; 198.18.0.0/15 is not refused (some VPN apps answer every name from it).
    private static func isPrivate(v4 value: UInt32) -> Bool {
        HomeNetwork.isHome([UInt8(value >> 24), UInt8((value >> 16) & 0xFF), UInt8((value >> 8) & 0xFF), UInt8(value & 0xFF)])
    }

    private static func isPrivate(v6 host: String) -> Bool {
        var address = in6_addr()
        let clean = host.split(separator: "%").first.map(String.init) ?? host
        guard inet_pton(AF_INET6, clean, &address) == 1 else { return true }
        let bytes = withUnsafeBytes(of: &address) { Array($0) }
        if HomeNetwork.isHome(bytes) { return true }
        // Inside 2000::/3 and still not for a page: 6to4 carries an IPv4 address, Teredo is a tunnel, 2001:db8::/32 is for documents.
        if bytes[0] == 0x20, bytes[1] == 0x02 { return true }
        if bytes[0] == 0x20, bytes[1] == 0x01, bytes[2] == 0, bytes[3] == 0 { return true }
        if bytes[0] == 0x20, bytes[1] == 0x01, bytes[2] == 0x0D, bytes[3] == 0xB8 { return true }
        return false
    }

    /// The networks this phone is on: each address of each interface with its mask, as bytes. An address on
    /// one of them is a neighbour (or the phone itself), whatever it looks like: a home router can hand out
    /// public IPv6 addresses to the devices on it.
    static func ownNetworks() -> [(address: [UInt8], prefix: Int)] {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0, let first = list else { return [] }
        defer { freeifaddrs(list) }
        var result: [(address: [UInt8], prefix: Int)] = []
        var next: UnsafeMutablePointer<ifaddrs>? = first
        while let entry = next {
            defer { next = entry.pointee.ifa_next }
            guard entry.pointee.ifa_flags & UInt32(IFF_UP) != 0, let addr = entry.pointee.ifa_addr, let mask = entry.pointee.ifa_netmask else { continue }
            switch Int32(addr.pointee.sa_family) {
            case AF_INET:
                let a = addr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin_addr) { Array($0) } }
                let m = mask.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin_addr) { Array($0) } }
                result.append((a, m.reduce(0) { $0 + $1.nonzeroBitCount }))
            case AF_INET6:
                let a = addr.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin6_addr) { Array($0) } }
                let m = mask.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin6_addr) { Array($0) } }
                result.append((a, m.reduce(0) { $0 + $1.nonzeroBitCount }))
            default: continue
            }
        }
        return result
    }

    /// Is this numeric address in one of the phone's own networks?
    static func isOnOwnNetwork(_ address: String, networks: [(address: [UInt8], prefix: Int)] = ownNetworks()) -> Bool {
        var bytes: [UInt8]
        var v4 = in_addr(), v6 = in6_addr()
        if inet_pton(AF_INET, address, &v4) == 1 { bytes = withUnsafeBytes(of: v4) { Array($0) } }
        else if inet_pton(AF_INET6, address, &v6) == 1 { bytes = withUnsafeBytes(of: v6) { Array($0) } }
        else { return false }
        // 198.18.0.0/15 is where some VPN apps put every answer: a tunnel with an address there is not a neighbour.
        if bytes.count == 4, bytes[0] == 198, bytes[1] == 18 || bytes[1] == 19 { return false }
        for network in networks where network.address.count == bytes.count {
            var left = network.prefix
            var same = true
            for index in 0..<bytes.count where left > 0 {
                let bits = min(left, 8)
                let mask = UInt8(truncatingIfNeeded: 0xFF << (8 - bits))
                if bytes[index] & mask != network.address[index] & mask { same = false; break }
                left -= bits
            }
            // A /0 or an empty mask would match everything: it is no network.
            if same, network.prefix > 0 { return true }
        }
        return false
    }

    /// May a page's request to this address go out? Public web addresses and the page's own
    /// document, data and blob URLs.
    static func allows(_ url: URL?) -> Bool {
        guard let url, let scheme = url.scheme?.lowercased() else { return false }
        switch scheme {
        case "about", "data", "blob": return true
        case "http", "https", "ws", "wss":
            guard let host = url.host, !host.isEmpty else { return false }
            return !isPrivate(host: host)
        default: return false
        }
    }

    /// A Safari content rule list that stops requests to this phone and the local network, in
    /// every form of address a rule can see. Redirects are matched again by the same rules.
    static let ruleListJSON: String = {
        var filters = ["^file:", "^ftp:", "^[a-z]+://\\[", "^[a-z]+://[^/]*@\\["]
        // Address forms of a number: decimal, hex, octal and short ones, by the first part.
        for lead in ["[0-9]+[:/]", "[0-9]+$", "0x", "0[0-9]", "127\\.", "10\\.", "192\\.168\\.", "169\\.254\\.", "172\\.1[6-9]\\.", "172\\.2[0-9]\\.", "172\\.3[01]\\.",
                     "100\\.6[4-9]\\.", "100\\.[7-9][0-9]\\.", "100\\.1[01][0-9]\\.", "100\\.12[0-7]\\.", "0\\.", "22[4-9]\\.", "2[3-5][0-9]\\.",
                     "[0-9]+\\.[0-9]+[:/]", "[0-9]+\\.[0-9]+$", "[0-9]+\\.[0-9]+\\.[0-9]+[:/]", "[0-9]+\\.[0-9]+\\.[0-9]+$",
                     "localhost", "[a-z0-9.-]*\\.localhost", "[a-z0-9.-]*\\.local[:/]", "[a-z0-9.-]*\\.local$", "[a-z0-9.-]*\\.internal[:/]", "[a-z0-9.-]*\\.internal$",
                     "[a-z0-9.-]*\\.lan[:/]", "[a-z0-9.-]*\\.lan$", "[a-z0-9.-]*\\.home\\.arpa", "[a-z0-9-]+[:/]", "[a-z0-9-]+$"] {
            filters.append("^[a-z]+://" + lead)
            filters.append("^[a-z]+://[^/]*@" + lead)
        }
        let rules = filters.map { ["trigger": ["url-filter": $0], "action": ["type": "block"]] as [String: Any] }
        let data = (try? JSONSerialization.data(withJSONObject: rules)) ?? Data("[]".utf8)
        return String(decoding: data, as: UTF8.self)
    }()
}
