import Foundation
import Network

/// The way out for a page, and for the page reader: a small proxy inside the app that looks at
/// where a request is really going before it lets it go.
///
/// A rule list sees only the text of an address. A public name can point at this phone or at the
/// network it is on, and a redirect can lead there. Here the name is looked up, every address it
/// has is checked, and the connection is made to the address that was checked, so nothing can
/// change between the two. Each hop of a redirect is a new request, and is checked the same way.
///
/// - It listens on the phone's own loopback only, and each page gets its own user name and
///   password for it: another app that finds the port gets a 407.
/// - It speaks CONNECT (https, wss, and what WebKit sends for http) and plain absolute-form http,
///   one request to a connection.
/// - Few connections, small buffers, an idle timeout, and a page's connections end with the page.
/// - If it cannot start, nothing runs: callers fail closed.
final class FilteringProxy: @unchecked Sendable {
    static let shared = FilteringProxy()

    /// Where names lead and which addresses may be reached. Replaceable, for tests.
    struct Policy: @unchecked Sendable {
        /// Numeric addresses of a name, or nil when it has none.
        var resolve: @Sendable (String) -> [String]?
        var allows: @Sendable (String) -> Bool
        /// Where a checked address is connected to: itself, except in tests.
        var route: @Sendable (String) -> String = { $0 }
        static let standard = Policy(resolve: { FilteringProxy.lookup($0) }, allows: { !ArtifactGuard.isPrivate(host: $0) && !ArtifactGuard.isOnOwnNetwork($0) })
    }

    struct Limits {
        /// Across all pages, and for one page: a model of 5 GB is loaded, and a page's work is not worth the phone's.
        var connections = 48
        var perPage = 24
        var head = 16 * 1024
        var chunk = 16 * 1024
        var idle: TimeInterval = 90
        var connecting: TimeInterval = 15
        /// One address of a name is given this long to answer.
        var perAddress: TimeInterval = 5
    }

    /// One page's right to use the proxy.
    final class Session: @unchecked Sendable {
        let user = "p" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12)
        let password = (0..<4).map { _ in String(UInt64.random(in: 0...UInt64.max), radix: 36) }.joined()
        fileprivate var relays = Set<ObjectIdentifier>()
        fileprivate var ended = false
    }

    /// How the listener keeps to this phone. The simulator showed that not every way works there.
    enum Listen: String, CaseIterable { case endpoint, localOnly, plain }
    let listen: Listen

    var policy = Policy.standard
    var limits = Limits()

    private let queue = DispatchQueue(label: "tsunami.proxy")
    private var listener: NWListener?
    private(set) var port: UInt16 = 0
    private var sessions: [String: Session] = [:]
    private var relays: [ObjectIdentifier: Relay] = [:]
    private var timer: DispatchSourceTimer?

    init(listen: Listen = .endpoint) { self.listen = listen }

    /// Simulator only: what the proxy decided, in a file the host can read.
    func note(_ text: String) {
        #if DEBUG
        let line = "\(Date().timeIntervalSince1970) \(text)\n"
        if let handle = FileHandle(forWritingAtPath: "/tmp/tsunami-proxy.log") ?? { FileManager.default.createFile(atPath: "/tmp/tsunami-proxy.log", contents: nil); return FileHandle(forWritingAtPath: "/tmp/tsunami-proxy.log") }() {
            handle.seekToEndOfFile(); handle.write(Data(line.utf8)); try? handle.close()
        }
        #endif
    }

    /// Has it listened at all yet?
    var wasStarted: Bool { queue.sync { lastPort != 0 } }

    /// The number of connections open now.
    var openConnections: Int { queue.sync { relays.count } }

    // MARK: Starting and sessions

    /// Told when the listener had to be made again on another port: open pages need the new address.
    static let moved = Notification.Name("FilteringProxyMoved")

    private var starting: Task<Bool, Never>?
    private var verifying: Task<Bool, Never>?
    private var lastPort: UInt16 = 0
    /// How many listeners have been started (tests).
    private(set) var listenersMade = 0

    /// Listening, or false when it could not: see `verify`.
    func start() async -> Bool { await verify() }

    /// Up and answering. iOS takes the listening socket of a suspended app and often tells no one, so
    /// every use asks the listener itself: a connection to its own port. Where there is no answer it
    /// is made again, on the same port if that is free, and open pages are told of a new one.
    func verify() async -> Bool {
        // The whole check-and-start is one at a time: callers that come while one runs wait for its answer. (Checked
        // apart, a late caller found the listener a first one had just made "not answering yet", took it away and made another.)
        let task: Task<Bool, Never> = queue.sync {
            if let verifying { return verifying }
            let made = Task { () -> Bool in
                let result = await self.verifyNow()
                self.queue.sync { self.verifying = nil }
                return result
            }
            verifying = made
            return made
        }
        return await task.value
    }

    private func verifyNow() async -> Bool {
        if await isAlive() { return true }
        let before = lastPort
        queue.sync { listener?.cancel(); listener = nil; port = 0 }
        guard await startOnce() else { return false }
        if lastPort != before, before != 0 { NotificationCenter.default.post(name: Self.moved, object: self) }
        return true
    }

    /// Does the listener answer a connection?
    private func isAlive() async -> Bool {
        let value = queue.sync { listener != nil ? port : 0 }
        guard value != 0, let endpoint = NWEndpoint.Port(rawValue: value) else { return false }
        let probe = NWConnection(host: "127.0.0.1", port: endpoint, using: .tcp)
        return await withCheckedContinuation { continuation in
            let answered = ManagedAtomicFlag()
            probe.stateUpdateHandler = { state in
                switch state {
                case .ready: if answered.first() { probe.cancel(); continuation.resume(returning: true) }
                case .failed, .waiting, .cancelled: if answered.first() { probe.cancel(); continuation.resume(returning: false) }
                default: break
                }
            }
            probe.start(queue: queue)
            queue.asyncAfter(deadline: .now() + 1.5) { if answered.first() { probe.cancel(); continuation.resume(returning: false) } }
        }
    }

    /// One start at a time: callers that come together wait for the same one.
    private func startOnce() async -> Bool {
        let task: Task<Bool, Never> = queue.sync {
            if let starting { return starting }
            let made = Task { await self.makeListener() }
            starting = made
            return made
        }
        let result = await task.value
        queue.sync { starting = nil }
        return result
    }

    private func makeListener() async -> Bool {
        // The old port first, so that open pages keep their address; any other where it is not free.
        for wanted in (lastPort != 0 ? [lastPort, 0] : [0]) as [UInt16] {
            if await listen(on: wanted) { return true }
        }
        return false
    }

    private func listen(on wanted: UInt16) async -> Bool {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        switch listen {
        case .endpoint: parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: wanted != 0 ? NWEndpoint.Port(rawValue: wanted)! : .any)
        case .localOnly: parameters.acceptLocalOnly = true
        case .plain: break
        }
        guard let made = try? NWListener(using: parameters) else { return false }
        queue.sync { listenersMade += 1 }
        made.newConnectionHandler = { [weak self] connection in self?.accept(connection) }
        let ready: Bool = await withCheckedContinuation { continuation in
            let answered = ManagedAtomicFlag()
            made.stateUpdateHandler = { [weak self, weak made] state in
                switch state {
                case .ready: if answered.first() { continuation.resume(returning: true) }
                case .failed, .cancelled:
                    // After the start too: a listener that fails or is cancelled is gone.
                    if answered.first() { continuation.resume(returning: false) }
                    self?.queue.async { if let self, let made, self.listener === made { self.listener = nil; self.port = 0 } }
                default: break
                }
            }
            made.start(queue: queue)
            // Not up in a few seconds: not up.
            queue.asyncAfter(deadline: .now() + 5) { if answered.first() { continuation.resume(returning: false) } }
        }
        guard ready, let value = made.port?.rawValue else { note("listener did not start"); made.cancel(); return false }
        note("listening on \(value)")
        queue.sync {
            listener = made
            port = value
            lastPort = value
            if timer == nil {
                let tick = DispatchSource.makeTimerSource(queue: queue)
                tick.schedule(deadline: .now() + 15, repeating: 15)
                tick.setEventHandler { [weak self] in self?.sweep() }
                tick.resume()
                timer = tick
            }
        }
        return true
    }

    /// Tests: the listener is taken away, as iOS does to a suspended app.
    func dropListenerForTest() { queue.sync { listener?.cancel(); listener = nil } }

    /// A page's own way in, or nil when the proxy is not up.
    func open() async -> Session? {
        guard await verify() else { return nil }
        let session = Session()
        queue.sync { sessions[session.user] = session }
        return session
    }

    /// The page is over: its connections go with it.
    func end(_ session: Session) {
        queue.async {
            session.ended = true
            self.sessions[session.user] = nil
            for id in session.relays { self.relays[id]?.close() }
        }
    }

    /// For a web view's data store or a URL session.
    func configuration(for session: Session) -> ProxyConfiguration? {
        guard port != 0, let endpoint = NWEndpoint.Port(rawValue: port) else { return nil }
        let proxy = ProxyConfiguration(httpCONNECTProxy: .hostPort(host: "127.0.0.1", port: endpoint))
        proxy.applyCredential(username: session.user, password: session.password)
        return proxy
    }

    // MARK: Connections

    private func accept(_ connection: NWConnection) {
        note("accepted \(connection.endpoint)")
        let relay = Relay(proxy: self, client: connection)
        relays[ObjectIdentifier(relay)] = relay
        if relays.count > limits.connections { relay.refuse("503 Service Unavailable"); return }
        relay.start()
    }

    fileprivate func forget(_ relay: Relay) {
        relays[ObjectIdentifier(relay)] = nil
        relay.session?.relays.remove(ObjectIdentifier(relay))
    }

    private func sweep() {
        let now = Date()
        for relay in relays.values where now.timeIntervalSince(relay.lastActive) > (relay.ready ? limits.idle : limits.connecting) { relay.close() }
    }

    fileprivate func session(for header: String?) -> Session? {
        guard let header, header.lowercased().hasPrefix("basic "),
              let data = Data(base64Encoded: String(header.dropFirst(6)).trimmingCharacters(in: .whitespaces)),
              let text = String(data: data, encoding: .utf8), let colon = text.firstIndex(of: ":") else { return nil }
        let user = String(text[..<colon]), password = String(text[text.index(after: colon)...])
        guard let session = sessions[user], !session.ended else { return nil }
        // The same time for every wrong password of the right length.
        let given = Array(password.utf8), word = Array(session.password.utf8)
        guard given.count == word.count, zip(given, word).reduce(0, { $0 | ($1.0 ^ $1.1) }) == 0 else { return nil }
        return session
    }

    /// The addresses of a name, numerically (also when it already is one).
    static func lookup(_ name: String) -> [String]? {
        // A number in any of its spellings (127.1, 0177.0.0.1, 0x7f000001, 2130706433) is its address, not a name to look up.
        var number = in_addr()
        if inet_aton(name, &number) != 0 {
            var buffer = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
            return inet_ntop(AF_INET, &number, &buffer, socklen_t(buffer.count)).map { _ in [String(cString: buffer)] }
        }
        var hints = addrinfo(ai_flags: AI_ADDRCONFIG, ai_family: AF_UNSPEC, ai_socktype: SOCK_STREAM, ai_protocol: 0, ai_addrlen: 0, ai_canonname: nil, ai_addr: nil, ai_next: nil)
        var found: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(name, nil, &hints, &found) == 0, let first = found else { return nil }
        defer { freeaddrinfo(found) }
        var result: [String] = []
        var next: UnsafeMutablePointer<addrinfo>? = first
        while let info = next {
            var buffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(info.pointee.ai_addr, info.pointee.ai_addrlen, &buffer, socklen_t(buffer.count), nil, 0, NI_NUMERICHOST) == 0 {
                let text = String(cString: buffer)
                if !result.contains(text) { result.append(text) }
            }
            next = info.pointee.ai_next
        }
        return result.isEmpty ? nil : result
    }

    // MARK: One connection

    fileprivate final class Relay {
        unowned let proxy: FilteringProxy
        let client: NWConnection
        var upstream: NWConnection?
        /// The way on is open (the head was read and the address answered).
        var ready = false
        var session: Session?
        var lastActive = Date()
        private var head = Data()
        private var closed = false

        init(proxy: FilteringProxy, client: NWConnection) {
            self.proxy = proxy
            self.client = client
        }

        func start() {
            client.stateUpdateHandler = { [weak self] state in
                if case .failed = state { self?.close() }
                if case .cancelled = state { self?.close() }
            }
            started = true
            client.start(queue: proxy.queue)
            readHead()
        }

        private var started = false
        var target = "?"

        func refuse(_ status: String, extra: String = "") {
            proxy.note("refuse \(status) \(target)")
            if !started { started = true; client.start(queue: proxy.queue) }
            let body = "HTTP/1.1 \(status)\r\n\(extra)Content-Length: 0\r\nConnection: close\r\n\r\n"
            client.send(content: Data(body.utf8), completion: .contentProcessed { [weak self] _ in self?.close() })
        }

        func close() {
            guard !closed else { return }
            closed = true
            client.cancel()
            upstream?.cancel()
            proxy.forget(self)
        }

        private func readHead() {
            client.receive(minimumIncompleteLength: 1, maximumLength: proxy.limits.chunk) { [weak self] data, _, complete, error in
                guard let self, !self.closed else { return }
                if let data { self.head.append(data); self.lastActive = Date() }
                if let range = self.head.range(of: Data("\r\n\r\n".utf8)) {
                    let text = String(decoding: self.head[..<range.lowerBound], as: UTF8.self)
                    let rest = Data(self.head[range.upperBound...])
                    self.handle(text, rest: rest)
                } else if self.head.count > self.proxy.limits.head {
                    self.refuse("431 Request Header Fields Too Large")
                } else if complete || error != nil {
                    self.close()
                } else {
                    self.readHead()
                }
            }
        }

        private func handle(_ text: String, rest: Data) {
            var lines = text.components(separatedBy: "\r\n")
            let request = lines.removeFirst().split(separator: " ", omittingEmptySubsequences: true).map(String.init)
            guard request.count == 3 else { return refuse("400 Bad Request") }
            var headers: [(String, String)] = []
            for line in lines {
                guard let colon = line.firstIndex(of: ":") else { return refuse("400 Bad Request") }
                headers.append((String(line[..<colon]).trimmingCharacters(in: .whitespaces), String(line[line.index(after: colon)...]).trimmingCharacters(in: .whitespaces)))
            }
            let auth = headers.first { $0.0.lowercased() == "proxy-authorization" }?.1
            guard let session = proxy.session(for: auth) else { return refuse("407 Proxy Authentication Required", extra: "Proxy-Authenticate: Basic realm=\"page\"\r\n") }
            guard session.relays.count < proxy.limits.perPage else { return refuse("503 Service Unavailable") }
            self.session = session
            session.relays.insert(ObjectIdentifier(self))

            let host: String, port: UInt16, connect: Bool
            var forward: Data?
            if request[0].uppercased() == "CONNECT" {
                guard let target = Self.authority(request[1]) else { return refuse("400 Bad Request") }
                (host, port, connect) = (target.host, target.port, true)
            } else {
                // The address as it was written: decoded, a path could carry lines of its own into the request.
                let raw = request[1]
                guard raw.lowercased().hasPrefix("http://") else { return refuse("400 Bad Request") }
                let tail = raw.dropFirst(7)
                let end = tail.firstIndex(where: { $0 == "/" || $0 == "?" }) ?? tail.endIndex
                let authority = String(tail[..<end])
                guard !authority.contains("@"), !authority.isEmpty else { return refuse("400 Bad Request") }
                let target = Self.plainAuthority(authority)
                guard let target else { return refuse("400 Bad Request") }
                (host, port, connect) = (target.host, target.port, false)
                var path = String(tail[end...])
                if path.isEmpty { path = "/" } else if path.hasPrefix("?") { path = "/" + path }
                guard !path.contains(where: { $0.isNewline || $0 == "\0" }) else { return refuse("400 Bad Request") }
                var out = "\(request[0]) \(path) \(request[2])\r\n"
                for (key, value) in headers where !["proxy-authorization", "proxy-connection", "connection", "keep-alive"].contains(key.lowercased()) { out += "\(key): \(value)\r\n" }
                out += "Connection: close\r\n\r\n"
                forward = Data(out.utf8) + rest
            }
            guard port > 0 else { return refuse("400 Bad Request") }
            target = "\(request[0]) \(host):\(port)"
            let policy = proxy.policy
            DispatchQueue.global(qos: .utility).async { [weak self] in
                let addresses = policy.resolve(host)
                self?.proxy.queue.async {
                    guard let self, !self.closed else { return }
                    // Every address the name has must be allowed: a name with one private address is refused.
                    guard let addresses, !addresses.isEmpty, addresses.allSatisfy(policy.allows) else { return self.refuse("403 Forbidden") }
                    self.connect(to: addresses, port: port, announce: connect, first: forward ?? rest)
                }
            }
        }

        private func connect(to addresses: [String], port: UInt16, announce: Bool, first: Data) {
            guard let checked = addresses.first, case let address = proxy.policy.route(checked), let endpoint = NWEndpoint.Port(rawValue: port) else { return refuse("502 Bad Gateway") }
            // The address that was checked, not the name.
            let host: NWEndpoint.Host = address.contains(":") ? .ipv6(IPv6Address(address.split(separator: "%").first.map(String.init) ?? address) ?? .any) : .ipv4(IPv4Address(address) ?? .any)
            let connection = NWConnection(host: host, port: endpoint, using: .tcp)
            upstream = connection
            var settled = false
            // A way that does not answer, or is refused (that often shows as .waiting), is given up on: the next
            // address of the name, each already checked, or a 502.
            let giveUp = { [weak self, weak connection] in
                guard let self, let connection, !settled, !self.closed else { return }
                settled = true
                connection.cancel()
                if addresses.count > 1 { self.connect(to: Array(addresses.dropFirst()), port: port, announce: announce, first: first) } else { self.refuse("502 Bad Gateway") }
            }
            connection.stateUpdateHandler = { [weak self, weak connection] state in
                guard let self, let connection, !self.closed else { return }
                switch state {
                case .ready:
                    guard !settled else { return }
                    settled = true
                    self.ready = true
                    self.proxy.note("connected \(self.target) via \(address)")
                    self.lastActive = Date()
                    if announce {
                        self.client.send(content: Data("HTTP/1.1 200 Connection Established\r\n\r\n".utf8), completion: .contentProcessed { [weak self] error in
                            guard let self, error == nil else { return self?.close() ?? () }
                            self.pump(from: self.client, to: connection)
                            self.pump(from: connection, to: self.client)
                            if !first.isEmpty { connection.send(content: first, completion: .contentProcessed { _ in }) }
                        })
                    } else {
                        connection.send(content: first, completion: .contentProcessed { [weak self] error in
                            guard let self, error == nil else { return self?.close() ?? () }
                            self.pump(from: self.client, to: connection)
                            self.pump(from: connection, to: self.client)
                        })
                    }
                case .waiting, .failed:
                    // Open and then lost: the connection is over. Not open yet: this address is given up on.
                    if self.ready { self.close() } else { giveUp() }
                case .cancelled:
                    if self.ready { self.close() }
                default: break
                }
            }
            connection.start(queue: proxy.queue)
            proxy.queue.asyncAfter(deadline: .now() + proxy.limits.perAddress) { giveUp() }
        }

        /// One direction, one chunk at a time: the next is read when the last was sent.
        private func pump(from: NWConnection, to: NWConnection) {
            from.receive(minimumIncompleteLength: 1, maximumLength: proxy.limits.chunk) { [weak self] data, _, complete, error in
                guard let self, !self.closed else { return }
                self.lastActive = Date()
                if let data, !data.isEmpty {
                    to.send(content: data, completion: .contentProcessed { [weak self] sent in
                        if sent != nil { self?.close() } else if !complete, error == nil { self?.pump(from: from, to: to) } else { self?.close() }
                    })
                } else if complete || error != nil {
                    self.close()
                } else {
                    self.pump(from: from, to: to)
                }
            }
        }

        /// The authority of an http address: the port is 80 where it is not given.
        static func plainAuthority(_ text: String) -> (host: String, port: UInt16)? {
            if text.hasPrefix("[") {
                if text.hasSuffix("]") { return (String(text.dropFirst().dropLast()), 80) }
                return authority(text)
            }
            return text.contains(":") ? authority(text) : (text, 80)
        }

        /// `host:port` or `[v6]:port`.
        static func authority(_ text: String) -> (host: String, port: UInt16)? {
            if text.hasPrefix("[") {
                guard let end = text.firstIndex(of: "]"), text[text.index(after: end)...].hasPrefix(":"),
                      let port = UInt16(text[text.index(end, offsetBy: 2)...]) else { return nil }
                return (String(text[text.index(after: text.startIndex)..<end]), port)
            }
            guard let colon = text.lastIndex(of: ":"), let port = UInt16(text[text.index(after: colon)...]) else { return nil }
            return (String(text[..<colon]), port)
        }
    }
}

/// True once, for the first caller.
private final class ManagedAtomicFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var taken = false
    func first() -> Bool { lock.lock(); defer { lock.unlock() }; if taken { return false }; taken = true; return true }
}
