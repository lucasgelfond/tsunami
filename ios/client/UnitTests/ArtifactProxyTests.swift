import Network
import XCTest
@testable import TsunamiCore

/// The proxy, on the Mac and on the phone: against a stand-in destination on this machine, with
/// the address policy either the real one or one that lets the test's own server through.
final class ArtifactProxyTests: XCTestCase {
    private var proxy: FilteringProxy!
    private var echo: NWListener!
    private var echoPort: UInt16 = 0
    private var served: [String] = []
    private let queue = DispatchQueue(label: "test.server")

    override func setUp() async throws {
        proxy = FilteringProxy()
        let started = await proxy.start()
        XCTAssertTrue(started)
        // A destination that echoes what it is sent, and answers a plain request with its own words.
        let listener = try NWListener(using: .tcp, on: .any)
        listener.newConnectionHandler = { [weak self] connection in
            connection.start(queue: self!.queue)
            func read() {
                connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, done, error in
                    if let data, !data.isEmpty {
                        let text = String(decoding: data, as: UTF8.self)
                        if text.hasPrefix("GET /") || text.hasPrefix("POST /") {
                            self?.served.append(text)
                            connection.send(content: Data("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".utf8), completion: .contentProcessed { _ in connection.cancel() })
                            return
                        }
                        connection.send(content: data, completion: .contentProcessed { _ in })
                    }
                    if !done, error == nil { read() }
                }
            }
            read()
        }
        let ready = expectation(description: "listening")
        listener.stateUpdateHandler = { if case .ready = $0 { ready.fulfill() } }
        listener.start(queue: queue)
        await fulfillment(of: [ready], timeout: 5)
        echo = listener
        echoPort = listener.port!.rawValue
        // Names of the test: 8.8.8.8 stands for a public address and is routed to the echo here.
        proxy.policy = .init(resolve: { name in
            switch name {
            case "public.test": return ["8.8.8.8"]
            case "mixed.test": return ["8.8.8.8", "127.0.0.1"]
            case "ula.test": return ["fd12:3456::1"]
            case "linklocal.test": return ["fe80::1"]
            case "mapped.test": return ["::ffff:10.0.0.1"]
            case "nat64.test": return ["64:ff9b::7f00:1"]
            case "lan.test": return ["192.168.1.20"]
            case "nowhere.test": return nil
            default: return FilteringProxy.lookup(name)
            }
        }, allows: FilteringProxy.Policy.standard.allows, route: { $0 == "8.8.8.8" ? "127.0.0.1" : $0 })
    }

    override func tearDown() { echo?.cancel() }

    private func newSession() async throws -> FilteringProxy.Session {
        let session = await proxy.open()
        return try XCTUnwrap(session)
    }

    /// What the proxy answers to this first request, and the open connection.
    private func ask(_ request: String, wait: Double = 5) async -> (answer: String, connection: NWConnection) {
        let connection = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: proxy.port)!, using: .tcp)
        connection.start(queue: queue)
        connection.send(content: Data(request.utf8), completion: .contentProcessed { _ in })
        return await withCheckedContinuation { continuation in
            let once = NSLock(); var answered = false
            let finish: (String) -> Void = { text in
                once.lock(); defer { once.unlock() }
                if answered { return }
                answered = true
                continuation.resume(returning: (text, connection))
            }
            connection.stateUpdateHandler = { state in if case .failed(let error) = state { finish("FAILED \(error)") } else if case .waiting(let error) = state { finish("WAITING \(error)") } }
            connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, _, error in finish(String(decoding: data ?? Data(), as: UTF8.self) + (error.map { " ERROR \($0)" } ?? "")) }
            queue.asyncAfter(deadline: .now() + wait) { finish("TIMEOUT") }
        }
    }

    private func connectRequest(_ target: String, _ session: FilteringProxy.Session?, user: String? = nil, password: String? = nil) -> String {
        var text = "CONNECT \(target) HTTP/1.1\r\nHost: \(target)\r\n"
        if let session {
            let credentials = "\(user ?? session.user):\(password ?? session.password)"
            text += "Proxy-Authorization: Basic \(Data(credentials.utf8).base64EncodedString())\r\n"
        }
        return text + "\r\n"
    }

    /// Which ways of listening work here: each is asked for a 407, the answer to a request with no password.
    func testEveryWayOfListeningAnswers() async throws {
        var results: [String] = []
        for way in FilteringProxy.Listen.allCases {
            let other = FilteringProxy(listen: way)
            let up = await other.start()
            var answer = "not up"
            if up {
                let connection = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: other.port)!, using: .tcp)
                connection.start(queue: queue)
                connection.send(content: Data("CONNECT a.test:1 HTTP/1.1\r\n\r\n".utf8), completion: .contentProcessed { _ in })
                answer = await withCheckedContinuation { continuation in
                    let once = NSLock(); var done = false
                    let finish: (String) -> Void = { text in once.lock(); defer { once.unlock() }; if !done { done = true; continuation.resume(returning: text) } }
                    connection.receive(minimumIncompleteLength: 1, maximumLength: 1000) { data, _, _, error in finish(String(decoding: data ?? Data(), as: UTF8.self).prefix(12) + (error.map { " ERROR \($0)" } ?? "")) }
                    queue.asyncAfter(deadline: .now() + 4) { finish("TIMEOUT") }
                }
                connection.cancel()
            }
            results.append("\(way): \(answer)")
        }
        add(XCTAttachment(string: results.joined(separator: "\n")))
        print("LISTEN-MODES", results)
        XCTAssertTrue(results.contains { $0.contains("HTTP/1.1 407") }, results.joined(separator: " | "))
    }

    func testOnlyAPageWithItsOwnPasswordGetsIn() async throws {
        let session = try await newSession()
        let other = try await newSession()
        let target = "public.test:\(echoPort)"
        for request in [connectRequest(target, nil), connectRequest(target, session, password: "wrong"), connectRequest(target, session, user: "nobody"),
                        connectRequest(target, session, password: String(session.password.dropLast())), connectRequest(target, session, user: other.user)] {
            let (answer, connection) = await ask(request)
            XCTAssertTrue(answer.hasPrefix("HTTP/1.1 407"), answer)
            connection.cancel()
        }
        let (fine, connection) = await ask(connectRequest(target, session))
        XCTAssertTrue(fine.hasPrefix("HTTP/1.1 200"), fine)
        connection.cancel()
    }

    func testPrivateTargetsAreRefusedHoweverTheyAreWritten() async throws {
        let session = try await newSession()
        let targets = ["127.0.0.1", "127.1", "localhost", "[::1]", "0x7f000001", "2130706433", "0177.0.0.1", "10.0.0.1", "192.168.1.1", "169.254.169.254", "172.16.5.5",
                       "100.64.0.1", "0.0.0.0", "[fe80::1]", "[fd00::1]", "[::ffff:127.0.0.1]", "foo.localhost", "lan.test", "ula.test", "linklocal.test", "mapped.test", "nat64.test",
                       "mixed.test", "nowhere.test"]
        for host in targets {
            for port in [18421, 18422, 80, 1, 65535] {
                let (answer, connection) = await ask(connectRequest("\(host):\(port)", session))
                XCTAssertTrue(answer.hasPrefix("HTTP/1.1 403"), "\(host):\(port) -> \(answer.prefix(30))")
                connection.cancel()
            }
        }
        // The same by plain http.
        for url in ["http://127.0.0.1:18421/x", "http://localhost/x", "http://mixed.test/x", "http://[::1]:18421/"] {
            let credentials = Data("\(session.user):\(session.password)".utf8).base64EncodedString()
            let (answer, connection) = await ask("GET \(url) HTTP/1.1\r\nHost: x\r\nProxy-Authorization: Basic \(credentials)\r\n\r\n")
            XCTAssertTrue(answer.hasPrefix("HTTP/1.1 403"), "\(url) -> \(answer.prefix(30))")
            connection.cancel()
        }
        XCTAssertEqual(served, [], "nothing reached the destination")
    }

    /// iOS takes the listening socket of a suspended app and often says nothing: the next use finds out and listens again.
    func testAListenerThatWasTakenAwayIsMadeAgain() async throws {
        let session = try await newSession()
        let port = proxy.port
        proxy.dropListenerForTest()
        // Nothing answers on the old port now.
        let dead = await ask(connectRequest("public.test:\(echoPort)", session), wait: 2)
        XCTAssertFalse(dead.answer.hasPrefix("HTTP/1.1"), dead.answer)
        dead.connection.cancel()
        let again = await proxy.verify()
        XCTAssertTrue(again, "the proxy listens again")
        XCTAssertEqual(proxy.port, port, "on the same port where it is free")
        let (fine, connection) = await ask(connectRequest("public.test:\(echoPort)", session))
        XCTAssertTrue(fine.hasPrefix("HTTP/1.1 200"), fine)
        connection.cancel()
        // A page opened after the loss gets a working way in without asking for anything special.
        proxy.dropListenerForTest()
        let later = try await newSession()
        let (answer, other) = await ask(connectRequest("public.test:\(echoPort)", later))
        XCTAssertTrue(answer.hasPrefix("HTTP/1.1 200"), answer)
        other.cancel()
    }

    /// Callers that come together share one start.
    func testManyStartsAtOnceMakeOneListener() async throws {
        let fresh = FilteringProxy()
        var results: [Bool] = []
        await withTaskGroup(of: Bool.self) { group in
            for _ in 0..<40 { group.addTask { await fresh.start() } }
            for await result in group { results.append(result) }
        }
        XCTAssertEqual(results.filter { $0 }.count, 40)
        XCTAssertEqual(fresh.listenersMade, 1, "one listener, however many asked")
        XCTAssertNotEqual(fresh.port, 0)
    }

    /// Callers that come one after another while the first start is still going, or just done, get the one listener too:
    /// a late caller found the new listener "not answering yet", took it away and made another.
    func testLateStartsDoNotReplaceTheListenerJustMade() async throws {
        let fresh = FilteringProxy()
        var results: [Bool] = []
        await withTaskGroup(of: Bool.self) { group in
            for index in 0..<300 {
                group.addTask {
                    try? await Task.sleep(nanoseconds: UInt64(index) * 100_000)
                    return await fresh.start()
                }
            }
            for await result in group { results.append(result) }
        }
        XCTAssertEqual(results.filter { $0 }.count, 300)
        XCTAssertEqual(fresh.listenersMade, 1, "one listener, however late they asked")
    }

    /// A way that does not answer is given up on, and the next address of the name is tried.
    func testAnAddressThatDoesNotAnswerIsGivenUpOn() async throws {
        proxy.limits.perAddress = 0.5
        proxy.policy.resolve = { $0 == "two.test" ? ["8.8.8.8", "8.8.4.4"] : nil }
        proxy.policy.route = { $0 == "8.8.8.8" ? "10.255.255.1" : "127.0.0.1" }
        let session = try await newSession()
        let (answer, connection) = await ask(connectRequest("two.test:\(echoPort)", session), wait: 8)
        XCTAssertTrue(answer.hasPrefix("HTTP/1.1 200"), answer)
        connection.cancel()
        // And plain http too, with the only address that does not answer: a 502 and not a wait.
        proxy.policy.resolve = { $0 == "dead.test" ? ["8.8.8.8"] : nil }
        let credentials = Data("\(session.user):\(session.password)".utf8).base64EncodedString()
        let (failed, other) = await ask("GET http://dead.test:\(echoPort)/ HTTP/1.1\r\nProxy-Authorization: Basic \(credentials)\r\n\r\n", wait: 8)
        XCTAssertTrue(failed.hasPrefix("HTTP/1.1 502"), failed)
        other.cancel()
    }

    /// The address is forwarded as it was written: still encoded, and with no lines of its own.
    func testPlainHttpKeepsThePathAsWritten() async throws {
        let session = try await newSession()
        let credentials = Data("\(session.user):\(session.password)".utf8).base64EncodedString()
        let (_, connection) = await ask("GET http://public.test:\(echoPort)/a%20b/c?x=%0D%0AX-Injected:%201&y=%25 HTTP/1.1\r\nHost: public.test\r\nProxy-Authorization: Basic \(credentials)\r\n\r\n")
        let sent = try XCTUnwrap(served.last)
        XCTAssertTrue(sent.hasPrefix("GET /a%20b/c?x=%0D%0AX-Injected:%201&y=%25 HTTP/1.1\r\n"), sent)
        XCTAssertFalse(sent.contains("X-Injected: 1"), "the path put no header into the request")
        XCTAssertEqual(sent.components(separatedBy: "\r\n").count, 5, sent)
        connection.cancel()
    }

    func testTheRealPolicyAllowsThePublicWebOnly() {
        let policy = FilteringProxy.Policy.standard
        for address in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "93.184.216.34", "64:ff9b::808:808", "64:ff9b::5db8:d822"] { XCTAssertTrue(policy.allows(address), address) }
        for address in ["127.0.0.1", "10.1.1.1", "172.16.0.1", "192.168.0.1", "169.254.1.1", "100.64.0.1", "::1", "fe80::1", "fd00::1", "fc00::1", "::ffff:192.168.0.1", "64:ff9b::a00:1",
                        "2002:7f00:1::1", "2001::1", "2001:db8::1", "fec0::1", "ff02::1", "100::1", "224.0.0.1", "255.255.255.255"] { XCTAssertFalse(policy.allows(address), address) }
    }

    func testAnAllowedNameIsRelayedBothWays() async throws {
        let session = try await newSession()
        let (answer, connection) = await ask(connectRequest("public.test:\(echoPort)", session))
        XCTAssertTrue(answer.hasPrefix("HTTP/1.1 200"))
        connection.send(content: Data("hello".utf8), completion: .contentProcessed { _ in })
        let echoed: String = await withCheckedContinuation { continuation in
            connection.receive(minimumIncompleteLength: 1, maximumLength: 100) { data, _, _, _ in continuation.resume(returning: String(decoding: data ?? Data(), as: UTF8.self)) }
        }
        XCTAssertEqual(echoed, "hello")
        connection.cancel()
    }

    func testPlainHttpIsForwardedInItsOwnForm() async throws {
        let session = try await newSession()
        let credentials = Data("\(session.user):\(session.password)".utf8).base64EncodedString()
        let (answer, connection) = await ask("GET http://public.test:\(echoPort)/a/b?c=d HTTP/1.1\r\nHost: public.test\r\nProxy-Authorization: Basic \(credentials)\r\nProxy-Connection: keep-alive\r\nAccept: */*\r\n\r\n")
        XCTAssertTrue(answer.hasPrefix("HTTP/1.1 200 OK"), answer)
        let sent = try XCTUnwrap(served.first)
        XCTAssertTrue(sent.hasPrefix("GET /a/b?c=d HTTP/1.1\r\n"), sent)
        XCTAssertFalse(sent.lowercased().contains("proxy-"), "the page's password does not travel on")
        XCTAssertTrue(sent.contains("Connection: close"))
        connection.cancel()
    }

    func testAPageThatIsOverLosesItsConnections() async throws {
        let session = try await newSession()
        let (_, connection) = await ask(connectRequest("public.test:\(echoPort)", session))
        XCTAssertEqual(proxy.openConnections, 1)
        proxy.end(session)
        let closed: Bool = await withCheckedContinuation { continuation in
            connection.receive(minimumIncompleteLength: 1, maximumLength: 10) { _, _, complete, error in continuation.resume(returning: complete || error != nil) }
        }
        XCTAssertTrue(closed, "the connection is closed")
        let (after, other) = await ask(connectRequest("public.test:\(echoPort)", session))
        XCTAssertTrue(after.hasPrefix("HTTP/1.1 407"), "the page's password no longer works")
        other.cancel()
    }

    func testConnectionsAreLimited() async throws {
        proxy.limits.perPage = 2
        let session = try await newSession()
        var held: [NWConnection] = []
        for _ in 0..<2 {
            let (answer, connection) = await ask(connectRequest("public.test:\(echoPort)", session))
            XCTAssertTrue(answer.hasPrefix("HTTP/1.1 200"))
            held.append(connection)
        }
        let (third, connection) = await ask(connectRequest("public.test:\(echoPort)", session))
        XCTAssertTrue(third.hasPrefix("HTTP/1.1 503"), third)
        // Another page is not held back by the first one's.
        let other = try await newSession()
        let (fine, again) = await ask(connectRequest("public.test:\(echoPort)", other))
        XCTAssertTrue(fine.hasPrefix("HTTP/1.1 200"), fine)
        (held + [connection, again]).forEach { $0.cancel() }
        proxy.limits.perPage = 24
        proxy.limits.connections = 1
        let (all, last) = await ask(connectRequest("public.test:\(echoPort)", other))
        XCTAssertTrue(all.hasPrefix("HTTP/1.1 503") || all.hasPrefix("HTTP/1.1 200"))
        last.cancel()
    }

    /// Each connection is decided once, by its own request, however many arrive together.
    func testManyConnectionsAtOnceEachGetTheirOwnAnswer() async throws {
        proxy.limits.connections = 200
        proxy.limits.perPage = 200
        let session = try await newSession()
        let good = connectRequest("public.test:\(echoPort)", session)
        let private_ = connectRequest("127.0.0.1:\(echoPort)", session)
        let wrong = connectRequest("public.test:\(echoPort)", session, password: "nope")
        var kinds: [String] = []
        var held: [NWConnection] = []
        await withTaskGroup(of: (String, String, NWConnection).self) { group in
            for index in 0..<90 {
                let (kind, request) = [("ok", good), ("private", private_), ("wrong", wrong)][index % 3]
                group.addTask { let (answer, connection) = await self.ask(request); return (kind, answer, connection) }
            }
            for await (kind, answer, connection) in group {
                let expected = ["ok": "HTTP/1.1 200", "private": "HTTP/1.1 403", "wrong": "HTTP/1.1 407"][kind]!
                kinds.append(answer.hasPrefix(expected) ? "right" : "wrong:\(kind):\(answer.prefix(20))")
                held.append(connection)
            }
        }
        XCTAssertEqual(kinds.filter { $0 != "right" }, [])
        XCTAssertEqual(kinds.count, 90)
        XCTAssertEqual(served, [])
        held.forEach { $0.cancel() }
    }

    func testBadAndHugeRequestsAreRefused() async throws {
        let session = try await newSession()
        let (bad, a) = await ask("GARBAGE\r\n\r\n")
        XCTAssertTrue(bad.hasPrefix("HTTP/1.1 407") || bad.hasPrefix("HTTP/1.1 400"), bad)
        let (portless, b) = await ask(connectRequest("public.test", session))
        XCTAssertTrue(portless.hasPrefix("HTTP/1.1 400"), portless)
        let (zero, c) = await ask(connectRequest("public.test:0", session))
        XCTAssertTrue(zero.hasPrefix("HTTP/1.1 400"), zero)
        let (huge, d) = await ask("CONNECT x:1 HTTP/1.1\r\n" + String(repeating: "X-Pad: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\n", count: 600))
        XCTAssertTrue(huge.hasPrefix("HTTP/1.1 431"), huge)
        [a, b, c, d].forEach { $0.cancel() }
    }
}
