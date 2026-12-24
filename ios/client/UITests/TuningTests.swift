import XCTest

/// The first load of a model after its download tunes its GPU kernels, at the setting the loads
/// after it use; later loads do not. Against dev/sim/engine.py, which logs each load with what it
/// asked for (GET /sim/log) and answers with the kernel units a load left untuned.
final class TuningTests: XCTestCase {
    static let qwen = "qwen4-35b-a3b-uncensored-iq2_xs"
    static let inkling = "inkling-2-mini-q2_k_xl"
    let engine = URL(string: "http://127.0.0.1:\(Engine.port)")!
    var app: XCUIApplication!

    override func tearDown() {
        app?.terminate()
        super.tearDown()
    }

    func call(_ path: String, body: [String: Any]? = nil) -> Any? {
        var request = URLRequest(url: engine.appendingPathComponent(path))
        if let body {
            request.httpMethod = "POST"
            request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        var result: Any?
        let done = expectation(description: path)
        URLSession.shared.dataTask(with: request) { data, _, _ in
            result = data.flatMap { try? JSONSerialization.jsonObject(with: $0) }
            done.fulfill()
        }.resume()
        wait(for: [done], timeout: 10)
        return result
    }
    var loads: [[String: Any]] { ((call("sim/log") as? [[String: Any]]) ?? []).filter { $0["event"] as? String == "load" } }
    var untuned: Int? { (call("api/model/status") as? [String: Any])?["untuned"] as? Int }

    func eventually(_ what: String, timeout: TimeInterval = 20, file: StaticString = #filePath, line: UInt = #line, _ check: () -> Bool) {
        let end = Date().addingTimeInterval(timeout)
        while !check() {
            if Date() > end { return XCTFail("never: \(what). Loads: \(loads)", file: file, line: line) }
            Thread.sleep(forTimeInterval: 0.2)
        }
    }

    func open(chats: [[String: Any]]) {
        continueAfterFailure = false
        _ = call("sim/reset", body: ["load_seconds": 0.3, "untuned": 12])
        app = XCUIApplication()
        app.launchArguments = ["-tsunami_selected_model", Self.qwen, "-tsunami_load_deaths", "0", "-tsunami_chats_moved_to_original_qwen", "0"]
        app.launchEnvironment["TSUNAMI_CHATS"] = String(data: try! JSONSerialization.data(withJSONObject: chats), encoding: .utf8)
        app.launchEnvironment["TSUNAMI_SETTLE_MS"] = "500"
        app.launchEnvironment["TSUNAMI_ADD_FILES"] = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf,Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
        app.launchEnvironment["TSUNAMI_FORGET_TUNING"] = "1"
        app.launchOnPort()
    }
    func openFromSidebar(_ title: String) {
        app.buttons["Chats"].tap()
        let row = app.descendants(matching: .any)[title].firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 5), "no chat “\(title)”")
        row.tap()
    }

    func testTheFirstLoadTunesAtTheSettingOfLaterLoadsAndOnlyTheFirst() {
        open(chats: [
            ChatModelTests.chat("Qwen chat", Self.qwen, "tea"),
            ChatModelTests.chat("Inkling chat", Self.inkling, "bread"),
        ])
        eventually("Qwen loaded") { loads.count == 1 }
        // The setting the chat's loads have: engine-chosen. A tuning load of another setting
        // would store records the chat's load does not look for.
        XCTAssertEqual(loads[0]["tune_kernels"] as? Bool, true)
        XCTAssertEqual(loads[0]["auto"] as? Bool, true)
        eventually("Qwen tuned") { untuned == 0 }

        // Another model has not been tuned: its first load does.
        openFromSidebar("Inkling chat")
        eventually("Inkling loaded") { loads.count == 2 }
        XCTAssertEqual(loads[1]["model"] as? String, Self.inkling)
        XCTAssertEqual(loads[1]["tune_kernels"] as? Bool, true)

        // Back to the first, tuned: a quick load.
        openFromSidebar("Qwen chat")
        eventually("Qwen loaded again") { loads.count == 3 }
        XCTAssertEqual(loads[2]["model"] as? String, Self.qwen)
        XCTAssertEqual(loads[2]["tune_kernels"] as? Bool, false, "a tuned model tuned again")
        XCTAssertEqual(loads[2]["auto"] as? Bool, true)
        XCTAssertEqual(untuned, 0)
    }
}
