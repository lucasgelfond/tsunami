import Foundation
import WebKit

/// What the model can ask the app to do.
enum LocalTool: String, CaseIterable {
    case search = "web_search", page = "web_fetch", code = "run_javascript", files

    /// Whether a use of it is asked about. Only the person changes this.
    typealias Level = ToolLevel

    var level: Level {
        get { ToolLevels().level(of: rawValue, standard: ToolLevels.standardLevel(for: rawValue)) }
        nonmutating set { ToolLevels().set(newValue, for: rawValue) }
    }

    var glyph: Glyph {
        switch self {
        case .search: .globe
        case .page: .page
        case .code: .code
        case .files: .file
        }
    }

    /// What the level's row says.
    var title: String {
        switch self {
        case .search: "Search the web"
        case .page: "Read web pages"
        case .code: "Run code"
        case .files: "Make and edit files"
        }
    }

    /// How the model is told of it.
    var definition: [String: Any] {
        func tool(_ does: String, _ arguments: [String: [String: Any]], required: [String]) -> [String: Any] {
            ["type": "function", "function": ["name": rawValue, "description": does, "parameters": ["type": "object", "properties": arguments, "required": required]] as [String: Any]]
        }
        let text: [String: Any] = ["type": "string"]
        switch self {
        case .search: return tool("Search the web.", ["query": text], required: ["query"])
        case .page: return tool("Read the text of a web page. Its scripts are not run.", ["url": text], required: ["url"])
        case .code: return tool("Run JavaScript. The last expression is the result. No network, no document.", ["code": text], required: ["code"])
        case .files:
            return tool("Keep text files. write takes name and text; edit replaces old with text.", [
                "action": ["type": "string", "enum": ["list", "read", "write", "edit"]], "name": text, "text": text, "old": text,
            ], required: ["action"])
        }
    }

    /// The tools a message could need, beside those its chat has used: each one sent makes
    /// the first token later.
    static func wanted(for message: String, used: Set<LocalTool>) -> Set<LocalTool> {
        func says(_ words: String) -> Bool { message.range(of: "(?i)" + words, options: .regularExpression) != nil }
        var wanted = used
        if says(#"https?://|www\.|\b[a-z0-9-]+\.(com|org|net|io|dev|gov|edu|co|ai)\b|\b(search|google|look (it |this |that |them )?up|web|website|online|internet|browse|url|link|latest|newest|recent|recently|today|tonight|tomorrow|yesterday|currently|right now|this (week|month|year)|news|headlines|weather|forecast|stock price|price of|score|release date|20(2[6-9]|[3-9]\d))\b"#) {
            wanted.formUnion([.search, .page])
        }
        if says(#"\d[\d,.]*\D+\d|\b(calculate|compute|work out|how (much|many)|percent|average|median|convert|sort|count|random|simulate|javascript|run (this|the|some|it)|code)\b"#) { wanted.insert(.code) }
        if says(#"\b(files?|save|csv|json|markdown|document|notes)\b"#) { wanted.insert(.files) }
        // Interactive HTML / 3D / WebGL artifact prompts need `files` and keep `web_search`
        // available so the model can look up a working CDN URL if a script fails to load
        // without invalidating the KV prefix cache mid-reply.
        if says(#"\b(html|game|3d|three\.?js|webgl|canvas|interactive|chart|dashboard|simulator|visualizer)\b"#) {
            wanted.formUnion([.files, .search])
        }
        return wanted.filter { $0.level != .never }
    }
}

/// One use of a tool, as the model asked for it.
struct ToolUse {
    let tool: LocalTool
    private let arguments: [String: Any]
    /// The call is all there. While it is written, what is there so far is read as far as it goes.
    let isComplete: Bool
    private let rawArguments: String
    /// What the call says of its action, name, text, old text and code, by the names a model may use: the card and the tool read the same.
    let resolved: ToolWriting.Resolved

    init?(name: String, arguments: String) {
        guard let tool = LocalTool(rawValue: name) else { return nil }
        self.tool = tool
        rawArguments = arguments
        if let whole = (try? JSONSerialization.jsonObject(with: Data(arguments.utf8))) as? [String: Any] {
            self.arguments = whole
            isComplete = true
        } else {
            self.arguments = PartialArguments.read(arguments).values
            isComplete = false
        }
        let strings = self.arguments.compactMapValues { $0 as? String }
        // Simulator: TSUNAMI_UNFIX=names brings back the strict names (action, name, text, old, code).
        resolved = WritingFix.off("names")
            ? .init(action: strings["action"] ?? "", name: strings["name"] ?? "", text: strings["text"] ?? "", old: strings["old"] ?? "", code: strings["code"] ?? "")
            : ToolWriting.resolve(strings)
    }

    /// The same for a card or a row that keeps what an edit replaces apart from what replaces it.
    var writingParts: ToolWriting.Parts? {
        guard let parts = ToolWriting.parts(tool: tool.rawValue, arguments: rawArguments) else { return nil }
        if WritingFix.off("early"), parts.text.isEmpty, (parts.old ?? "").isEmpty { return nil }
        return parts
    }

    /// Whether there is anything of the call to show (the log of when the row appeared reads this).
    var writing: ToolWriting.Parts? { writingParts }

    /// The file a files call is about, once it is written.
    var fileName: String { tool == .files ? resolved.name.trimmingCharacters(in: .whitespaces) : "" }
    var isFileChange: Bool { tool == .files && (action == "write" || action == "edit") }

    private func text(_ key: String) -> String { arguments[key] as? String ?? "" }
    var action: String { resolved.action }
    /// Which of the tool's own actions it is. Anything else the model wrote stays out of the log.
    var actionForLog: String { ["list", "read", "write", "edit"].contains(action) ? " \(action)" : "" }

    /// Looking at files it made itself needs no one's leave.
    var asks: Bool { tool.level == .ask && !(tool == .files && (action == "list" || action == "read")) }

    /// A file is asked about before its text is written, not after: no one waits minutes for a text to refuse it.
    /// Code is asked about when it is all there, as it has to be seen to be judged.
    var asksBeforeWriting: Bool { tool == .files && asks && ToolWriting.canBeAskedAbout(rawArguments) }

    /// The file that the call wrote or changed, if its answer says that it did.
    func saved(_ output: String) -> String? {
        let name = fileName
        guard !name.isEmpty else { return nil }
        return tool == .files && (action == "write" || action == "edit") && output.hasPrefix(ToolFiles.savedAnswer(name)) ? name : nil
    }

    /// What a call that was refused before it was written is told of it: what is known of it, as a whole call.
    var refusedArguments: String {
        let known = ["action": resolved.action, "name": resolved.name].filter { !$0.value.isEmpty }
        return (try? JSONSerialization.data(withJSONObject: known, options: .sortedKeys)).map { String(decoding: $0, as: UTF8.self) } ?? "{}"
    }

    /// Whether a yes to that question is one to this call. The name may have come after it, but may not have changed.
    func isCovered(by allowed: String?) -> Bool { allowed == question || (tool == .files && allowed == fileQuestion("a file")) }

    var question: String {
        switch tool {
        case .search: "Search the web?"
        case .page: "Read this page?"
        case .code: "Run this code?"
        case .files: fileQuestion(resolved.name.isEmpty ? "a file" : resolved.name)
        }
    }
    private func fileQuestion(_ name: String) -> String { (action == "edit" ? "Edit " : "Save ") + name + "?" }
    /// Exactly what will run, go out or be written.
    var detail: String {
        switch tool {
        case .search: text("query")
        case .page: text("url")
        case .code: resolved.code
        case .files: action == "edit" ? resolved.old + "\n\nbecomes\n\n" + resolved.text : resolved.text
        }
    }
    var detailIsCode: Bool { tool == .code || tool == .files }

    func line(running: Bool, refused: Bool) -> String {
        let (doing, did, not): (String, String, String) = switch tool {
        case .search: ("Searching the web", "Searched the web", "Didn’t search the web")
        case .page: ("Reading a page", "Read a page", "Didn’t read the page")
        case .code: ("Running code", "Ran code", "Didn’t run the code")
        case .files:
            switch action {
            case "list": ("Looking at its files", "Looked at its files", "Didn’t look at its files")
            case "read": ("Reading a file", "Read a file", "Didn’t read the file")
            case "edit": resolved.name.isEmpty ? ("Editing a file", "Edited a file", "Didn’t edit the file") : ("Editing \(resolved.name)", "Edited \(resolved.name)", "Didn’t edit \(resolved.name)")
            default: resolved.name.isEmpty ? ("Saving a file", "Saved a file", "Didn’t save the file") : ("Writing \(resolved.name)", "Wrote \(resolved.name)", "Didn’t save \(resolved.name)")
            }
        }
        return refused ? not : running ? doing : did
    }

    @MainActor func run() async -> String {
        // `ChatStore` does not get here with one that was cut off.
        guard isComplete else { return OpenReply.Call.lostResult }
        switch tool {
        case .search: return await Self.search(text("query"))
        case .page: return await PageReader.read(text("url"))
        case .code: return await ScriptRunner.run(resolved.code).output
        case .files:
            switch action {
            case "list": return ToolFiles.list()
            case "read": return ToolFiles.read(resolved.name)
            case "write": return ToolFiles.write(resolved.name, resolved.text)
            case "edit": return ToolFiles.edit(resolved.name, replace: resolved.old, with: resolved.text)
            default: return "There is no such action."
            }
        }
    }

    private static func search(_ query: String) async -> String {
        var req = URLRequest(url: await EngineController.baseURL.appendingPathComponent("api/tools/web_search"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["query": query, "max_results": 5] as [String: Any])
        guard let (data, _) = try? await URLSession.engine.data(for: req), let text = String(data: data, encoding: .utf8) else { return "The search failed." }
        return text
    }
}

/// Runs JavaScript where it reaches nothing: in a worker of an empty page in a process of its
/// own, with no network, no storage and no way into the app. A worker, because a page has
/// WebRTC, which neither a content policy nor a rule list holds back, and which a script can
/// fetch itself again from a new frame. The page goes after each run, and with it a script
/// that never ends.
@MainActor
enum ScriptRunner {
    static let seconds = 10.0
    static let outputLimit = 20_000

    struct Result { var output: String, failed: Bool }

    private static let shell = """
    <!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; worker-src blob:">
    """
    /// Runs the source as a script, so that its last expression is its value, and keeps what
    /// it logs, up to the limit. In the worker.
    private static let inside = """
    onmessage = async ({ data: { source, limit } }) => {
      const answer = postMessage.bind(globalThis);
      const out = []; let size = 0;
      const show = v => { if (typeof v === 'string') return v; if (v instanceof Error) return String(v);
        try { const s = JSON.stringify(v, null, 1); return s === undefined ? String(v) : s; } catch { return String(v); } };
      const put = (...a) => { if (size > limit) return; const s = a.map(show).join(' '); size += s.length; out.push(s); };
      globalThis.console = { log: put, info: put, warn: put, error: put, debug: put };
      let failed = false;
      try { let v = (0, eval)(source); if (v && typeof v.then === 'function') v = await v; if (v !== undefined) put(v); }
      catch (e) { failed = true; put(String(e)); }
      answer({ output: out.join('\\n').slice(0, limit), failed, cut: size > limit });
    };
    """
    /// Starts the worker and waits for its answer. In the page.
    private static let outside = """
    const worker = new Worker(URL.createObjectURL(new Blob([inside], { type: 'text/javascript' })));
    return await new Promise((done, fail) => {
      worker.onmessage = e => done(e.data);
      worker.onerror = e => fail(new Error(e.message || 'The code could not be started.'));
      worker.postMessage({ source, limit });
    });
    """

    static func run(_ source: String) async -> Result {
        let setup = WKWebViewConfiguration()
        setup.websiteDataStore = .nonPersistent()
        setup.preferences.javaScriptCanOpenWindowsAutomatically = false
        let page = WKWebView(frame: .zero, configuration: setup)
        let waiter = PageWaiter(allowed: { $0.absoluteString == "about:blank" })
        page.navigationDelegate = waiter
        page.loadHTMLString(shell, baseURL: nil)
        guard await waiter.finished(within: 5) == nil else { return Result(output: "The code could not be started.", failed: true) }
        return await withCheckedContinuation { (answer: CheckedContinuation<Result, Never>) in
            var open = true
            func end(_ result: Result) {
                guard open else { return }
                open = false
                // Held until here; letting go of it ends its process, whatever it is doing.
                page.navigationDelegate = nil
                page.stopLoading()
                answer.resume(returning: result)
            }
            page.callAsyncJavaScript(outside, arguments: ["inside": inside, "source": source, "limit": outputLimit], in: nil, in: .page) { got in
                switch got {
                case .success(let value):
                    let parts = value as? [String: Any]
                    var text = parts?["output"] as? String ?? ""
                    if parts?["cut"] as? Bool == true { text += "\n(output cut at \(outputLimit) characters)" }
                    end(Result(output: text.isEmpty ? "(no output)" : text, failed: parts?["failed"] as? Bool ?? false))
                case .failure(let error): end(Result(output: error.localizedDescription, failed: true))
                }
            }
            Task {
                try? await Task.sleep(for: .seconds(seconds))
                end(Result(output: "Stopped after \(Int(seconds)) seconds.", failed: true))
            }
        }
    }
}

/// Reads a web page's text in a hidden view that keeps nothing. Its scripts do not run: with
/// WebRTC they could reach this phone and the network it is on, past every rule set here. Of
/// 20 well-known pages 16 gave usable text this way, and one gave none with scripts either
/// (December 2026). Pictures, fonts and frames are not fetched: the text does not need them.
@MainActor
enum PageReader {
    static func read(_ address: String, limit: Int = 12_000) async -> String {
        guard let url = URL(string: address), isPublic(url) || isTest(url) else { return "Only public http and https addresses can be read." }
        let setup = WKWebViewConfiguration()
        setup.websiteDataStore = .nonPersistent()
        setup.mediaTypesRequiringUserActionForPlayback = .all
        setup.preferences.javaScriptCanOpenWindowsAutomatically = false
        setup.defaultWebpagePreferences.allowsContentJavaScript = false
        if isTest(url) {} else if let rules = await WebRules.onlyText() { setup.userContentController.add(rules) } else { return "The page could not be opened safely." }
        // A public name can point at this phone or the network it is on: every request, and every hop
        // of a redirect, goes through the proxy that looks at where it really goes.
        guard let session = await FilteringProxy.shared.open(), let way = FilteringProxy.shared.configuration(for: session) else { return "The page could not be opened safely." }
        defer { FilteringProxy.shared.end(session) }
        setup.websiteDataStore.proxyConfigurations = [way]
        let page = WKWebView(frame: CGRect(x: 0, y: 0, width: 390, height: 844), configuration: setup)
        let waiter = PageWaiter(allowed: { isPublic($0) || isTest($0) }, leadsHome: { isTest($0) ? false : await HomeNetwork.has($0) })
        page.navigationDelegate = waiter
        page.load(URLRequest(url: url, timeoutInterval: 20))
        defer {
            page.navigationDelegate = nil
            page.stopLoading()
        }
        if let failure = await waiter.finished(within: 20) { return "The page could not be read: \(failure)" }
        let shown = try? await page.evaluateJavaScript("[document.title, document.body ? document.body.innerText : ''].map(t => t.trim().slice(0, \(limit)))")
        guard let found = shown as? [String], found.count == 2 else { return "The page could not be read." }
        return told(title: found[0], text: found[1], limit: limit)
    }

    nonisolated static func told(title: String, text: String, limit: Int) -> String { PageReading.told(title: title, text: text, limit: limit) }

    /// Simulator: the pages of the stand-in that the tests read.
    nonisolated private static func isTest(_ url: URL) -> Bool {
        #if DEBUG
        return url.absoluteString.hasPrefix(EngineController.baseURL.absoluteString + "/sim/page-")
        #else
        return false
        #endif
    }

    /// Not the phone itself, and not the network it is on.
    nonisolated static func isPublic(_ url: URL) -> Bool { PageReading.isPublic(url) }
}

/// Keeps a web view's pages off this phone and the network it is on, and lets them load only
/// what their text needs.
@MainActor
enum WebRules {
    private static var made: WKContentRuleList?

    static func onlyText() async -> WKContentRuleList? {
        if let made { return made }
        let start = #"^[a-z]+://([^/@]*@)?"#
        let hosts = [#"localhost[:/]"#, #"[^/:]*\.local[:/]"#, #"[^/:]*\.localhost[:/]"#, #"[0-9.]+[:/]"#, #"0x[0-9a-f.x]+[:/]"#, #"\["#]
        var rules: [[String: Any]] = hosts.map { ["trigger": ["url-filter": start + $0], "action": ["type": "block"]] }
        rules.append(["trigger": ["url-filter": ".*", "resource-type": ["image", "font", "media", "script", "raw", "svg-document", "popup"]], "action": ["type": "block"]])
        guard let data = try? JSONSerialization.data(withJSONObject: rules), let text = String(data: data, encoding: .utf8) else { return nil }
        made = try? await WKContentRuleListStore.default().compileContentRuleList(forIdentifier: "only-text", encodedContentRuleList: text)
        return made
    }
}

/// Waits for a page to load, and lets it go only where `allowed`.
@MainActor
final class PageWaiter: NSObject, WKNavigationDelegate {
    private let allowed: (URL) -> Bool
    private let leadsHome: (URL) async -> Bool
    private var ended: String??
    private var waiting: CheckedContinuation<String?, Never>?

    init(allowed: @escaping (URL) -> Bool, leadsHome: @escaping (URL) async -> Bool = { _ in false }) {
        self.allowed = allowed
        self.leadsHome = leadsHome
    }

    /// What went wrong, or none.
    func finished(within seconds: Double) async -> String? {
        if let ended { return ended }
        Task {
            try? await Task.sleep(for: .seconds(seconds))
            self.end("it took longer than \(Int(seconds)) seconds")
        }
        return await withCheckedContinuation { waiting = $0 }
    }

    private func end(_ failure: String?) {
        guard ended == nil else { return }
        ended = .some(failure)
        waiting?.resume(returning: failure)
        waiting = nil
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
        guard let url = action.request.url else { return .cancel }
        // Frames are not part of the text that is read.
        if action.targetFrame?.isMainFrame == false { return .cancel }
        if !allowed(url) { end("it led to an address that is not allowed"); return .cancel }
        if await leadsHome(url) { end("its address points to this phone or the network it is on"); return .cancel }
        return .allow
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { end(nil) }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { end(error.localizedDescription) }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { end(error.localizedDescription) }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { end("it used too much memory") }
}

/// The one folder the model can make and change files in.
enum ToolFiles {
    static let folder = URL.documentsDirectory.appendingPathComponent("Made by the model", isDirectory: true)
    static let largest = 1_000_000

    /// A plain name inside the folder, or none.
    private static func place(_ name: String) -> URL? {
        let name = name.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty, name.count <= 100, !name.hasPrefix("."), !name.contains("/"), !name.contains("\\"), !name.contains("\0") else { return nil }
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent(name)
        // A link would lead out of the folder.
        guard (try? url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) != true else { return nil }
        return url
    }

    static func list() -> String {
        let found = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        return found.isEmpty ? "(no files)" : found.map { "\($0.lastPathComponent), \((try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) bytes" }.sorted().joined(separator: "\n")
    }
    /// What is in a file the model made, whole, or nil.
    static func text(of name: String) -> String? {
        guard let url = place(name) else { return nil }
        return try? String(contentsOf: url, encoding: .utf8)
    }
    static func url(of name: String) -> URL? { place(name) }

    static func read(_ name: String, limit: Int = 20_000) -> String {
        guard let url = place(name), let text = try? String(contentsOf: url, encoding: .utf8) else { return "There is no text file \(name)." }
        return text.count > limit ? text.prefix(limit) + "\n(cut at \(limit) characters)" : text
    }
    static func write(_ name: String, _ text: String) -> String {
        let trimmed = name.trimmingCharacters(in: .whitespaces)
        guard let url = place(trimmed) else { return "That is not a file name." }
        guard text.utf8.count <= largest else { return "The file is too large." }
        return (try? text.write(to: url, atomically: true, encoding: .utf8)) != nil ? savedAnswer(trimmed) : "\(trimmed) could not be saved."
    }
    static func savedAnswer(_ name: String) -> String { "Saved \(name)." }

    /// Replaces one passage, which must be there exactly once.
    static func edit(_ name: String, replace old: String, with new: String) -> String {
        guard let url = place(name), let text = try? String(contentsOf: url, encoding: .utf8) else { return "There is no text file \(name)." }
        let found = old.isEmpty ? 0 : text.components(separatedBy: old).count - 1
        guard found == 1 else { return found == 0 ? "That text is not in \(name)." : "That text is in \(name) \(found) times." }
        return write(name, text.replacingOccurrences(of: old, with: new))
    }
}
