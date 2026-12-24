import SwiftUI
import UIKit
import WebKit

/// One page, running in a browser that can reach the public web and nothing of the phone.
///
/// - A data store that keeps nothing, and a made-up https address as the page's origin (a secure context): no cookies,
///   no files of the app, no way to ask the app anything.
/// - A rule list stops every request to this phone (the engine at 127.0.0.1:18421 among them)
///   and to private networks; navigation, redirects and frames are checked again here.
/// - One way out: error reports, as short text, in a world the page's own scripts cannot see.
/// - It never leaves the page: no links followed, no pop-ups, no alerts.
/// Simulator only: a launch variable (TSUNAMI_UNFIX=retire,motion,private) switches single fixes off, to show that
/// the test of each fails without it. Always false in a release build.
enum Unfixed {
    static func on(_ name: String) -> Bool {
        #if DEBUG
        return (ProcessInfo.processInfo.environment["TSUNAMI_UNFIX"] ?? "").split(separator: ",").contains { $0 == name }
        #else
        return false
        #endif
    }
}

@MainActor
final class ArtifactRunner: NSObject, ObservableObject {
    @Published private(set) var webView: WKWebView?
    /// Plain-words errors, the first few only.
    @Published private(set) var errors: [String] = []
    var onError: (([String]) -> Void)?
    var onFinish: (() -> Void)?
    /// Set when the page could not be started safely.
    private(set) var refused = false

    private let html: String
    /// A check run (ArtifactCheck) also hears `console.error`; a page that is played does not, as it is the person's to watch.
    var collectsConsole = false
    private var allowNext = false
    private var proxy: MessageProxy?
    private var net: FilteringProxy.Session?

    private static var rules: WKContentRuleList?
    private static var compiling: Task<WKContentRuleList?, Never>?

    init(html: String) { self.html = html }

    /// The page's size on the card's picture and the full screen are the view's own.
    func start(frame: CGRect) async {
        guard webView == nil else { return }
        guard let rules = await Self.ruleList() else {
            refused = true
            report("The page was not started: its network limits could not be set.")
            return
        }
        let config = WKWebViewConfiguration()
        // One store of its own, kept between runs for its HTTP disk cache only (see ArtifactWebCache): everything else in it is removed below.
        config.websiteDataStore = ArtifactWebCache.store()
        await ArtifactWebCache.purgeAllButDiskCache(config.websiteDataStore)
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        config.preferences.isFraudulentWebsiteWarningEnabled = false
        config.allowsInlineMediaPlayback = true
        config.allowsAirPlayForMediaPlayback = false
        config.allowsPictureInPictureMediaPlayback = false
        config.dataDetectorTypes = []
        // The same rules and proxy for every page. In the simulator a launch variable can leave one
        // of them out, to measure what each does alone: "control" both, "http" the proxy, "httpproxy"
        // the rules (these three give the page an http origin, so mixed content does not stop what
        // they are tested against); "tlscontrol", "tlsrules" and "tlsproxy" are the same with the
        // shipped https origin, against the stand-in's TLS side. Never in a release build.
        var useRules = true, useProxy = true, useNoRTC = !Unfixed.on("webrtc")
        #if DEBUG
        switch ProcessInfo.processInfo.environment["TSUNAMI_PAGE_TEST"] {
        case "control", "tlscontrol": useRules = false; useProxy = false; useNoRTC = false
        case "http", "tlsrules": useProxy = false
        case "httpproxy", "tlsproxy": useRules = false
        default: break
        }
        #endif
        if useRules { config.userContentController.add(rules) }
        if useProxy {
            guard let session = await FilteringProxy.shared.open(), let way = FilteringProxy.shared.configuration(for: session) else {
                refused = true
                report("The page was not started: its way out could not be made safe.")
                return
            }
            net = session
            config.websiteDataStore.proxyConfigurations = [way]
            NotificationCenter.default.addObserver(forName: FilteringProxy.moved, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, let view = self.webView, let net = self.net, let again = FilteringProxy.shared.configuration(for: net) else { return }
                    view.configuration.websiteDataStore.proxyConfigurations = [again]
                }
            }
        }
        let proxy = MessageProxy(self)
        self.proxy = proxy
        config.userContentController.add(proxy, contentWorld: .defaultClient, name: "tsunamiError")
        // WebRTC can send to any address by UDP and TCP, past the rules and the proxy: it is taken out of the
        // page's own world, in every frame, before any script of the page runs.
        if useNoRTC { config.userContentController.addUserScript(WKUserScript(source: Self.noWebRTC, injectionTime: .atDocumentStart, forMainFrameOnly: false, in: .page)) }
        if collectsConsole { config.userContentController.addUserScript(WKUserScript(source: Self.consoleTap, injectionTime: .atDocumentStart, forMainFrameOnly: true, in: .page)) }
        config.userContentController.addUserScript(WKUserScript(source: Self.watcher, injectionTime: .atDocumentStart, forMainFrameOnly: false, in: .defaultClient))
        let view = WKWebView(frame: frame, configuration: config)
        view.navigationDelegate = self
        view.uiDelegate = self
        view.allowsLinkPreview = false
        view.allowsBackForwardNavigationGestures = false
        view.isOpaque = false
        view.backgroundColor = .white
        view.scrollView.contentInsetAdjustmentBehavior = .never
        view.scrollView.bounces = false
        if #available(iOS 16.4, *) { view.isInspectable = false }
        webView = view
        allowNext = true
        var origin = ArtifactGuard.origin
        #if DEBUG
        if let mode = ProcessInfo.processInfo.environment["TSUNAMI_PAGE_TEST"], !mode.hasPrefix("tls") { origin = URL(string: "http://page.tsunami.invalid/")! }
        #endif
        view.loadHTMLString(html, baseURL: origin)
    }

    /// Stop everything the page started: audio, timers, animation frames, WebGL. The page's own scripts run
    /// until the blank page has loaded, so the rules and the proxy stay on until then: the view is let go of
    /// only afterwards (or after three seconds).
    func stop() {
        guard let view = webView else { return }
        webView = nil
        if Unfixed.on("retire") {
            // As it was: the rules go first, the blank page loads after.
            view.stopLoading()
            view.configuration.userContentController.removeAllContentRuleLists()
            view.configuration.userContentController.removeAllScriptMessageHandlers()
            view.configuration.userContentController.removeAllUserScripts()
            view.navigationDelegate = nil
            view.loadHTMLString("", baseURL: nil)
            view.removeFromSuperview()
            proxy = nil
            if let net { FilteringProxy.shared.end(net) }
            net = nil
            return
        }
        view.pauseAllMediaPlayback(completionHandler: nil)
        view.configuration.userContentController.removeAllScriptMessageHandlers()
        view.configuration.userContentController.removeAllUserScripts()
        NotificationCenter.default.removeObserver(self, name: FilteringProxy.moved, object: nil)
        proxy = nil
        let session = net
        net = nil
        PageRetirement.retire(view, then: { if let session { FilteringProxy.shared.end(session) } })
    }

    private func report(_ text: String) {
        guard errors.count < 12, !errors.contains(text) else { return }
        errors.append(text)
        onError?(errors)
    }

    // MARK: Rule list

    /// The rule list every page of the app's own limits uses.
    static func limits() async -> WKContentRuleList? { await ruleList() }

    private static func ruleList() async -> WKContentRuleList? {
        if let rules { return rules }
        if let compiling { return await compiling.value }
        let task = Task { @MainActor () -> WKContentRuleList? in
            try? await WKContentRuleListStore.default().compileContentRuleList(forIdentifier: "tsunami-page-limits-1", encodedContentRuleList: ArtifactGuard.ruleListJSON)
        }
        compiling = task
        let list = await task.value
        rules = list
        compiling = nil
        return list
    }

    // MARK: Errors, in the page's words

    /// What of WebRTC a page could use, taken away, and not to be given back: no value, nothing to write, nothing to change.
    static let noWebRTC = """
    (function () {
      var names = ["RTCPeerConnection", "webkitRTCPeerConnection", "RTCDataChannel", "RTCSessionDescription", "RTCIceCandidate", "RTCRtpSender", "RTCRtpReceiver",
        "RTCRtpTransceiver", "RTCDtlsTransport", "RTCIceTransport", "RTCSctpTransport", "RTCCertificate", "RTCDTMFSender", "RTCError", "RTCPeerConnectionIceEvent",
        "RTCTrackEvent", "RTCDataChannelEvent", "RTCStatsReport", "RTCEncodedAudioFrame", "RTCEncodedVideoFrame", "RTCRtpScriptTransform"];
      for (var i = 0; i < names.length; i++) {
        try { Object.defineProperty(window, names[i], { value: undefined, writable: false, configurable: false, enumerable: false }); } catch (e) {}
      }
    })();
    """

    /// In the page's own world, where its `console` is: each `console.error` becomes an event that the watcher (in its own world) hears.
    static let consoleTap = """
    (function () {
      var original = console.error;
      console.error = function () {
        try {
          var text = Array.prototype.map.call(arguments, function (a) {
            if (a && a.message) return String(a.message);
            if (a && typeof a === 'object') { try { return JSON.stringify(a); } catch (e) { return String(a); } }
            return String(a);
          }).join(' ');
          window.dispatchEvent(new CustomEvent('tsunami-console', { detail: text }));
        } catch (e) {}
        return original.apply(console, arguments);
      };
    })();
    """

    /// Runs in a world of its own, so the page can neither see nor replace it.
    private static let watcher = """
    (function () {
      var send = function (kind, text, line, source) {
        try { window.webkit.messageHandlers.tsunamiError.postMessage({ kind: kind, text: String(text).slice(0, 300), line: line | 0, source: String(source || '').slice(0, 200) }); } catch (e) {}
      };
      window.addEventListener('error', function (e) {
        var t = e.target;
        if (t && t !== window && t.tagName) {
          var url = t.src || t.href || '';
          send('load', t.tagName.toLowerCase(), 0, url);
        } else {
          send('error', e.message || (e.error && e.error.message) || 'Unknown error', e.lineno, e.filename);
        }
      }, true);
      window.addEventListener('tsunami-console', function (e) { send('console', e.detail, 0, ''); });
      window.addEventListener('unhandledrejection', function (e) {
        var r = e.reason;
        send('rejection', (r && r.message) ? r.message : String(r), 0, '');
      });
    })();
    """

    fileprivate func received(_ body: Any) {
        guard let dict = body as? [String: Any], let kind = dict["kind"] as? String else { return }
        let text = (dict["text"] as? String) ?? ""
        let line = (dict["line"] as? Int) ?? 0
        let source = (dict["source"] as? String) ?? ""
        if kind == "console", !collectsConsole { return }
        let words = Self.words(kind: kind, text: text, line: line, source: source)
        if !words.isEmpty { report(words) }
    }

    /// An error as a sentence a person can read.
    nonisolated static func words(kind: String, text: String, line: Int, source: String) -> String {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        switch kind {
        case "load":
            let what: String
            switch clean {
            case "script": what = "script"
            case "link": what = "style sheet"
            case "img": what = "picture"
            case "iframe": what = "frame"
            default: what = "file"
            }
            if source.isEmpty { return "A \(what) could not be loaded." }
            return "A \(what) could not be loaded: \(source)."
        case "console":
            return "console.error: \(clean)"
        case "rejection":
            return "A promise failed: \(clean.isEmpty ? "no reason given" : clean)"
        default:
            // Errors in a script from another site arrive without words.
            if clean == "Script error." || clean.isEmpty { return "A script from another site stopped with an error." }
            let own = source.isEmpty || source.hasPrefix(ArtifactGuard.origin.absoluteString) || source == "about:blank"
            if line > 0, own { return "Line \(line): \(clean)" }
            if line > 0, let host = URL(string: source)?.host { return "\(host), line \(line): \(clean)" }
            return clean
        }
    }
}

extension ArtifactRunner: WKNavigationDelegate, WKUIDelegate {
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        let url = action.request.url
        let main = action.targetFrame?.isMainFrame ?? false
        if main {
            // The page's own load, once. Moving to a section of it is fine; nothing else is.
            if allowNext { allowNext = false; return decisionHandler(.allow) }
            if let url, let current = webView.url, url.absoluteString.hasPrefix(current.absoluteString.components(separatedBy: "#")[0] + "#") {
                return decisionHandler(.allow)
            }
            return decisionHandler(.cancel)
        }
        // A frame inside the page, or a window it asks for: only the public web, never a new window.
        if action.targetFrame == nil { return decisionHandler(.cancel) }
        decisionHandler(ArtifactGuard.allows(url) ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse, decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        // Where a request ended, after any redirects.
        decisionHandler(response.isForMainFrame || ArtifactGuard.allows(response.response.url) ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { onFinish?() }

    /// With a large model loaded iOS may end a page's process: say so, and stop waiting for it.
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        report("The page used too much memory.")
        onFinish?()
    }

    // The phone's sensors (ArtifactAccess): motion and orientation are given without a question; camera and microphone
    // go to iOS's own question; where the person is goes to WebKit's, with the app's usage text. No files by a file field.
    func webView(_ webView: WKWebView, requestDeviceOrientationAndMotionPermissionFor origin: WKSecurityOrigin, initiatedByFrame frame: WKFrameInfo, decisionHandler: @escaping (WKPermissionDecision) -> Void) { decisionHandler(ArtifactAccess.motion(unfixed: Unfixed.on("motion"))) }
    @available(iOS 18.4, *)
    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) { completionHandler(nil) }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? { nil }

    // No dialogs: they would hold the page and speak for the app.
    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) { completionHandler() }
    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) { completionHandler(false) }
    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) { completionHandler(nil) }
    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin, initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType, decisionHandler: @escaping (WKPermissionDecision) -> Void) { decisionHandler(ArtifactAccess.capture(type, unfixed: Unfixed.on("capture"))) }
}

/// Weak, so the view's script handler does not keep its runner alive.
private final class MessageProxy: NSObject, WKScriptMessageHandler {
    weak var runner: ArtifactRunner?
    init(_ runner: ArtifactRunner) { self.runner = runner }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        let body = message.body
        Task { @MainActor in self.runner?.received(body) }
    }
}

/// A running page, on screen.
struct ArtifactWebView: UIViewRepresentable {
    @ObservedObject var runner: ArtifactRunner

    func makeUIView(context: Context) -> UIView {
        let host = UIView()
        host.backgroundColor = .black
        return host
    }

    func updateUIView(_ host: UIView, context: Context) {
        guard let view = runner.webView, view.superview !== host else { return }
        view.translatesAutoresizingMaskIntoConstraints = false
        host.addSubview(view)
        NSLayoutConstraint.activate([
            view.leadingAnchor.constraint(equalTo: host.leadingAnchor),
            view.trailingAnchor.constraint(equalTo: host.trailingAnchor),
            view.topAnchor.constraint(equalTo: host.topAnchor),
            view.bottomAnchor.constraint(equalTo: host.bottomAnchor),
        ])
    }
}

/// A page being let go of: a blank page is loaded over it, under the same rules and proxy, and only
/// when that has loaded does the view go.
@MainActor
final class PageRetirement: NSObject, WKNavigationDelegate {
    private static var active: [ObjectIdentifier: PageRetirement] = [:]
    private let view: WKWebView
    private var done: (() -> Void)?

    static func retire(_ view: WKWebView, then done: @escaping () -> Void) {
        let retirement = PageRetirement(view, done)
        active[ObjectIdentifier(retirement)] = retirement
        view.navigationDelegate = retirement
        view.uiDelegate = nil
        view.stopLoading()
        view.loadHTMLString("", baseURL: nil)
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { retirement.finish() }
    }

    private init(_ view: WKWebView, _ done: @escaping () -> Void) { self.view = view; self.done = done }

    func finish() {
        guard let done else { return }
        self.done = nil
        view.navigationDelegate = nil
        view.removeFromSuperview()
        done()
        Self.active[ObjectIdentifier(self)] = nil
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { finish() }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { finish() }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { finish() }
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        // Only the blank page: nothing else the old page was about to load.
        decisionHandler(action.request.url?.scheme == "about" || action.request.url == nil ? .allow : .cancel)
    }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { finish() }
}
