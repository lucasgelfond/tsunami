import UIKit
import WebKit

/// A page the model saved is run once, unseen, as soon as it is saved: in the same kind of browser as Play (nothing kept, the
/// same rules and way out), a phone's size, for `PageCheck.seconds`. What it raises is what the model is told, so that it can
/// fix the file in the same reply.
@MainActor
enum ArtifactCheck {
    /// The app's headroom now; a debug build can be told another figure (TSUNAMI_FREE_MEMORY_MB) to try the low case.
    static func freeBytes() -> UInt64 {
        #if DEBUG
        if let mb = ProcessInfo.processInfo.environment["TSUNAMI_FREE_MEMORY_MB"].flatMap(UInt64.init) { return mb << 20 }
        #endif
        return UInt64(tsunami_available_memory_bytes())
    }

    /// The errors the page raised, and how it did when tried out (a page with a canvas and no errors); nil where it could not be started.
    static func run(html: String) async -> (errors: [String], trial: PageTrial.Result?)? {
        let runner = ArtifactRunner(html: html)
        runner.collectsConsole = true
        defer { runner.stop() }
        let size = UIScreen.main.bounds
        await runner.start(frame: size)
        guard !runner.refused, let view = runner.webView else { return nil }
        // Under the app's own views, where it is in a window (so that timers and animation frames run) and cannot be seen or touched.
        if let window = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).flatMap(\.windows).first(where: \.isKeyWindow) {
            view.isUserInteractionEnabled = false
            window.insertSubview(view, at: 0)
        }
        do { try await Task.sleep(for: .seconds(PageCheck.seconds)) } catch { return (runner.errors, nil) }
        guard runner.errors.isEmpty, html.contains("canvas") || html.contains("THREE") || html.contains("three"), !Unfixed.on("trial") else { return (runner.errors, nil) }
        let trial = await tryOut(view)
        // What the tap set off may have raised something.
        return (runner.errors, runner.errors.isEmpty ? trial : nil)
    }

    private static func tryOut(_ view: WKWebView) async -> PageTrial.Result? {
        guard let canvas = try? await view.callAsyncJavaScript("return !!document.querySelector('canvas');", contentWorld: .page) as? Bool, canvas else { return nil }
        let tapped = (try? await view.callAsyncJavaScript(PageTrial.script, contentWorld: .page) as? String) ?? ""
        do { try await Task.sleep(for: .seconds(PageTrial.seconds)) } catch { return nil }
        let words = (try? await view.callAsyncJavaScript(PageTrial.words, contentWorld: .page) as? String) ?? ""
        let setup = WKSnapshotConfiguration()
        setup.afterScreenUpdates = true
        guard let image = try? await view.takeSnapshot(configuration: setup).cgImage else { return nil }
        // Small is enough to tell an empty picture from a full one.
        let (width, height) = (60, 120)
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        guard let context = CGContext(data: &pixels, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        context.interpolationQuality = .none
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let most = PageTrial.mostOfPicture(rgba: pixels)
        fputs("tsunami-swift: page tried out: \(Int(most.share * 100))% \(most.colour)\n", stderr)
        return .init(tapped: tapped, share: most.share, colour: most.colour, text: words)
    }
}
