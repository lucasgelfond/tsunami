import Foundation
import WebKit

/// What a page that runs from a file may ask of the phone, in one place that the tests read.
/// Compiled into the UI tests too (see project.yml).
enum ArtifactAccess {
    /// A file the model wrote that runs as a page.
    static func isPage(_ name: String) -> Bool {
        let lower = name.trimmingCharacters(in: .whitespaces).lowercased()
        return lower.hasSuffix(".html") || lower.hasSuffix(".htm")
    }

    /// Device motion and orientation are the person's own sensors and leave nothing: no question.
    /// (Left out of a build with TSUNAMI_UNFIX=motion, to show that its test fails without it.)
    static func motion(unfixed: Bool = false) -> WKPermissionDecision { unfixed ? .deny : .grant }

    /// Camera and microphone: iOS asks the person itself, every time the page's session starts.
    static func capture(_ type: WKMediaCaptureType, unfixed: Bool = false) -> WKPermissionDecision { unfixed ? .deny : .prompt }

    /// The page's address counts as a secure context (https): `DeviceOrientationEvent.requestPermission`,
    /// `getUserMedia`, geolocation and module imports need that.
    static func originIsSecure(_ origin: URL = ArtifactGuard.origin) -> Bool { origin.scheme == "https" }

    /// Pages that use WebGL/canvas/3D libraries need more GPU memory than a plain HTML page.
    static func isHeavyPage(_ html: String) -> Bool {
        let lower = html.lowercased()
        for marker in ["webgl", "webgpu", "three", "babylon", "pixi", "<canvas"] {
            if lower.contains(marker) { return true }
        }
        return false
    }

    /// Whether opening a page should unload the loaded model first. Large models (>= 3 GB) or tight free memory
    /// (< 2 GB, or < 3 GB for WebGL/canvas pages) still unload to avoid iOS killing the app; small models running
    /// plain pages keep the model in memory so Play opens immediately and Close doesn't reload it.
    static func needsUnload(loadedBytes: Int64?, availableBytes: Int64, html: String) -> Bool {
        guard let loadedBytes else { return false }
        if loadedBytes >= 3_000_000_000 { return true }
        if availableBytes > 0 && availableBytes < 2_000_000_000 { return true }
        if isHeavyPage(html) && availableBytes > 0 && availableBytes < 3_000_000_000 { return true }
        return false
    }
}
