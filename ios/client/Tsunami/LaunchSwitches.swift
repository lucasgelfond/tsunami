import Foundation
#if !APP_STORE
import UIKit
#endif

/// The TSUNAMI_* launch variables that developers use to open a screen, send a message or start
/// a download from the command line. The App Store build has none: this is always empty there.
enum LaunchSwitches {
    static let environment: [String: String] = {
        #if APP_STORE
        return [:]
        #else
        return ProcessInfo.processInfo.environment
        #endif
    }()

    #if !APP_STORE
    /// TSUNAMI_NO_ANIM=1: the tests that do not look at motion do not wait for it. Every animation of the app's windows runs
    /// a hundred times faster (and UIKit's own are off), so a sheet or a slide is there, as it will be, almost at once.
    static func stopAnimations() {
        UIView.setAnimationsEnabled(false)
        for scene in UIApplication.shared.connectedScenes {
            for window in (scene as? UIWindowScene)?.windows ?? [] { window.layer.speed = 100 }
        }
    }
    #endif
}
