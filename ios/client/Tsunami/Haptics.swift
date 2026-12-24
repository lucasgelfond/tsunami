import UIKit

/// The few buzzes the app makes: a light tick for each step of a setting and for a choice, a
/// firmer one for send and save, the warning one for Delete. Never while a reply streams.
enum Haptics {
    static func tick() { UIImpactFeedbackGenerator(style: .light).impactOccurred() }
    static func firm() { UIImpactFeedbackGenerator(style: .medium).impactOccurred() }
    static func warning() { UINotificationFeedbackGenerator().notificationOccurred(.warning) }
}
