import UIKit

/// Visualizes taps and drags with a subtle translucent ring for screen recordings.
/// Only active when launched with `-tsunami_show_taps`; completely inert otherwise.
@MainActor
final class TapVisualizer: NSObject, UIGestureRecognizerDelegate {
    static let shared = TapVisualizer()

    private var overlay: UIWindow?
    private var attachedWindows = NSHashTable<UIWindow>.weakObjects()
    private var activeRings: [ObjectIdentifier: UIView] = [:]
    private var started = false

    static func startIfRequested() {
        #if !APP_STORE || DEBUG || DEMO
        guard CommandLine.arguments.contains("-tsunami_show_taps") else { return }
        shared.start()
        #endif
    }

    private func start() {
        guard !started else { return }
        started = true
        install()
        NotificationCenter.default.addObserver(forName: UIWindow.didBecomeVisibleNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.install() }
        }
        NotificationCenter.default.addObserver(forName: UIScene.didActivateNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.install() }
        }
    }

    private func install() {
        guard let scene = UIApplication.shared.connectedScenes
            .compactMap({ $0 as? UIWindowScene })
            .first(where: { $0.activationState == .foregroundActive })
            ?? UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first else { return }

        if overlay == nil {
            let window = UIWindow(windowScene: scene)
            window.windowLevel = .statusBar + 100
            window.backgroundColor = .clear
            window.isUserInteractionEnabled = false
            window.rootViewController = UIViewController()
            window.rootViewController?.view.backgroundColor = .clear
            window.rootViewController?.view.isUserInteractionEnabled = false
            window.isHidden = false
            overlay = window
        }

        for window in scene.windows where window !== overlay && !attachedWindows.contains(window) {
            attachedWindows.add(window)
            let recognizer = TouchSpyRecognizer(target: self, action: #selector(handleTouch(_:)))
            recognizer.cancelsTouchesInView = false
            recognizer.delaysTouchesBegan = false
            recognizer.delaysTouchesEnded = false
            recognizer.delegate = self
            window.addGestureRecognizer(recognizer)
        }
    }

    @objc private func handleTouch(_ recognizer: TouchSpyRecognizer) {
        guard let container = overlay?.rootViewController?.view else { return }
        for touch in recognizer.lastTouches {
            let key = ObjectIdentifier(touch)
            let point = touch.location(in: overlay)
            switch touch.phase {
            case .began:
                let ring = makeRing(at: point)
                container.addSubview(ring)
                activeRings[key] = ring
                ring.transform = CGAffineTransform(scaleX: 0.72, y: 0.72)
                ring.alpha = 0
                UIView.animate(withDuration: 0.12, delay: 0, options: [.beginFromCurrentState, .curveEaseOut]) {
                    ring.transform = .identity
                    ring.alpha = 1
                }
            case .moved:
                activeRings[key]?.center = point
            case .ended, .cancelled:
                guard let ring = activeRings.removeValue(forKey: key) else { continue }
                ring.center = point
                UIView.animate(withDuration: 0.28, delay: 0.04, options: [.beginFromCurrentState, .curveEaseOut], animations: {
                    ring.transform = CGAffineTransform(scaleX: 1.45, y: 1.45)
                    ring.alpha = 0
                }, completion: { _ in
                    ring.removeFromSuperview()
                })
            default:
                break
            }
        }
    }

    private func makeRing(at center: CGPoint) -> UIView {
        let size: CGFloat = 44
        let view = UIView(frame: CGRect(x: 0, y: 0, width: size, height: size))
        view.center = center
        view.isUserInteractionEnabled = false
        view.backgroundColor = UIColor.white.withAlphaComponent(0.28)
        view.layer.cornerRadius = size / 2
        view.layer.borderWidth = 2
        view.layer.borderColor = UIColor(red: 1.0, green: 0.98, blue: 0.92, alpha: 0.9).cgColor
        view.layer.shadowColor = UIColor.black.cgColor
        view.layer.shadowOpacity = 0.35
        view.layer.shadowRadius = 4
        view.layer.shadowOffset = .zero
        return view
    }

    func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer) -> Bool {
        true
    }
}

private final class TouchSpyRecognizer: UIGestureRecognizer {
    var lastTouches: [UITouch] = []

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent) {
        lastTouches = Array(touches)
        state = .began
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent) {
        lastTouches = Array(touches)
        state = .changed
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent) {
        lastTouches = Array(touches)
        state = .ended
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent) {
        lastTouches = Array(touches)
        state = .cancelled
    }

    override func canPrevent(_ preventedGestureRecognizer: UIGestureRecognizer) -> Bool { false }
    override func canBePrevented(by preventingGestureRecognizer: UIGestureRecognizer) -> Bool { false }
}
