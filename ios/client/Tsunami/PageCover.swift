import SwiftUI
import UIKit

/// What a page calls to go back: the button's tap, or the last step of a swipe from the left
/// edge. Set by `.page`; a page outside one does nothing.
struct PageDismiss {
    var action: () -> Void = {}
    func callAsFunction() { action() }
}

private struct PageDismissKey: EnvironmentKey { static let defaultValue = PageDismiss() }

extension EnvironmentValues {
    var pageDismiss: PageDismiss {
        get { self[PageDismissKey.self] }
        set { self[PageDismissKey.self] = newValue }
    }
}

extension View {
    /// A page: it slides in from the right over everything, and a swipe from the left edge
    /// takes it back, following the finger. In the chat the same swipe opens the sidebar,
    /// but no page is open then, so they never meet.
    func page<Content: View>(isPresented: Binding<Bool>, @ViewBuilder content: @escaping () -> Content) -> some View {
        background(PageAnchor(isPresented: isPresented) { AnyView(content()) })
    }

    func page<Item: Identifiable, Content: View>(item: Binding<Item?>, @ViewBuilder content: @escaping (Item) -> Content) -> some View {
        background(PageAnchor(isPresented: Binding(get: { item.wrappedValue != nil }, set: { if !$0 { item.wrappedValue = nil } })) {
            item.wrappedValue.map { AnyView(content($0)) }
        })
    }
}

private struct PageAnchor: UIViewControllerRepresentable {
    @Binding var isPresented: Bool
    let content: () -> AnyView?

    init(isPresented: Binding<Bool>, content: @escaping () -> AnyView?) {
        _isPresented = isPresented
        self.content = content
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIViewController(context: Context) -> UIViewController {
        let anchor = UIViewController()
        anchor.view.isUserInteractionEnabled = false
        anchor.view.backgroundColor = .clear
        return anchor
    }

    func updateUIViewController(_ anchor: UIViewController, context: Context) {
        let coordinator = context.coordinator
        coordinator.binding = $isPresented
        if isPresented {
            if let view = content() { coordinator.last = view }
            // A page under another that was closed took this one with it.
            if let host = coordinator.host, host.presentingViewController == nil, !host.isBeingPresented, !coordinator.dismissing {
                coordinator.presenter?.view.accessibilityElementsHidden = false
                coordinator.host = nil
            }
            if let host = coordinator.host {
                host.rootView = coordinator.wrapped()
            } else if let first = coordinator.last {
                coordinator.present(from: anchor, first)
            }
        } else if coordinator.host != nil, !coordinator.dismissing {
            coordinator.dismissWhenPossible()
        }
    }

    final class Coordinator: NSObject, UIViewControllerTransitioningDelegate {
        var host: UIHostingController<AnyView>?
        var binding: Binding<Bool> = .constant(false)
        var last: AnyView?
        var dismissing = false
        /// The controller under the page, hidden from accessibility while the page is over it.
        weak var presenter: UIViewController?
        private let slide = Slide()

        override init() {
            super.init()
            // Every way a page goes back ends here, cancelled or not: a swipe lifted before
            // UIKit began the transition cannot leave the page stuck.
            slide.finished = { [weak self] cancelled in
                guard let self else { return }
                self.dismissing = false
                self.slide.interactive = nil
                if !cancelled {
                    self.presenter?.view.accessibilityElementsHidden = false
                    self.host = nil
                    self.binding.wrappedValue = false
                }
            }
        }

        func wrapped() -> AnyView {
            AnyView((last ?? AnyView(EmptyView()))
                .environment(\.pageDismiss, PageDismiss { [weak self] in self?.binding.wrappedValue = false })
                .preferredColorScheme(.dark)
                .tint(Theme.main))
        }

        /// Back asked for while the page was still coming in: UIKit ignores a dismissal then, so it
        /// waits for the page to be there. The presenter dismisses it with anything shown over it.
        func dismissWhenPossible(attempts: Int = 0) {
            guard let host, !binding.wrappedValue, !dismissing else { return }
            if host.isBeingPresented || host.isBeingDismissed || host.presentingViewController == nil {
                if attempts < 40 { DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { [weak self] in self?.dismissWhenPossible(attempts: attempts + 1) } }
                return
            }
            dismissing = true
            host.presentingViewController?.dismiss(animated: true)
        }

        func present(from anchor: UIViewController, _ view: AnyView, attempts: Int = 0) {
            guard host == nil else { return }
            // The anchor may not be on screen yet when the page is asked for at launch.
            guard let root = anchor.view.window?.rootViewController else {
                if attempts < 20 { DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { [weak self, weak anchor] in
                    guard let self, let anchor, self.host == nil, self.binding.wrappedValue else { return }
                    self.present(from: anchor, view, attempts: attempts + 1)
                } }
                return
            }
            var top = root
            while let next = top.presentedViewController, !next.isBeingDismissed { top = next }
            let host = UIHostingController(rootView: wrapped())
            host.view.backgroundColor = UIColor(Theme.ground)
            host.overrideUserInterfaceStyle = .dark
            // Over it, not instead of it: a full-screen page takes the view under it away and runs its
            // onAppear again when the page goes (a launch, a load). What is under the page is hidden
            // from the accessibility tree instead, so VoiceOver and taps never reach it.
            host.modalPresentationStyle = .overFullScreen
            host.transitioningDelegate = self
            let edge = UIScreenEdgePanGestureRecognizer(target: self, action: #selector(pan(_:)))
            edge.edges = .left
            host.view.addGestureRecognizer(edge)
            self.host = host
            presenter = top
            top.view.accessibilityElementsHidden = true
            top.present(host, animated: true)
        }

        @objc private func pan(_ gesture: UIScreenEdgePanGestureRecognizer) {
            guard let host, let view = gesture.view else { return }
            let width = max(view.bounds.width, 1)
            let progress = min(max(gesture.translation(in: view).x / width, 0), 1)
            switch gesture.state {
            case .began:
                dismissing = true
                slide.interactive = UIPercentDrivenInteractiveTransition()
                host.presentingViewController?.dismiss(animated: true)
            case .changed:
                slide.interactive?.update(progress)
            case .ended, .cancelled:
                let flick = gesture.velocity(in: view).x > 600
                let finish = gesture.state == .ended && (progress > 0.4 || flick)
                if let interactive = slide.interactive {
                    if finish { interactive.finish() } else { interactive.cancel() }
                } else {
                    // The transition never began: nothing to settle.
                    dismissing = false
                }
            default: break
            }
        }

        func animationController(forPresented presented: UIViewController, presenting: UIViewController, source: UIViewController) -> UIViewControllerAnimatedTransitioning? {
            slide.presenting = true
            return slide
        }

        func animationController(forDismissed dismissed: UIViewController) -> UIViewControllerAnimatedTransitioning? {
            slide.presenting = false
            return slide
        }

        func interactionControllerForDismissal(using animator: UIViewControllerAnimatedTransitioning) -> UIViewControllerInteractiveTransitioning? {
            slide.interactive
        }
    }
}

/// The page comes in from the right while what is under it drifts a little left; going back
/// is the same the other way, and can follow a finger.
private final class Slide: NSObject, UIViewControllerAnimatedTransitioning {
    var presenting = true
    var interactive: UIPercentDrivenInteractiveTransition?
    /// Called when a dismissal ends, with whether it was cancelled.
    var finished: ((Bool) -> Void)?

    func transitionDuration(using context: UIViewControllerContextTransitioning?) -> TimeInterval {
        UIAccessibility.isReduceMotionEnabled ? 0.15 : 0.38
    }

    func animateTransition(using context: UIViewControllerContextTransitioning) {
        let container = context.containerView
        let width = container.bounds.width
        let drift = UIAccessibility.isReduceMotionEnabled ? 0 : -width * 0.28
        guard let from = context.viewController(forKey: .from)?.view, let to = context.viewController(forKey: .to)?.view else {
            context.completeTransition(false)
            return
        }
        let duration = transitionDuration(using: context)
        if presenting {
            container.addSubview(to)
            to.frame = container.bounds.offsetBy(dx: UIAccessibility.isReduceMotionEnabled ? 0 : width, dy: 0)
            to.alpha = UIAccessibility.isReduceMotionEnabled ? 0 : 1
            UIView.animate(withDuration: duration, delay: 0, options: [.curveEaseOut]) {
                to.frame = container.bounds
                to.alpha = 1
                from.transform = CGAffineTransform(translationX: drift, y: 0)
            } completion: { _ in
                from.transform = .identity
                context.completeTransition(!context.transitionWasCancelled)
            }
        } else {
            // Should the view under the page be out of the hierarchy, put it back below.
            if to.superview == nil {
                container.insertSubview(to, belowSubview: from)
                to.frame = container.bounds
            }
            to.transform = CGAffineTransform(translationX: drift, y: 0)
            UIView.animate(withDuration: duration, delay: 0, options: [.curveEaseOut]) {
                from.frame = container.bounds.offsetBy(dx: UIAccessibility.isReduceMotionEnabled ? 0 : width, dy: 0)
                from.alpha = UIAccessibility.isReduceMotionEnabled ? 0 : 1
                to.transform = .identity
            } completion: { _ in
                to.transform = .identity
                let cancelled = context.transitionWasCancelled
                context.completeTransition(!cancelled)
                self.finished?(cancelled)
            }
        }
    }
}
