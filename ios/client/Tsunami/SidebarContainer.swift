import SwiftUI
import UIKit

/// The sidebar under the chat. Dragging right anywhere moves the whole chat aside with the
/// finger; a flick, or letting go past halfway, opens it.
struct SidebarContainer<Side: View, Main: View>: View {
    @Binding var isOpen: Bool
    /// Another view is over the chat: the drag is not for the sidebar.
    var isCovered: Bool
    let side: Side
    let main: Main

    static var width: CGFloat { ChatSidebarView.width }

    @State private var x: CGFloat = 0
    /// The sidebar exists only while some of it shows: a reply being written changes its list.
    @State private var isShown = false
    @State private var live = Live()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// Where the chat is on screen this moment, which a drag that catches it starts from.
    final class Live { var x: CGFloat = 0, from: CGFloat = 0 }

    init(isOpen: Binding<Bool>, isCovered: Bool, @ViewBuilder side: () -> Side, @ViewBuilder main: () -> Main) {
        _isOpen = isOpen
        self.isCovered = isCovered
        self.side = side()
        self.main = main()
    }

    var body: some View {
        ZStack(alignment: .leading) {
            if isShown {
                side
                    .frame(width: Self.width)
                    .modifier(Under(x: x))
                    .accessibilityHidden(!isOpen)
            }
            main
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Theme.chat.ignoresSafeArea())
                .allowsHitTesting(!isOpen)
                .accessibilityHidden(isOpen)
                .modifier(Over(x: x, live: live))
                .overlay {
                    if isOpen {
                        // The chat's edge: a tap puts it back.
                        Color.clear.contentShape(Rectangle()).offset(x: Self.width)
                            .onTapGesture { settle(open: false) }
                            .accessibilityLabel("Close sidebar")
                            .accessibilityAddTraits(.isButton)
                    }
                }
        }
        .background(Theme.ground.ignoresSafeArea())
        .gesture(Drag(isOpen: isOpen, isCovered: isCovered, began: began, moved: moved, ended: ended))
        .onAppear {
            x = isOpen ? Self.width : 0
            isShown = isOpen
        }
        .onChange(of: isOpen) { _, open in
            if x != (open ? Self.width : 0) { settle(open: open) }
        }
    }

    private func began() {
        live.from = live.x
        show()
    }

    /// The sidebar starts to open, however it was asked to: the keyboard goes.
    private func show() {
        guard !isShown else { return }
        isShown = true
        UIApplication.shared.hideKeyboard()
    }

    private func moved(_ distance: CGFloat) {
        let to = max(live.from + distance, 0)
        var direct = Transaction(animation: nil)
        direct.disablesAnimations = true
        withTransaction(direct) { x = to > Self.width ? Self.width + (to - Self.width) * 0.2 : to }
    }

    /// `speed` in points a second. A flick decides by its direction.
    private func ended(_ speed: CGFloat) {
        settle(open: abs(speed) > 350 ? speed > 0 : live.x > Self.width / 2, speed: speed)
    }

    private func settle(open: Bool, speed: CGFloat = 0) {
        if open { show() }
        let target = open ? Self.width : 0, left = target - live.x
        // Faster than this it would overshoot, which a spring without bounce still does.
        let push = abs(left) > 1 ? min(max(speed / left, 0), 12) : 0
        withAnimation(reduceMotion ? .easeOut(duration: 0.15) : .interpolatingSpring(duration: 0.3, bounce: 0, initialVelocity: push)) {
            x = target
        } completion: {
            if x == 0, !isOpen, live.x == 0 { isShown = false }
        }
        if isOpen != open { isOpen = open }
    }

    /// The chat: aside by `x`, dimmed as it goes.
    private struct Over: ViewModifier, Animatable {
        var x: CGFloat
        let live: Live
        var animatableData: CGFloat {
            get { x }
            set { x = newValue }
        }
        func body(content: Content) -> some View {
            live.x = x
            let part = min(max(x / SidebarContainer.width, 0), 1)
            let shape = RoundedRectangle(cornerRadius: part > 0 ? 44 : 0, style: .continuous)
            return content
                .overlay { Theme.chat.opacity(0.4 * part).ignoresSafeArea().allowsHitTesting(false) }
                .mask { shape.ignoresSafeArea() }
                .overlay { if part > 0 { shape.stroke(Theme.inset, lineWidth: 1).ignoresSafeArea().allowsHitTesting(false) } }
                .offset(x: x)
        }
    }

    /// The sidebar: in from 40 points to the left.
    private struct Under: ViewModifier, Animatable {
        var x: CGFloat
        var animatableData: CGFloat {
            get { x }
            set { x = newValue }
        }
        func body(content: Content) -> some View {
            content.offset(x: -40 * (1 - min(max(x / SidebarContainer.width, 0), 1))).opacity(x > 0 ? 1 : 0)
        }
    }
}

/// A sideways drag, from its first points. Scrolling waits for it to fail, which an up or
/// down drag does as soon.
private struct Drag: UIGestureRecognizerRepresentable {
    let isOpen: Bool
    let isCovered: Bool
    let began: () -> Void
    let moved: (CGFloat) -> Void
    let ended: (CGFloat) -> Void

    func makeUIGestureRecognizer(context: Context) -> SidewaysDrag {
        let drag = SidewaysDrag()
        drag.delegate = context.coordinator
        return drag
    }

    func updateUIGestureRecognizer(_ drag: SidewaysDrag, context: Context) {
        drag.leftToo = isOpen
        drag.isEnabled = !isCovered
    }

    func handleUIGestureRecognizerAction(_ drag: SidewaysDrag, context: Context) {
        switch drag.state {
        case .began:
            began()
            moved(drag.distance)
        case .changed: moved(drag.distance)
        case .ended: ended(drag.speed)
        case .cancelled: ended(0)
        default: break
        }
    }

    func makeCoordinator(converter: CoordinateSpaceConverter) -> Coordinator { Coordinator() }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        func gestureRecognizer(_ recognizer: UIGestureRecognizer, shouldBeRequiredToFailBy other: UIGestureRecognizer) -> Bool {
            other is UIPanGestureRecognizer && other.view is UIScrollView
        }
    }
}

/// Begins after 4 points, where a pan takes about 10.
private final class SidewaysDrag: UIGestureRecognizer {
    /// Whether it may begin to the left as well.
    var leftToo = false
    private(set) var distance: CGFloat = 0
    /// Points a second, of the last moments.
    private(set) var speed: CGFloat = 0

    private var finger: UITouch?
    private var start = CGPoint.zero
    private var last: (x: CGFloat, at: TimeInterval) = (0, 0)

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent) {
        guard finger == nil, touches.count == 1, let touch = touches.first else {
            // A second finger: not this drag.
            if state == .possible { state = .failed } else { touches.forEach { ignore($0, for: event) } }
            return
        }
        finger = touch
        start = touch.location(in: view)
        last = (start.x, touch.timestamp)
        (distance, speed) = (0, 0)
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent) {
        guard let finger, touches.contains(finger) else { return }
        let at = finger.location(in: view)
        let passed = finger.timestamp - last.at
        if passed > 0 { speed = 0.5 * speed + 0.5 * (at.x - last.x) / passed }
        last = (at.x, finger.timestamp)
        let (dx, dy) = (at.x - start.x, at.y - start.y)
        if state == .possible {
            guard max(abs(dx), abs(dy)) >= 4 else { return }
            guard abs(dx) > abs(dy), leftToo || dx > 0, !isTaken(start) else { return state = .failed }
            state = .began
        } else {
            distance = dx
            state = .changed
        }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent) {
        guard let finger, touches.contains(finger) else { return }
        // Held still before it was let go: not a flick.
        if finger.timestamp - last.at > 0.08 { speed = 0 }
        state = state == .possible ? .failed : .ended
    }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent) { state = state == .possible ? .failed : .cancelled }
    override func reset() { finger = nil }

    /// Code that scrolls sideways keeps its drags, and so does selected text.
    private func isTaken(_ point: CGPoint) -> Bool {
        var touched = view?.hitTest(point, with: nil)
        while let at = touched, at !== view {
            if let scroll = at as? UIScrollView, scroll.contentSize.width > scroll.bounds.width + 1 { return true }
            if let text = at as? UITextView, text.selectedRange.length > 0 { return true }
            touched = at.superview
        }
        return false
    }
}

extension UIApplication {
    func hideKeyboard() { sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil) }
}
