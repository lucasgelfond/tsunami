import SwiftUI
import UIKit

/// The app's loading indicator: a snake of light running clockwise around a 3 by 3 grid of
/// dots. Core Animation runs it in the system's own process, so it costs the main thread
/// nothing and goes on smoothly while the model answers.
struct Spinner: View {
    var color = Theme.main
    var size: CGFloat = 17
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        DotGrid(color: UIColor(color), pulses: reduceMotion).frame(width: size, height: size)
            .accessibilityElement()
            .accessibilityLabel("Loading")
    }
}

private struct DotGrid: UIViewRepresentable {
    let color: UIColor
    /// All the dots together, for Reduce Motion.
    let pulses: Bool

    func makeUIView(context: Context) -> DotGridView { DotGridView() }
    func updateUIView(_ view: DotGridView, context: Context) { view.show(color: color, pulses: pulses) }
}

private final class DotGridView: UIView {
    private static let lap = 0.95, dim: Float = 0.16
    /// The dots around the middle in the order the light passes them, by column and row.
    private static let way: [(Int, Int)] = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    private let dots = (0..<9).map { _ in CALayer() }
    private var pulses = false

    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        dots.forEach(layer.addSublayer)
    }
    required init?(coder: NSCoder) { fatalError("not from a storyboard") }

    func show(color: UIColor, pulses: Bool) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        dots.forEach { $0.backgroundColor = color.cgColor }
        CATransaction.commit()
        if pulses != self.pulses {
            self.pulses = pulses
            run()
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let dot = bounds.width * 0.244, step = (bounds.width - dot) / 2
        for (index, place) in (Self.way + [(1, 1)]).enumerated() {
            dots[index].frame = CGRect(x: CGFloat(place.0) * step, y: CGFloat(place.1) * step, width: dot, height: dot)
            dots[index].cornerRadius = dot / 2
        }
        CATransaction.commit()
    }

    /// Off screen there is nothing to run; iOS also drops animations while the app is away.
    override func didMoveToWindow() {
        super.didMoveToWindow()
        NotificationCenter.default.removeObserver(self)
        if window == nil {
            dots.forEach { $0.removeAllAnimations() }
        } else {
            NotificationCenter.default.addObserver(self, selector: #selector(run), name: UIApplication.didBecomeActiveNotification, object: nil)
            run()
        }
    }

    @objc private func run() {
        guard window != nil else { return }
        for (index, dot) in dots.enumerated() {
            dot.removeAllAnimations()
            dot.opacity = Self.dim
            let light = CAKeyframeAnimation(keyPath: "opacity")
            light.repeatCount = .infinity
            if pulses {
                light.values = [0.35, 1, 0.35]
                light.duration = 1.6
            } else if index < Self.way.count {
                light.values = [1, Self.dim, Self.dim]
                light.keyTimes = [0, 0.55, 1]
                light.duration = Self.lap
                // Each dot lights an eighth of a lap after the one before it.
                light.timeOffset = Self.lap * (1 - Double(index) / 8)
            } else {
                continue
            }
            dot.add(light, forKey: "light")
        }
    }
}
