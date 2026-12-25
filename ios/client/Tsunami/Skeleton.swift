import SwiftUI

/// Stands where a figure will be until it is known: its size, with a light passing over it.
struct Skeleton: View {
    let width: CGFloat?
    let height: CGFloat
    var radius: CGFloat = 6
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var passed = false

    var body: some View {
        RoundedRectangle(cornerRadius: radius).fill(Theme.button)
            .overlay {
                if !reduceMotion {
                    GeometryReader { proxy in
                        LinearGradient(colors: [.clear, .white.opacity(0.1), .clear], startPoint: .leading, endPoint: .trailing)
                            .offset(x: passed ? proxy.size.width : -proxy.size.width)
                    }
                    .onAppear { withAnimation(.linear(duration: 1.4).repeatForever(autoreverses: false)) { passed = true } }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: radius))
            .frame(width: width, height: height)
            .accessibilityHidden(true)
    }
}
