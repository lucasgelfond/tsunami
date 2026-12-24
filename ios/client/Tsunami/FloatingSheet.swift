import SwiftUI

/// A sheet that floats over the dimmed chat, as tall as what it holds. Tapping beside it or
/// pulling it down closes it.
struct FloatingSheet<Content: View>: View {
    @Binding var isPresented: Bool
    /// What is free under the content.
    var bottom: CGFloat = 34
    var sides: CGFloat = 12
    @ViewBuilder let content: Content

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pulled: CGFloat = 0

    private func close() { withAnimation(.snappy(duration: 0.28)) { isPresented = false } }

    var body: some View {
        ZStack(alignment: .bottom) {
            if isPresented {
                Theme.scrim
                    .ignoresSafeArea()
                    .onTapGesture(perform: close)
                    .accessibilityHidden(true)
                    .transition(.opacity)
                VStack(spacing: 0) {
                    Capsule().fill(Theme.ring).frame(width: 36, height: 5)
                        .padding(.top, 10).padding(.bottom, 6)
                        .frame(maxWidth: .infinity)
                        .contentShape(Rectangle())
                        .accessibilityHidden(true)
                    content
                }
                .padding(.horizontal, sides)
                .padding(.bottom, bottom)
                .frame(maxWidth: .infinity)
                .background(Theme.sheet, in: RoundedRectangle(cornerRadius: 40))
                .padding(8)
                .offset(y: pulled)
                .gesture(
                    DragGesture(minimumDistance: 8, coordinateSpace: .global)
                        .onChanged { pulled = max($0.translation.height, $0.translation.height / 8) }
                        .onEnded { drag in
                            if drag.translation.height > 90 || drag.predictedEndTranslation.height > 220 { close() }
                            withAnimation(.snappy(duration: 0.25)) { pulled = 0 }
                        }
                )
                .transition(reduceMotion ? .opacity : .move(edge: .bottom))
                .accessibilityAddTraits(.isModal)
                .accessibilityAction(.escape, close)
            }
        }
        .ignoresSafeArea(edges: .bottom)
        .animation(.snappy(duration: 0.3), value: isPresented)
    }
}
