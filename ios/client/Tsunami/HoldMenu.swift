import SwiftUI

/// One choice in a held row's menu.
struct HoldItem {
    let title: String
    var glyph: Glyph?
    var color = Theme.text
    let action: () -> Void
}

extension View {
    /// A row that can be tapped, and held for the menu its container draws.
    func holdable(_ id: String, held: Binding<String?>, tap: @escaping () -> Void = {}) -> some View {
        contentShape(Rectangle())
            .onTapGesture(perform: tap)
            .onLongPressGesture(minimumDuration: 0.35) {
                UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                withAnimation(.snappy(duration: 0.18)) { held.wrappedValue = id }
            }
            .anchorPreference(key: HeldRow.self, value: .bounds) { id == held.wrappedValue ? $0 : nil }
            .accessibilityAddTraits(.isButton)
    }

    /// The held row's menu, `drop` below its top (above it where the screen ends) and `left`
    /// of its leading edge.
    func holdMenu(_ held: Binding<String?>, width: CGFloat, left: CGFloat, drop: CGFloat, items: @escaping (String) -> [HoldItem]) -> some View {
        overlayPreferenceValue(HeldRow.self) { anchor in
            GeometryReader { proxy in
                if let id = held.wrappedValue, let anchor {
                    HoldMenu(items: items(id), width: width) { withAnimation(.snappy(duration: 0.15)) { held.wrappedValue = nil } }
                        .modifier(Placed(row: proxy[anchor], left: left, drop: drop, limit: proxy.size.height, close: {
                            withAnimation(.snappy(duration: 0.15)) { held.wrappedValue = nil }
                        }))
                }
            }
        }
    }
}

private struct Placed: ViewModifier {
    let row: CGRect
    let left: CGFloat
    let drop: CGFloat
    let limit: CGFloat
    let close: () -> Void
    @State private var height: CGFloat = 97

    func body(content: Content) -> some View {
        let top = row.minY + drop
        ZStack(alignment: .topLeading) {
            Color.clear.contentShape(Rectangle()).onTapGesture(perform: close).accessibilityHidden(true)
            content
                .background(GeometryReader { proxy in Color.clear.onAppear { height = proxy.size.height } })
                .offset(x: row.minX + left, y: top + height < limit ? top : row.minY - height - 6)
                .transition(.scale(scale: 0.94, anchor: .topLeading).combined(with: .opacity))
                .accessibilityAddTraits(.isModal)
                .accessibilityAction(.escape, close)
        }
    }
}

private struct HoldMenu: View {
    let items: [HoldItem]
    let width: CGFloat
    let close: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(items.enumerated()), id: \.offset) { index, item in
                Button {
                    if item.color == Theme.red { Haptics.warning() } else { Haptics.tick() }
                    close()
                    item.action()
                } label: {
                    HStack {
                        Text(item.title)
                        Spacer(minLength: 8)
                        if let glyph = item.glyph { GlyphIcon(glyph, size: 19) }
                    }
                    .scaled(16)
                    .foregroundStyle(item.color)
                    .padding(.horizontal, 16)
                    .frame(height: 48)
                    .overlay(alignment: .top) { if index > 0 { RowLine(leading: 16) } }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .frame(width: width)
        .background(Theme.menu, in: RoundedRectangle(cornerRadius: 16))
        .shadow(color: Theme.shadow, radius: 20, y: 12)
    }
}

/// A button that looks the same when it is off: its label says so itself.
struct Bare: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.opacity(configuration.isPressed ? 0.6 : 1)
    }
}

/// Where the held row is.
private struct HeldRow: PreferenceKey {
    static var defaultValue: Anchor<CGRect>? { nil }
    static func reduce(value: inout Anchor<CGRect>?, nextValue: () -> Anchor<CGRect>?) { value = value ?? nextValue() }
}
