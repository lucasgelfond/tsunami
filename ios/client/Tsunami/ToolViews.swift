import SwiftUI

/// Asks before a tool is used, showing exactly what it will do.
struct ToolQuestion: View {
    let use: ToolUse
    let answer: (ChatStore.ToolAnswer) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 12) {
                GlyphIcon(use.tool.glyph, size: 20)
                Text(use.question).scaled(16, .semibold).lineLimit(2).frame(minHeight: 25)
            }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isHeader)
            if use.detailIsCode, !use.detail.isEmpty {
                // All of it can be read: what does not fit scrolls.
                ViewThatFits(in: .vertical) {
                    code
                    ScrollView { code }
                }
                .frame(maxHeight: 260)
                .background(Theme.inset, in: RoundedRectangle(cornerRadius: 12))
                .padding(.top, 12)
            } else if !use.detail.isEmpty {
                Text(use.detail).scaled(15).foregroundStyle(Theme.figure).padding(.leading, 32).padding(.top, 8)
            }
            HStack(spacing: 8) {
                button("Allow once", white: true) { answer(.once) }
                button("Always allow") { answer(.always) }
                button("No", wide: false) { answer(.no) }
            }
            .padding(.top, 14)
        }
        .foregroundStyle(Theme.text)
        .padding(16)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 22))
    }

    private var code: some View {
        ScrollView(.horizontal) {
            Text(use.detail).scaled(13, design: .monospaced).lineSpacing(5).textSelection(.enabled)
                .fixedSize()
                .padding(.horizontal, 14)
                .padding(.vertical, 13)
        }
    }

    private func button(_ title: String, white: Bool = false, wide: Bool = true, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title).scaled(15, .semibold).foregroundStyle(white ? Theme.onMain : Theme.text)
                .padding(.horizontal, wide ? 0 : 16)
                .frame(maxWidth: wide ? .infinity : nil)
                .frame(height: 44)
                .background(white ? Theme.main : Theme.button, in: Capsule())
        }
        .buttonStyle(Bare())
    }
}

/// What each tool may do: ask first, always, or never.
struct ToolLevelsView: View {
    @Environment(\.pageDismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var levels = Dictionary(uniqueKeysWithValues: LocalTool.allCases.map { ($0, $0.level) })
    @Namespace private var chosen

    var body: some View {
        VStack(spacing: 4) {
            PageHeader(title: "Tools") { dismiss() }.padding(.top, -4)
            VStack(spacing: 0) {
                ForEach(LocalTool.allCases, id: \.self) { tool in
                    if tool != .search { RowLine() }
                    VStack(alignment: .leading, spacing: 10) {
                        HStack(spacing: 12) {
                            GlyphIcon(tool.glyph, size: 19)
                            Text(tool.title).scaled(16).frame(height: 21)
                        }
                        choice(of: tool)
                    }
                    .padding(.vertical, 14)
                    .accessibilityElement(children: .contain)
                    .accessibilityLabel(tool.title)
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 4)
            .padding(.bottom, 6)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 20))
            .padding(.horizontal, 20)
            Spacer(minLength: 0)
        }
        .foregroundStyle(Theme.text)
        .background(Theme.ground.ignoresSafeArea())
    }

    private func choice(of tool: LocalTool) -> some View {
        HStack(spacing: 2) {
            ForEach(LocalTool.Level.allCases, id: \.self) { level in
                let on = levels[tool] == level
                Button {
                    Haptics.tick()
                    tool.level = level
                    withAnimation(reduceMotion ? nil : .snappy(duration: 0.25)) { levels[tool] = level }
                } label: {
                    Text(level.rawValue.capitalized).scaled(15, .semibold)
                        .foregroundStyle(on ? Theme.onMain : Theme.choice)
                        .frame(maxWidth: .infinity)
                        .frame(height: 40)
                        .background { if on { RoundedRectangle(cornerRadius: 10).fill(Theme.main).matchedGeometryEffect(id: tool, in: chosen) } }
                        .contentShape(Rectangle())
                }
                .buttonStyle(Bare())
                .accessibilityAddTraits(on ? .isSelected : [])
            }
        }
        .padding(3)
        .background(Theme.inset, in: RoundedRectangle(cornerRadius: 13))
    }
}
