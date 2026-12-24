import SwiftUI

/// Who made a model, for its logo: from the architecture its file declares, or from the
/// name where makers share one (Nanbeige is a llama).
enum Maker: String {
    case qwen, liquid, thinkingmachines, nanbeige, meta, gemma, nvidia, deepseek, glm

    init?(of name: String) {
        let name = name.lowercased()
        let known: [(String, Maker)] = [
            ("nanbeige", .nanbeige), ("qwen", .qwen), ("inkling", .thinkingmachines), ("caveling", .thinkingmachines), ("lfm", .liquid),
            ("gemma", .gemma), ("nemotron", .nvidia), ("muse", .meta), ("deepseek", .deepseek), ("glm", .glm), ("llama", .meta),
        ]
        guard let maker = known.first(where: { name.contains($0.0) })?.1 else { return nil }
        self = maker
    }

    /// Pictures that fill their tile; the others are drawn on it.
    var fills: Bool { self == .thinkingmachines || self == .nanbeige }
}

/// The maker's logo on its tile; for an unknown maker, the name's first letter.
struct MakerLogo: View {
    /// The model's names, the repository's included.
    let name: String
    var size: CGFloat = 32

    var body: some View {
        let maker = Maker(of: name)
        ZStack {
            if let maker {
                Image("Makers/\(maker.rawValue)").renderingMode(maker == .liquid ? .template : .original).resizable().scaledToFit()
                    .frame(width: maker.fills ? size : size * 0.66, height: maker.fills ? size : size * 0.66)
                    .foregroundStyle(Theme.main)
            } else {
                Text(name.prefix(1).uppercased()).font(.system(size: size * 0.45, weight: .semibold)).foregroundStyle(Theme.figure)
            }
        }
        .frame(width: size, height: size)
        .background(maker == nil ? Theme.button : maker == .qwen || maker == .deepseek || maker == .glm ? Theme.main : Theme.ground)
        .clipShape(RoundedRectangle(cornerRadius: size * 0.28))
        .accessibilityHidden(true)
    }
}
