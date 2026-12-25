import SwiftUI

/// The design's line icons, on its 24-point grid.
enum Glyph: String {
    case menu = "M4 7h16M4 12h16M4 17h10"
    case search = "M4.5 11a6.5 6.5 0 1 0 13 0a6.5 6.5 0 1 0 -13 0M16 16l4.5 4.5"
    case close = "M7 7l10 10M17 7L7 17"
    case back = "M20 12H4M10 6l-6 6 6 6"
    case plus = "M12 5v14M5 12h14"
    case more = "M5 12h.01M12 12h.01M19 12h.01"
    case send = "M12 18V6M7 11l5-5 5 5"
    case tick = "M5 12.5l4.5 4.5L19 7.5"
    case down = "M6 10l6 6 6-6"
    case up = "M6 14l6-6 6 6"
    case forward = "M9 6l6 6-6 6"
    case chat = "M20 11.5a7.5 7.5 0 0 1-10.9 6.7L4.5 19.5l1.4-4.2A7.5 7.5 0 1 1 20 11.5z"
    case pin = "M9 4h6l-1 6 3 3H7l3-3zM12 13v7"
    case trash = "M5 7h14M10 7V4.5h4V7M7 7l.8 12.5h8.4L17 7"
    case clock = "M3.5 12a8.5 8.5 0 1 0 17 0a8.5 8.5 0 1 0 -17 0M12 7.5V12l3 2"
    case add = "M2.5 12a9.5 9.5 0 1 0 19 0a9.5 9.5 0 1 0 -19 0M12 8v8M8 12h8"
    case download = "M2.5 12a9.5 9.5 0 1 0 19 0a9.5 9.5 0 1 0 -19 0M12 7.5v8.5M8.5 12.5L12 16l3.5-3.5"
    case fetch = "M12 4v11M7.5 11l4.5 4.5 4.5-4.5M5 19.5h14"
    case done = "M2.5 12a9.5 9.5 0 1 0 19 0a9.5 9.5 0 1 0 -19 0M8 12.3l2.8 2.8L16 9.6"
    case camera = "M4 8h3.5L9 5.5h6L16.5 8H20v11H4zM8.6 13a3.4 3.4 0 1 0 6.8 0a3.4 3.4 0 1 0 -6.8 0"
    case photo = "M6.5 5h11a2.5 2.5 0 0 1 2.5 2.5v9a2.5 2.5 0 0 1 -2.5 2.5h-11a2.5 2.5 0 0 1 -2.5 -2.5v-9a2.5 2.5 0 0 1 2.5 -2.5zM7.5 10a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0 -3 0M5 17l4.5-4 3 2.5L16 12l4 4"
    case code = "M8.5 8l-4 4 4 4M15.5 8l4 4-4 4"
    case copy = "M10 8h7a2 2 0 0 1 2 2v7a2 2 0 0 1 -2 2h-7a2 2 0 0 1 -2 -2v-7a2 2 0 0 1 2 -2zM5 15V6.5A1.5 1.5 0 0 1 6.5 5H15"
    case globe = "M3.5 12a8.5 8.5 0 1 0 17 0a8.5 8.5 0 1 0 -17 0M3.5 12h17M12 3.5c5 5.5 5 11.5 0 17M12 3.5c-5 5.5-5 11.5 0 17"
    case page = "M6.5 5h11a2.5 2.5 0 0 1 2.5 2.5v9a2.5 2.5 0 0 1 -2.5 2.5h-11a2.5 2.5 0 0 1 -2.5 -2.5v-9a2.5 2.5 0 0 1 2.5 -2.5zM4 9.5h16"
    case gear = "M9 12a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1 -2.8 2.8l-.1-.1a1.7 1.7 0 0 0 -1.8-.3a1.7 1.7 0 0 0 -1 1.5V21a2 2 0 1 1 -4 0v-.1a1.7 1.7 0 0 0 -1.1-1.5a1.7 1.7 0 0 0 -1.8.3l-.1.1a2 2 0 1 1 -2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8a1.7 1.7 0 0 0 -1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1a1.7 1.7 0 0 0 -.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5a1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0 -.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0 -1.5 1z"
    case info = "M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0M12 11v5M12 7.6v.1"
    case chevronBack = "M15 5l-7 7 7 7"
    case file = "M7 3.5h7l4 4V20.5H7zM14 3.5v4h4"
}

/// One of them, `size` points across.
struct GlyphIcon: View {
    let glyph: Glyph
    var size: CGFloat = 22
    /// The line's width on the 24-point drawing.
    var line: CGFloat = 1.8
    init(_ glyph: Glyph, size: CGFloat = 22, line: CGFloat = 1.8) {
        self.glyph = glyph
        self.size = size
        self.line = line
    }
    var body: some View {
        GlyphShape(glyph: glyph)
            .stroke(style: StrokeStyle(lineWidth: line * size / 24, lineCap: .round, lineJoin: .round))
            .frame(width: size, height: size)
            .accessibilityHidden(true)
    }
}

private struct GlyphShape: Shape {
    let glyph: Glyph
    func path(in rect: CGRect) -> Path {
        Self.parse(glyph.rawValue).applying(CGAffineTransform(scaleX: rect.width / 24, y: rect.height / 24))
    }



    /// The SVG path commands these icons use, with circular arcs only.
    private static func parse(_ text: String) -> Path {
        var path = Path(), at = CGPoint.zero, start = CGPoint.zero, command: Character = "M"
        var scanner = Numbers(text)
        while let next = scanner.command(after: command) {
            command = next
            let relative = command.isLowercase
            func point() -> CGPoint {
                let x = scanner.number(), y = scanner.number()
                return relative ? CGPoint(x: at.x + x, y: at.y + y) : CGPoint(x: x, y: y)
            }
            switch command.lowercased() {
            case "m":
                at = point()
                start = at
                path.move(to: at)
                command = relative ? "l" : "L"
            case "l":
                at = point()
                path.addLine(to: at)
            case "h":
                let x = scanner.number()
                at.x = relative ? at.x + x : x
                path.addLine(to: at)
            case "v":
                let y = scanner.number()
                at.y = relative ? at.y + y : y
                path.addLine(to: at)
            case "c":
                let near = point(), far = point()
                at = point()
                path.addCurve(to: at, control1: near, control2: far)
            case "a":
                let radius = scanner.number()
                _ = (scanner.number(), scanner.number())
                let large = scanner.number() != 0, sweep = scanner.number() != 0
                let end = point()
                arc(&path, from: at, to: end, radius: radius, large: large, sweep: sweep)
                at = end
            default:
                path.closeSubpath()
                at = start
            }
        }
        return path
    }

    private static func arc(_ path: inout Path, from a: CGPoint, to b: CGPoint, radius: CGFloat, large: Bool, sweep: Bool) {
        let dx = b.x - a.x, dy = b.y - a.y, chord = hypot(dx, dy)
        let r = max(radius, chord / 2), height = sqrt(max(r * r - chord * chord / 4, 0))
        let side: CGFloat = large == sweep ? -1 : 1
        let center = CGPoint(x: (a.x + b.x) / 2 - side * height * dy / chord, y: (a.y + b.y) / 2 + side * height * dx / chord)
        let from = atan2(a.y - center.y, a.x - center.x), to = atan2(b.y - center.y, b.x - center.x)
        path.addArc(center: center, radius: r, startAngle: .radians(from), endAngle: .radians(to), clockwise: !sweep)
    }

    private struct Numbers {
        private let text: [Character]
        private var index = 0
        init(_ text: String) { self.text = Array(text) }

        private mutating func skip() { while index < text.count, text[index] == " " || text[index] == "," { index += 1 } }
        /// The next command letter, or `last` again where numbers follow without one.
        mutating func command(after last: Character) -> Character? {
            skip()
            guard index < text.count else { return nil }
            guard text[index].isLetter else { return last }
            index += 1
            return text[index - 1]
        }
        mutating func number() -> CGFloat {
            skip()
            let from = index
            var dotted = false
            while index < text.count {
                let c = text[index]
                if c == "." { if dotted { break } else { dotted = true } } else if c == "-" { if index > from { break } } else if !c.isNumber { break }
                index += 1
            }
            return CGFloat(Double(String(text[from..<index])) ?? 0)
        }
    }
}
