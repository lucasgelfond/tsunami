import XCTest

/// Types on the on-screen keyboard like a person: quick, uneven, now and then a slip on a neighbouring key that is
/// deleted again. Keys are tapped by position, never typeText: on a real iPhone typeText sends hardware-keyboard
/// presses, and iOS hides the on-screen keyboard and shows it again every few letters.
///
/// A run of keys on one keyboard layout is sent as one event with a tap every ~100 ms. `XCUICoordinate.tap()` waits for
/// the app to settle after every tap, about a second a key while a model loads. The event classes are not public API;
/// they are used in the test runner only, never in the app, and without them each key is tapped the slow way.
final class KeyTyper {
    private let app: XCUIApplication
    private var random = SeededRandom(seed: 7)
    private var keys: [String: CGPoint] = [:]

    init(app: XCUIApplication) { self.app = app }

    private static let neighbours: [Character: String] = [
        "a": "s", "s": "ad", "d": "sf", "e": "wr", "r": "et", "t": "ry", "i": "uo", "o": "ip", "n": "bm",
        "m": "n", "h": "gj", "l": "k", "c": "xv", "g": "fh", "u": "yi", "w": "qe", "y": "tu", "k": "jl",
    ]

    func type(_ message: String) {
        let characters = Array(message)
        var index = 0
        while index < characters.count {
            show(characters[index])
            var taps: [(CGPoint, Double)] = []
            var shifted = keys["Q"] != nil
            let letters = shifted || keys["q"] != nil
            while index < characters.count {
                let character = characters[index]
                if letters, character.isLetter || character == " " {
                    guard let point = character == " " ? keys["space"] : letter(character) else { break }
                    if character.isLetter, character.isUppercase != shifted, let shift = keys["shift"] { taps.append((shift, 0.14)) }
                    // A slip inside a plain word, seen and deleted at once.
                    if character.isLowercase, index > 0, characters[index - 1].isLowercase, random.next(below: 100) < 4,
                       let near = Self.neighbours[character], let wrong = letter(near[near.index(near.startIndex, offsetBy: random.next(below: near.count))]),
                       let delete = keys["delete"] {
                        taps.append((wrong, 0.22 + jitter(120)))
                        taps.append((delete, 0.12))
                    }
                    if character.isLetter { shifted = false }
                    taps.append((point, (character == " " ? 0.11 : 0.09) + jitter(60)))
                } else if !letters, character != " ", let point = symbol(character) {
                    taps.append((point, 0.13 + jitter(60)))
                } else if !letters, character == " ", let point = keys["space"] {
                    // After a space the keyboard may go back to letters by itself: look again.
                    taps.append((point, 0.12)); index += 1
                    break
                } else { break }
                index += 1
            }
            if taps.isEmpty {
                print("REVIEW-TYPING no key for \"\(characters[index])\" among \(keys.keys.sorted())")
                app.typeText(String(characters[index])); index += 1
            } else { send(taps) }
        }
    }

    private func jitter(_ milliseconds: Int) -> Double { Double(random.next(below: milliseconds)) / 1000 }
    /// A letter's key; its place is the same in both cases.
    private func letter(_ character: Character) -> CGPoint? { keys[character.lowercased()] ?? keys[character.uppercased()] }

    /// Bring up the layout that has `character`, and read its keys.
    private func show(_ character: Character) {
        func there() -> Bool {
            character == " " ? keys["space"] != nil : character.isLetter ? letter(character) != nil : symbol(character) != nil
        }
        read()
        if there() { return }
        // From letters: "more" to numbers, then "shift" to symbols. From numbers or symbols, "shift" goes to the other, "more" to letters.
        let onLetters = keys["q"] != nil || keys["Q"] != nil
        for toggle in onLetters ? ["more", "shift", "more"] : character.isLetter ? ["more"] : ["shift", "more", "more"] {
            if let point = keys[toggle] { send([(point, 0.2)]) }
            read()
            if there() { return }
        }
    }
    /// Some symbols' keys are named in words.
    private static let names: [Character: String] = ["%": "percent", "&": "ampersand", "$": "dollar", "#": "number sign", "+": "plus", "=": "equals"]
    private func symbol(_ character: Character) -> CGPoint? { keys[String(character)] ?? Self.names[character].flatMap { keys[$0] } }

    /// The keys on screen and where they are, in one snapshot.
    private func read() {
        keys = [:]
        guard let snapshot = try? app.keyboards.firstMatch.snapshot() else { return }
        func walk(_ node: XCUIElementSnapshot) {
            if node.elementType == .key || node.elementType == .button {
                for name in [node.label, node.identifier] where !name.isEmpty && keys[name] == nil {
                    keys[name] = CGPoint(x: node.frame.midX, y: node.frame.midY)
                }
            }
            node.children.forEach(walk)
        }
        walk(snapshot)
    }

    /// Tap each point, then wait its seconds before the next.
    private func send(_ taps: [(CGPoint, Double)]) {
        let began = Date()
        if TapEvent.send(taps) {
            // The call can return before the last tap has been made.
            let whole = taps.reduce(0) { $0 + max($1.1, 0.06) }
            Thread.sleep(forTimeInterval: max(0.05, whole + 0.1 - Date().timeIntervalSince(began)))
        } else {
            for (point, _) in taps { app.coordinate(withNormalizedOffset: .zero).withOffset(CGVector(dx: point.x, dy: point.y)).tap() }
        }
    }
}

/// Several taps in one synthesized event.
private enum TapEvent {
    private typealias InitPath = @convention(c) (AnyObject, Selector, CGPoint, Double) -> Unmanaged<AnyObject>?
    private typealias InitRecord = @convention(c) (AnyObject, Selector, NSString) -> Unmanaged<AnyObject>?
    private typealias Lift = @convention(c) (AnyObject, Selector, Double) -> Void
    private typealias Synthesize = @convention(c) (AnyObject, Selector, UnsafeMutablePointer<NSError?>?) -> Bool

    private static func make(_ name: String) -> AnyObject? {
        (NSClassFromString(name) as AnyObject?)?.perform(NSSelectorFromString("alloc"))?.takeUnretainedValue()
    }
    private static func method<T>(_ object: AnyObject, _ name: String, as type: T.Type) -> (Selector, T)? {
        let selector = NSSelectorFromString(name)
        guard let found = class_getInstanceMethod(object_getClass(object), selector) else { return nil }
        return (selector, unsafeBitCast(method_getImplementation(found), to: type))
    }

    static func send(_ taps: [(CGPoint, Double)]) -> Bool {
        guard let blank = make("XCSynthesizedEventRecord"), let (start, startRecord) = method(blank, "initWithName:", as: InitRecord.self),
              let record = startRecord(blank, start, "typing")?.takeUnretainedValue(),
              let (go, synthesize) = method(record, "synthesizeWithError:", as: Synthesize.self) else { return false }
        var time = 0.0
        for (point, gap) in taps {
            guard let raw = make("XCPointerEventPath"), let (touch, startPath) = method(raw, "initForTouchAtPoint:offset:", as: InitPath.self),
                  let path = startPath(raw, touch, point, time)?.takeUnretainedValue(),
                  let (up, lift) = method(path, "liftUpAtOffset:", as: Lift.self) else { return false }
            lift(path, up, time + 0.04)
            _ = record.perform(NSSelectorFromString("addPointerEventPath:"), with: path)
            time += max(gap, 0.06)
        }
        var error: NSError?
        let sent = synthesize(record, go, &error)
        if !sent { print("REVIEW-TYPING event failed: \(error?.localizedDescription ?? "no reason given")") }
        return sent
    }
}

/// A small seeded generator, so the typing is uneven but the same on every run.
struct SeededRandom {
    private var state: UInt64
    init(seed: UInt64) { state = seed &+ 0x9E3779B97F4A7C15 }
    mutating func next(below bound: Int) -> Int {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Int((state >> 33) % UInt64(max(bound, 1)))
    }
}
