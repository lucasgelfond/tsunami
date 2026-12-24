import Foundation

/// A page with a canvas that ran without errors is also tried out, unseen: its start button tapped, the phone tilted, and the
/// picture looked at. A model cannot see what it made. One wrote a whole game whose player ran one way while the trees and
/// coins were put the other: no errors, and nothing on the screen but sky. Plain values only, so that `run.sh unit` tests it;
/// the tapping and the picture are `ArtifactCheck`.
enum PageTrial {
    /// Seconds the page goes on after the tap, tilted one way and the other, before the picture is taken.
    static let seconds = 4
    /// From this share of one colour on, the picture counts as empty. A scene with a plain sky has about half.
    static let emptyFrom = 0.9

    struct Result: Equatable {
        /// The words on what was tapped; empty where there was nothing to tap but the page itself.
        var tapped: String
        /// The share of the picture that is one colour, 0 to 1, and that colour in words.
        var share: Double
        var colour: String
        /// The words the page showed afterwards.
        var text: String
        var isEmpty: Bool { share >= emptyFrom }
    }

    /// What is added to the tool's answer.
    static func answer(_ result: Result) -> String {
        let tap = result.tapped.isEmpty ? "tapped once" : "“\(result.tapped)” tapped"
        let shown = result.text.isEmpty ? "" : " The page's words then: “\(result.text)”."
        guard result.isEmpty else { return " Tried out for \(seconds) s (\(tap), then tilted): the picture has things in it.\(shown)" }
        return " But it was tried out for \(seconds) s (\(tap), then tilted), and \(Int((result.share * 100).rounded(.down)))% of the picture was plain \(result.colour): almost nothing the page builds is in view.\(shown) Find out why and fix it with the action edit: often the player and the camera move one way while things are put the other (a three.js camera looks towards negative z), or things are added far away, too small, or to a group that is moved again."
    }

    /// The colour that covers most of a picture, and its share. `rgba`: 4 bytes a pixel. Colours within a small distance count
    /// as one, so that a light gradient or fog does not hide an empty picture.
    static func mostOfPicture(rgba: [UInt8]) -> (share: Double, colour: String) {
        let count = rgba.count / 4
        guard count > 0 else { return (0, "") }
        var buckets: [Int: Int] = [:]
        for i in 0..<count { buckets[Int(rgba[i * 4] >> 4) << 8 | Int(rgba[i * 4 + 1] >> 4) << 4 | Int(rgba[i * 4 + 2] >> 4), default: 0] += 1 }
        let top = buckets.max { $0.value < $1.value }!.key
        let (r, g, b) = ((top >> 8 & 15) * 16 + 8, (top >> 4 & 15) * 16 + 8, (top & 15) * 16 + 8)
        var near = 0
        for i in 0..<count where abs(Int(rgba[i * 4]) - r) + abs(Int(rgba[i * 4 + 1]) - g) + abs(Int(rgba[i * 4 + 2]) - b) <= 48 { near += 1 }
        return (Double(near) / Double(count), name(r, g, b))
    }

    static func name(_ r: Int, _ g: Int, _ b: Int) -> String {
        let high = max(r, g, b), low = min(r, g, b)
        if high < 40 { return "black" }
        if high - low < 28 { return low > 225 ? "white" : high < 110 ? "dark grey" : "grey" }
        let hue = high == r ? (g - b) * 60 / (high - low) : high == g ? 120 + (b - r) * 60 / (high - low) : 240 + (r - g) * 60 / (high - low)
        let base = switch (hue + 360) % 360 { case 0..<20, 340..<360: "red"; case 20..<45: "orange"; case 45..<70: "yellow"; case 70..<165: "green"; case 165..<255: "blue"; default: "purple" }
        return high < 110 ? "dark " + base : low > 110 ? "light " + base : base
    }

    /// Taps what looks like the start (a button, else something that says so, else the middle of the page) and then tilts. Run
    /// in the page. Motion is granted: the person is asked for it when they play, not here.
    static let script = """
    for (const E of [window.DeviceOrientationEvent, window.DeviceMotionEvent]) { if (E) { try { E.requestPermission = async () => 'granted'; } catch (e) {} } }
    const seen = e => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return r.width > 20 && r.height > 14 && s.visibility !== 'hidden' && s.display !== 'none' && Number(s.opacity) > 0.1; };
    const says = e => /start|play|begin|go!|tap|los/i.test(e.innerText || '');
    const buttons = [...document.querySelectorAll('button, [role=button], a, input[type=button]')].filter(seen);
    const target = buttons.find(says) || buttons[0] || [...document.querySelectorAll('div, span, p, h1, h2')].filter(e => seen(e) && says(e)).pop();
    const at = target ? target.getBoundingClientRect() : { left: 0, top: 0, width: innerWidth, height: innerHeight };
    const on = target || document.elementFromPoint(innerWidth / 2, innerHeight / 2) || document.body;
    const where = { bubbles: true, cancelable: true, clientX: at.left + at.width / 2, clientY: at.top + at.height / 2, pointerId: 1, isPrimary: true };
    for (const kind of ['pointerdown', 'pointerup']) on.dispatchEvent(new PointerEvent(kind, where));
    for (const kind of ['touchstart', 'touchend']) on.dispatchEvent(new Event(kind, { bubbles: true, cancelable: true }));
    on.click ? on.click() : on.dispatchEvent(new MouseEvent('click', where));
    let t = 0;
    const tilt = setInterval(() => {
      t += 1; const e = new Event('deviceorientation'), gamma = 12 * Math.sin(t / 12);
      for (const [k, v] of Object.entries({ alpha: 0, beta: 45, gamma: gamma, absolute: false })) Object.defineProperty(e, k, { value: v });
      window.dispatchEvent(e);
      if (t > 200) clearInterval(tilt);
    }, 33);
    return target ? (target.innerText || target.value || '').trim().replace(/\\s+/g, ' ').slice(0, 40) : '';
    """
    static let words = "return (document.body.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 120);"
}
