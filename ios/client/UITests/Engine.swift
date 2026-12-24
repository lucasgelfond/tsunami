import XCTest

/// Where the stand-in of this run answers. `run.sh` gives each run ports of its own (TSUNAMI_ENGINE_PORT, passed on by the
/// runner as TEST_RUNNER_TSUNAMI_ENGINE_PORT), so two runs can test at once; with none, the first ones.
enum Engine {
    static let port: Int = Int(ProcessInfo.processInfo.environment["TSUNAMI_ENGINE_PORT"] ?? "") ?? 18421
    /// The stand-in's other doors, as engine.py counts them from the first: the nudge, https, and the two WebRTC listeners.
    static var nudge: Int { port + 1 }
    static var tls: Int { port + 22 }
    static var udp: Int { port + 29 }
    static var tcp: Int { port + 30 }
}

extension Engine {
    /// Whether the test that runs looks at motion (a slide, a flick, following and dragging text): then the app's animations stay.
    /// For every other test they run a hundred times faster (TSUNAMI_NO_ANIM), and the test does not wait for them.
    static var animated = false

    fileprivate static let keeps = ["SidebarTests", "PageTests", "ScrollTests", "PageLaunchTests"]
    fileprivate static let keepWords = ["Scroll", "Follow", "Drag", "Slide", "Flick", "Gesture", "Swipe", "Stays"]

    /// Told of each test as it starts, to decide by its name.
    final class Watch: NSObject, XCTestObservation {
        func testCaseWillStart(_ testCase: XCTestCase) {
            let name = testCase.name   // "-[SidebarTests testFlickOpensAndCloses]"
            Engine.animated = Engine.keeps.contains { name.contains("[\($0) ") || name.contains(".\($0) ") } || Engine.keepWords.contains { name.contains($0) }
        }
    }
    static func watchTests() { XCTestObservationCenter.shared.addTestObserver(Watch()) }
}

/// The bundle's principal class (project.yml): made when the bundle is loaded, before the first test.
@objc(TsunamiTestWatch) final class TsunamiTestWatch: NSObject {
    override init() { super.init(); Engine.watchTests() }
}

extension XCUIApplication {
    /// Launches the app, told which port the stand-in has (the simulator's engine library takes it from there), and, where
    /// the test does not look at motion, that it need not wait for any.
    func launchOnPort() {
        launchEnvironment["TSUNAMI_ENGINE_PORT"] = String(Engine.port)
        if !Engine.animated, launchEnvironment["TSUNAMI_NO_ANIM"] == nil { launchEnvironment["TSUNAMI_NO_ANIM"] = "1" }
        launch()
    }
}
