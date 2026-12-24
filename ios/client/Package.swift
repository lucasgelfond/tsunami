// swift-tools-version:5.9
// The app's pure logic, built and tested on the Mac with no simulator: `swift test` in this folder
// (dev/sim/run.sh unit). Core/ holds links to the app's own files; the iOS test bundle no longer compiles them.
import PackageDescription

let package = Package(
    name: "TsunamiCore",
    platforms: [.macOS(.v14)],
    targets: [
        .target(
            name: "TsunamiCore",
            path: "Core"),
        .testTarget(name: "TsunamiCoreTests", dependencies: ["TsunamiCore"], path: "UnitTests"),
    ]
)
