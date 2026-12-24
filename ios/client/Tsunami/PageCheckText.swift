import Foundation

/// What a page the model saved is told of its first run, and when it is run at all. Plain values only (also compiled into
/// the tests); the run itself is `ArtifactCheck`.
enum PageCheck {
    /// How long the saved page runs, unseen.
    static let seconds = 5
    /// The app's headroom (os_proc_available_memory, with the model loaded) that a web view next to the model needs: below it
    /// the page is not run, so that iOS never has a reason to end the app. Recorded in SPEC.md.
    static let minimumFreeBytes: UInt64 = 600 << 20
    /// Runs with errors, on one file within one reply, after which it is not run again.
    static let mostRunsWithErrors = 3
    /// The most errors a result lists.
    static let mostListed = 5

    static func enoughMemory(free: UInt64) -> Bool { free >= minimumFreeBytes }

    /// How often each file had errors when run, within one reply.
    struct Tally {
        private(set) var withErrors: [String: Int] = [:]
        func mayRun(_ name: String) -> Bool { (withErrors[name] ?? 0) < PageCheck.mostRunsWithErrors }
        /// Counts a run; true where it was the last one that will be made.
        mutating func record(_ name: String, errors: Int) -> Bool {
            guard errors > 0 else { return false }
            withErrors[name, default: 0] += 1
            return withErrors[name]! >= PageCheck.mostRunsWithErrors
        }
    }

    /// The tool's answer after a save, which the model reads. `source`: the page, so that an error comes with its line and
    /// the model can put it right at once. Without it, a model read its whole file again for one line: minutes on a phone.
    static func answer(saved: String, errors: [String], last: Bool, source: String = "", canSearch: Bool = false) -> String {
        guard !errors.isEmpty else { return "\(saved) When run for \(seconds) s: no errors." }
        let lines = source.split(separator: "\n", omittingEmptySubsequences: false)
        var listed = errors.prefix(mostListed).map { explained($0.trimmingCharacters(in: .whitespacesAndNewlines), lines: lines, source: source, canSearch: canSearch && !last) }.joined(separator: "; ")
        if !listed.hasSuffix(".") { listed += "." }
        let how = source.isEmpty || last ? "" : " Fix it with the action edit: “old” is the line as it stands, “text” what replaces it. The file need not be read again."
        return "\(saved) When run for \(seconds) s: \(listed)\(how)" + (last ? " It has now been run with errors \(mostRunsWithErrors) times in this reply, and is not run again." : "")
    }

    /// An error with the line it names, and for a part of three.js that is missing, the version the page loads.
    private static func explained(_ error: String, lines: [Substring], source: String, canSearch: Bool) -> String {
        var text = error
        if error.hasPrefix("A script could not be loaded") {
            if canSearch {
                return text.trimmingCharacters(in: CharacterSet(charactersIn: ".")) + " (the URL returned an error or does not exist; use web_search to find a working CDN URL)"
            }
            return text
        }
        guard let number = error.wholeMatch(of: #/Line (\d+):.*/#.dotMatchesNewlines()).flatMap({ Int($0.1) }), lines.indices.contains(number - 1) else { return text }
        let line = lines[number - 1].trimmingCharacters(in: .whitespaces)
        if let missing = error.firstMatch(of: #/THREE\.(\w+)/#), error.contains("not a constructor") || error.contains("undefined") {
            let version = source.firstMatch(of: #/three(?:\.js)?[/@]r?(\d+(?:\.\d+)*)/#).map { " (\($0.1))" } ?? ""
            text += ". THREE.\(missing.1) is not in the three.js version this page loads\(version): use something that is"
        }
        if !line.isEmpty { text += ". Line \(number) is: " + (line.count > 240 ? line.prefix(240) + "…" : line) }
        return text
    }

    /// Reading a file again that is, word for word, already in this reply: told so, instead of the whole text once more.
    /// `seen`: the file's texts in this reply so far, as the model wrote or read them.
    static func answerReadAgain(_ name: String, text: String, seen: [String]) -> String? {
        guard text.count > 600, seen.contains(where: { $0 == text }) else { return nil }
        return "\(name) is unchanged: its whole text is above in this reply. To change it, use the action edit with the lines to replace as “old”."
    }

    static func answerNotRunAgain(saved: String) -> String {
        "\(saved) Not run: the last \(mostRunsWithErrors) runs in this reply had errors."
    }
    static func answerLowMemory(saved: String) -> String { "\(saved) Not run: not enough memory while the model is loaded." }
    static func answerCouldNotStart(saved: String) -> String { "\(saved) Not run: the page could not be started." }

    /// The short line on the file's card.
    static func cardLine(errors: Int?) -> String? {
        guard let errors else { return nil }
        return errors == 0 ? "Ran without errors" : errors == 1 ? "1 error" : "\(errors) errors"
    }
}
