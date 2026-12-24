import Foundation

/// Whether a use of a tool is asked about. Only the person changes this.
enum ToolLevel: String, CaseIterable { case ask, always, never }

/// Where the levels are kept: one key for each tool, in the user defaults (a suite of its own in the tests).
struct ToolLevels {
    var defaults: UserDefaults = .standard

    private func key(_ tool: String) -> String { "tsunami_tool_\(tool)" }

    /// Default permission before the user chooses one in Tools: saving/editing files in the
    /// sandboxed folder, web search, and reading web pages run automatically without prompting;
    /// running JavaScript still asks first.
    static func standardLevel(for tool: String) -> ToolLevel {
        tool == "run_javascript" ? .ask : .always
    }

    /// What was chosen for the tool; else `standard`.
    func level(of tool: String, standard: ToolLevel) -> ToolLevel {
        defaults.string(forKey: key(tool)).flatMap(ToolLevel.init) ?? standard
    }

    func set(_ level: ToolLevel, for tool: String) { defaults.set(level.rawValue, forKey: key(tool)) }
}
