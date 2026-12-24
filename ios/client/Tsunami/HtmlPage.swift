import Foundation

/// Whether a code block in a reply is a whole web page, which then has Play and Save as file. A small model often writes the
/// page in the reply instead of calling the files tool. Pure Foundation, so that `run.sh unit` tests it.
enum HtmlPage {
    /// A finished ```html block that holds a page: `<html` or `<!DOCTYPE`, or a `<script` together with a `<canvas` or `<body`.
    /// Not a snippet (a `<div>`, a bare `<style>`), and not a block that is still being written.
    static func isWhole(language: String, code: String, closed: Bool) -> Bool {
        guard closed, ["html", "htm"].contains(language.lowercased().trimmingCharacters(in: .whitespaces)) else { return false }
        let text = code.lowercased()
        if text.contains("<html") || text.contains("<!doctype") { return true }
        return text.contains("<script") && (text.contains("<canvas") || text.contains("<body"))
    }

    /// The name for a page saved from a reply: `page.html`, then `page-2.html` ... where the one before is taken.
    static func name(taken: (String) -> Bool) -> String {
        var name = "page.html", n = 1
        while taken(name) { n += 1; name = "page-\(n).html" }
        return name
    }
}
