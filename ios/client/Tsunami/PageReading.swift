import Foundation

/// The rules of reading a web page for the model, with no page: which addresses may be read, and what the model is told of what was found.
enum PageReading {
    /// Not the phone itself, and not the network it is on.
    static func isPublic(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https", var host = url.host(percentEncoded: false)?.lowercased() else { return false }
        host = host.trimmingCharacters(in: CharacterSet(charactersIn: "[]."))
        if host == "localhost" || host.hasSuffix(".localhost") || host.hasSuffix(".local") || host.hasSuffix(".internal") || host.hasSuffix(".home.arpa") { return false }
        // Any address given as a number, in whatever spelling: names are what people cite.
        if host.contains(":") || host.allSatisfy({ $0.isNumber || $0 == "." }) || host.hasPrefix("0x") { return false }
        return host.contains(".")
    }

    /// What the model gets. With little text comes a note that there may be more: else the model
    /// takes a page's menus for its content, or makes the content up. (Whether a page has scripts
    /// can't be asked: where they don't run, WebKit leaves them out of it.)
    static func told(title: String, text: String, limit: Int) -> String {
        let whole = String((title.isEmpty ? text : title + "\n\n" + text).prefix(limit))
        if text.count >= 1500 { return whole }
        return "(This is all the page shows without its scripts, which are not run here. If what you need is not in it, the page's content is unknown: do not guess it. Read another page, or say that this one could not be read.)\n\n" + whole
    }
}
