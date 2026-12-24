import Foundation

/// The arguments of a tool call as far as they are written: a JSON object that may be cut anywhere, in
/// the middle of a word, of an escape, of a `\uXXXX`, or between a key and its value. Pure Foundation, so
/// the UI tests compile it too.
///
/// Strings come out decoded, with what is cut off at the end left out (half an escape is not text yet).
/// A value that is not a string comes out as its own text. The order of the keys does not matter: a
/// name that comes after the text it names is found when it is written.
enum PartialArguments {
    struct Reading: Equatable {
        var values: [String: String] = [:]
        /// The closing brace of the object was written.
        var complete = false
        /// The key whose value is still being written.
        var growing: String? = nil
        /// The first key that was written twice: an object that no tool can read as it was meant.
        var repeated: String? = nil
    }

    static func read(_ text: String) -> Reading {
        var reading = Reading()
        let s = Array(text.unicodeScalars)
        var i = 0
        func skip() { while i < s.count, s[i] == " " || s[i] == "\n" || s[i] == "\t" || s[i] == "\r" { i += 1 } }
        skip()
        guard i < s.count, s[i] == "{" else { return reading }
        i += 1
        while true {
            skip()
            while i < s.count, s[i] == "," { i += 1; skip() }
            guard i < s.count else { return reading }
            if s[i] == "}" { reading.complete = true; return reading }
            guard s[i] == "\"", let key = string(s, &i), key.closed else { return reading }
            if reading.repeated == nil, reading.values[key.text] != nil { reading.repeated = key.text }
            skip()
            guard i < s.count, s[i] == ":" else { return reading }
            i += 1
            skip()
            guard i < s.count else { return reading }
            if s[i] == "\"" {
                guard let value = string(s, &i) else { return reading }
                reading.values[key.text] = value.text
                if !value.closed { reading.growing = key.text; return reading }
            } else if s[i] == "{" || s[i] == "[" {
                let start = i
                guard skipStructure(s, &i) else { reading.values[key.text] = String(String.UnicodeScalarView(s[start...])); return reading }
                reading.values[key.text] = String(String.UnicodeScalarView(s[start..<i]))
            } else {
                let start = i
                while i < s.count, s[i] != ",", s[i] != "}" { i += 1 }
                // A bare word may still be growing: it counts when something follows it.
                let raw = String(String.UnicodeScalarView(s[start..<i])).trimmingCharacters(in: .whitespacesAndNewlines)
                reading.values[key.text] = raw
                if i >= s.count { return reading }
            }
        }
    }

    /// A string from its opening quote. `closed` is false when the text ends inside it.
    private static func string(_ s: [Unicode.Scalar], _ i: inout Int) -> (text: String, closed: Bool)? {
        guard i < s.count, s[i] == "\"" else { return nil }
        i += 1
        var out = String.UnicodeScalarView()
        while i < s.count {
            let c = s[i]
            if c == "\"" { i += 1; return (String(out), true) }
            if c != "\\" { out.append(c); i += 1; continue }
            // An escape: whole, or not yet.
            guard i + 1 < s.count else { return (String(out), false) }
            switch s[i + 1] {
            case "n": out.append("\n"); i += 2
            case "t": out.append("\t"); i += 2
            case "r": out.append("\r"); i += 2
            case "b": out.append("\u{8}"); i += 2
            case "f": out.append("\u{c}"); i += 2
            case "\"": out.append("\""); i += 2
            case "\\": out.append("\\"); i += 2
            case "/": out.append("/"); i += 2
            case "u":
                guard let code = hex4(s, i + 2) else { return (String(out), false) }
                var scalar = code
                var length = 6
                if (0xD800...0xDBFF).contains(code) {
                    // A high half wants its low half: not here yet, or none.
                    if i + 7 >= s.count { return (String(out), false) }
                    if s[i + 6] == "\\", s[i + 7] == "u" {
                        guard let low = hex4(s, i + 8) else { return (String(out), false) }
                        if (0xDC00...0xDFFF).contains(low) { scalar = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00); length = 12 } else { scalar = 0xFFFD }
                    } else {
                        scalar = 0xFFFD
                    }
                } else if (0xDC00...0xDFFF).contains(code) {
                    scalar = 0xFFFD
                }
                out.append(Unicode.Scalar(scalar) ?? "\u{FFFD}")
                i += length
            default:
                // Not an escape of JSON: the character stands for itself.
                out.append(s[i + 1]); i += 2
            }
        }
        return (String(out), false)
    }

    private static func hex4(_ s: [Unicode.Scalar], _ at: Int) -> UInt32? {
        guard at + 4 <= s.count else { return nil }
        var value: UInt32 = 0
        for k in 0..<4 {
            guard let digit = Character(s[at + k]).hexDigitValue else { return nil }
            value = value << 4 | UInt32(digit)
        }
        return value
    }

    /// Past a nested object or array, if it is all there.
    private static func skipStructure(_ s: [Unicode.Scalar], _ i: inout Int) -> Bool {
        var depth = 0
        while i < s.count {
            let c = s[i]
            if c == "\"" {
                guard string(s, &i)?.closed == true else { return false }
                continue
            }
            if c == "{" || c == "[" { depth += 1 } else if c == "}" || c == "]" { depth -= 1 }
            i += 1
            if depth == 0 { return true }
        }
        return false
    }
}

/// What a call that is still being written has to show: the text or code, and the name it is for (`parts`, below). Pure, so
/// that it can be tried on the very pieces the engine sends (see dev/sim/fixtures).
enum ToolWriting {
    static let nameKeys = ["name", "filename", "file", "path"]
    static let textKeys = ["text", "content", "contents", "body"]
    static let codeKeys = ["code", "source", "script"]
}

extension ToolWriting {
    /// The longest `old` a model may write for an edit. A passage to replace is a few lines; a model that copies a whole
    /// page into it is lost, and at a slow speed it would take half an hour to find out.
    static let longestOld = 2000
    static let newKeys = textKeys + ["new"]

    /// Why a call to the files tool, as far as it is written, should be stopped now: it writes a key twice, or its `old` is
    /// too long and no new text follows it. The words are what the model is told, so that it can try again with a small one.
    /// Nil while the call is as it should be, or is not an edit or a write.
    static func whyBroken(_ arguments: String) -> String? {
        let reading = PartialArguments.read(arguments)
        let action = resolve(reading.values).action
        guard action == "edit" || action == "write" else { return nil }
        if let key = reading.repeated {
            return "Not saved: the call wrote “\(key)” twice. Call the tool again with each key once, and for an edit a short “old” (a few lines) and the “text” that replaces it."
        }
        if action == "edit", (reading.values["old"] ?? "").count > longestOld, !newKeys.contains(where: { reading.values[$0] != nil }) {
            return "Not saved: “old” is longer than \(longestOld) characters and no “text” follows it. Call the tool again with a short “old” (a few lines) and the “text” that replaces it."
        }
        return nil
    }

    /// Whether enough of a call to the files tool is there to ask about it: it changes a file, and which one is known,
    /// its name whole. Where the text comes before the name, the first sign of the text has to do.
    static func canBeAskedAbout(_ arguments: String) -> Bool {
        let reading = PartialArguments.read(arguments)
        let action = resolve(reading.values).action
        guard action == "write" || action == "edit", reading.growing != "action" else { return false }
        if (textKeys + ["old"]).contains(where: { reading.values[$0] != nil }) { return true }
        return nameKeys.contains { reading.growing != $0 && reading.values[$0]?.isEmpty == false }
    }

    /// The arguments of a call to the files tool or the code tool, read by the names a model may use, so that the card
    /// and the tool agree on what is being written: what the card shows is what is saved.
    struct Resolved: Equatable {
        /// "list", "read", "write" or "edit"; "" where the call does not say and there is nothing to infer it from; or what
        /// the model wrote, if it is none of them (the tool then says that there is no such action).
        var action: String
        var name: String
        var text: String
        var old: String
        var code: String
    }

    static func resolve(_ values: [String: String]) -> Resolved {
        func first(_ keys: [String]) -> String? { keys.compactMap { values[$0] }.first }
        let said = (values["action"] ?? "").trimmingCharacters(in: .whitespaces).lowercased()
        let text = first(textKeys), old = values["old"]
        var action = said
        switch said {
        case "list", "read", "write", "edit": break
        case "create", "save", "overwrite": action = "write"
        case "replace", "update": action = "edit"
        case "":
            // A call that says nothing of what it does but has text, and a name: it writes; with `old` as well, it edits.
            if old != nil { action = "edit" } else if text != nil { action = "write" }
        default: break
        }
        // A model occasionally writes a new file's body under `old` on action="write"
        // (because `old` precedes `text` alphabetically in the JSON schema). Treat it as `text`
        // so the streaming card shows it and the saved file is not empty.
        let resolvedText = text ?? (action == "write" ? old : nil) ?? ""
        let resolvedOld = (action == "write" && text == nil) ? "" : (old ?? "")
        return Resolved(action: action, name: first(nameKeys) ?? "", text: resolvedText, old: resolvedOld, code: first(codeKeys) ?? "")
    }
}

/// The rules of the scrolling text area under a writing row, pure so that they can be tried on the Mac.
enum AreaRules {
    /// At the end, or within `within` points of it: the area follows the text as it comes.
    static func follows(offsetY: Double, contentHeight: Double, viewHeight: Double, within: Double = 24) -> Bool {
        offsetY + viewHeight >= contentHeight - within
    }

    /// What was added to `text` since `applied` bytes of it were shown, or nil if it no longer begins as it did
    /// (`guardBytes` are the last bytes that were shown). Costs the length of what was added, not of the text.
    static func suffix(of text: String, after applied: Int, guardBytes: [UInt8]) -> String? {
        let bytes = text.utf8
        guard bytes.count >= applied else { return nil }
        if applied > 0 {
            guard applied >= guardBytes.count else { return nil }
            let from = bytes.index(bytes.startIndex, offsetBy: applied - guardBytes.count)
            guard bytes[from...].prefix(guardBytes.count).elementsEqual(guardBytes) else { return nil }
        }
        guard bytes.count > applied else { return "" }
        let start = bytes.index(bytes.startIndex, offsetBy: applied)
        return String(text[start...])
    }

    /// What has to come before a piece that is appended from another part (what an edit removes, what is new) when the area is not
    /// at the start of a line: a line break, so that "A" and then "B" are two lines, not "A+ B".
    static func separator(lastShown: Character?, changedPart: Bool) -> String {
        guard changedPart, let last = lastShown, last != "\n" else { return "" }
        return "\n"
    }

    /// The last few bytes of `text`, to guard the next suffix with.
    static func guardBytes(of text: String, count: Int = 8) -> [UInt8] {
        Array(text.utf8.suffix(count))
    }
}

extension ToolWriting {
    /// The same as `shown`, with the text an edit replaces kept apart from the text that replaces it.
    struct Parts: Equatable {
        var title: String
        var old: String?
        var text: String
    }

    /// "Writing hangglide.html" while it is written; a call that is no longer running (cut off) says that it did not finish.
    static func rowTitle(isCode: Bool, parts: Parts, cut: Bool) -> String {
        let named = parts.title != "Writing"
        if cut {
            if isCode { return "Didn’t finish the code" }
            return named ? "Didn’t finish \(parts.title)" : (parts.old != nil ? "Didn’t finish the edit" : "Didn’t finish the file")
        }
        if isCode { return "Writing code" }
        return parts.old != nil ? (named ? "Editing \(parts.title)" : "Editing") : (named ? "Writing \(parts.title)" : "Writing")
    }

    static func parts(tool: String, arguments: String) -> Parts? {
        let values = PartialArguments.read(arguments).values
        func first(_ keys: [String]) -> String? { keys.compactMap { values[$0] }.first }
        switch tool {
        case "run_javascript":
            return Parts(title: "Code", old: nil, text: first(codeKeys) ?? "")
        case "files":
            let action = values["action"] ?? ""
            let text = first(textKeys)
            let edit: Bool
            if action.isEmpty {
                guard text != nil || values["old"] != nil else { return nil }
                edit = values["old"] != nil
            } else if "write".hasPrefix(action) {
                edit = false
            } else if "edit".hasPrefix(action) {
                edit = true
            } else {
                return nil
            }
            let name = first(nameKeys) ?? ""
            let body = text ?? (!edit ? values["old"] : nil) ?? ""
            return Parts(title: name.isEmpty ? "Writing" : name, old: edit ? (values["old"] ?? "") : nil, text: body)
        default:
            return nil
        }
    }
}
