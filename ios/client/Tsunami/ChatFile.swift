import Foundation

/// The chats on disk. A file that can't be read is never taken for "no chats": saving over it
/// would lose every chat in it. It is copied beside itself first, and if even that fails,
/// nothing is written in this run.
final class ChatFile {
    private let url: URL
    private var mayWrite = true

    init(_ url: URL) { self.url = url }

    /// The chats, none where there is no file yet, or nil where there is one that can't be read.
    func read() -> [ChatSession]? {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        do {
            return try JSONDecoder().decode([ChatSession].self, from: Data(contentsOf: url))
        } catch {
            fputs("tsunami-swift: the chats can't be read: \(Self.reason(error))\n", stderr)
            mayWrite = keepCopy()
            return nil
        }
    }

    /// Whether they are on the disk now.
    func write(_ chats: [ChatSession]) -> Bool {
        guard mayWrite else { return false }
        do {
            try JSONEncoder().encode(chats).write(to: url, options: .atomic)
            return true
        } catch {
            fputs("tsunami-swift: the chats can't be saved: \(Self.reason(error))\n", stderr)
            return false
        }
    }

    /// One copy for each state of the file, however often the app starts with it.
    private func keepCopy() -> Bool {
        let files = FileManager.default
        let changed = ((try? files.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date) ?? Date()
        let copy = url.deletingPathExtension().appendingPathExtension("unreadable-\(Int(changed.timeIntervalSince1970)).json")
        if files.fileExists(atPath: copy.path) { return true }
        do {
            try files.copyItem(at: url, to: copy)
            fputs("tsunami-swift: kept as \(copy.lastPathComponent)\n", stderr)
            return true
        } catch {
            fputs("tsunami-swift: no copy of it could be made, so no chats are saved now: \(Self.reason(error))\n", stderr)
            return false
        }
    }

    /// What went wrong, without words from the chats: a decoder's own description can quote them.
    private static func reason(_ error: Error) -> String {
        let error = error as NSError
        return "\(error.domain) \(error.code)"
    }
}
