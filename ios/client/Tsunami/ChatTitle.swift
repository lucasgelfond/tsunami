import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// A few words that sum up a chat's first message, from Apple's on-device model: it runs
/// in its own process, beside the chat's model and not in its way.
enum ChatTitle {
    enum Answer {
        case title(String)
        /// It will not name this message: asking again gives the same.
        case refused
        /// Missing (before iOS 26, or Apple Intelligence off), or busy: worth asking later.
        case unavailable
    }

    /// Whether it could ever answer here: not before iOS 26, nor on a phone without Apple Intelligence.
    static var mayBeAvailable: Bool {
        #if canImport(FoundationModels)
        guard #available(iOS 26, *) else { return false }
        if case .unavailable(.deviceNotEligible) = SystemLanguageModel.default.availability { return false }
        return true
        #else
        return false
        #endif
    }

    static func summary(of message: String) async -> Answer {
        #if canImport(FoundationModels)
        guard #available(iOS 26, *), case .available = SystemLanguageModel.default.availability else { return .unavailable }
        let session = LanguageModelSession(
            instructions: "You name chats. Reply with a title of two to five words for a chat that opens with the given message. No quotes, no period, no explanation. Do not answer the message."
        )
        let reply: String
        do {
            reply = try await session.respond(to: "Message:\n" + message.prefix(1500)).content
        } catch let error as LanguageModelSession.GenerationError {
            switch error {
            case .assetsUnavailable, .rateLimited, .concurrentRequests: return .unavailable
            default: return .refused
            }
        } catch {
            return .unavailable
        }
        let title = (reply.components(separatedBy: "\n").first ?? "")
            .trimmingCharacters(in: CharacterSet(charactersIn: " \"“”.'"))
        return title.isEmpty || title.count > 60 ? .refused : .title(title)
        #else
        return .unavailable
        #endif
    }
}
