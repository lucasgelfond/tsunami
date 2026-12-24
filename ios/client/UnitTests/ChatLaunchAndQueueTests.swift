import XCTest
@testable import TsunamiCore

final class ChatLaunchAndQueueTests: XCTestCase {
    private struct Item: Identifiable, Equatable {
        let id = UUID()
        let text: String
    }

    func testLaunchOpensFreshChatWhenNormalSavedChatsExist() {
        XCTAssertTrue(LaunchChatPolicy.shouldStartFresh(sessionsEmpty: false, seededForDebug: false, hasInterruptedReply: false))
        XCTAssertTrue(LaunchChatPolicy.shouldStartFresh(sessionsEmpty: true, seededForDebug: false, hasInterruptedReply: false))
    }

    func testLaunchKeepsTopChatWhenSeededOrInterrupted() {
        XCTAssertFalse(LaunchChatPolicy.shouldStartFresh(sessionsEmpty: false, seededForDebug: true, hasInterruptedReply: false))
        XCTAssertFalse(LaunchChatPolicy.shouldStartFresh(sessionsEmpty: false, seededForDebug: false, hasInterruptedReply: true))
    }

    func testMessageQueuePreservesFifoAndSupportsRemovalPerSession() {
        var queue = MessageQueue<Item>()
        let first = Item(text: "Add wind audio")
        let second = Item(text: "Add pause button")
        let other = Item(text: "Other chat follow-up")

        queue.enqueue(first, in: "s1")
        queue.enqueue(second, in: "s1")
        queue.enqueue(other, in: "s2")

        XCTAssertEqual(queue.items(in: "s1"), [first, second])
        XCTAssertEqual(queue.items(in: "s2"), [other])

        queue.remove(first.id, in: "s1")
        XCTAssertEqual(queue.items(in: "s1"), [second])

        let popped = queue.popFirst(in: "s1")
        XCTAssertEqual(popped, second)
        XCTAssertTrue(queue.items(in: "s1").isEmpty)
        XCTAssertEqual(queue.popFirst(in: "s2"), other)
        XCTAssertNil(queue.popFirst(in: "s2"))
    }
}
