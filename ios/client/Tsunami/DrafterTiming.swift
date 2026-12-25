import Foundation

/// How much faster a model replies with a drafter: the same prompts with and without it, on this phone.
extension EngineController {
    /// Code and plain writing: a drafter guesses the first far better than the second.
    private static let timingPrompts = [
        "Write a Python class for a binary search tree with insert, search and in-order traversal. Code only.",
        "Explain in three short paragraphs why the sea has tides.",
    ]

    /// Load `variant` at this setting without the drafter, then with it, and keep the ratio of the speeds.
    func time(_ drafter: Drafter, for variant: ModelVariant, context: Int, kv: KVPrecision, weightCap: UInt64?) {
        guard timingDrafter == nil, drafter.isOnPhone, ModelCatalog.isDownloaded(variant) else { return }
        timingDrafter = drafter.id
        drafterTimingFailed = nil
        Task {
            // After a load or a plan that is under way.
            while isBusy { try? await Task.sleep(for: .seconds(0.3)) }
            labBusy = true
            let plain = await speed(of: variant, drafter: Drafters.none, context: context, kv: kv, weightCap: weightCap)
            let drafted = plain == nil ? nil : await speed(of: variant, drafter: drafter.id, context: context, kv: kv, weightCap: weightCap)
            if let plain, let drafted { Drafters.record(drafted / plain, of: drafter, for: variant) } else { drafterTimingFailed = drafter.id }
            timingDrafter = nil
            labBusy = false
            activeProfileID = nil
            // The chat has its model back.
            if let chat = chatModel { loadForChat(chat) } else { unload() }
        }
    }

    /// Tokens per second over the prompts; none where it does not load, or loads without the drafter asked for.
    private func speed(of variant: ModelVariant, drafter: String, context: Int, kv: KVPrecision, weightCap: UInt64?) async -> Double? {
        // No saved profile: this setting is the one to load.
        activeProfileID = -1
        (contextTokens, kvPrecision, weightCapBytes, drafterChoice) = (context, kv, weightCap, drafter)
        load(variant: variant)
        while state == "loading" { try? await Task.sleep(for: .seconds(0.5)) }
        guard state == "ready", drafts(with: drafter, for: variant) else { return nil }
        var tokens = 0, seconds = 0.0
        // A few words to warm up.
        _ = await reply(to: Self.timingPrompts[0], model: variant.id, most: 16)
        for prompt in Self.timingPrompts {
            guard let reply = await reply(to: prompt, model: variant.id, most: 160) else { return nil }
            (tokens, seconds) = (tokens + reply.tokens, seconds + reply.seconds)
        }
        return seconds > 0 ? Double(tokens) / seconds : nil
    }

    /// What drafts is what was asked for: a Core ML drafter that does not open leaves its GPU copy drafting.
    private func drafts(with drafter: String, for variant: ModelVariant) -> Bool {
        guard let drafter = Drafters.find(drafter, for: variant) else { return draftingMethod == "plain" }
        return drafter.label.hardware == .neuralEngine ? draftingMethod == "coreml" : !["plain", "coreml"].contains(draftingMethod)
    }

    private func reply(to prompt: String, model: String, most: Int) async -> (tokens: Int, seconds: Double)? {
        var request = URLRequest(url: Self.baseURL.appendingPathComponent("v1/chat/completions"))
        request.httpMethod = "POST"
        request.timeoutInterval = 300
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: [
            "model": model, "stream": true, "max_tokens": most, "temperature": 0, "enable_thinking": false,
            "stream_options": ["include_usage": true], "messages": [["role": "user", "content": prompt]],
        ] as [String: Any])
        guard let (bytes, _) = try? await URLSession.engine.bytes(for: request) else { return nil }
        var first: Date?, last = Date(), tokens = 0
        do {
            for try await line in bytes.lines where line.hasPrefix("data: {") {
                guard let event = try? JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any] else { continue }
                if let usage = event["usage"] as? [String: Any] { tokens = usage["completion_tokens"] as? Int ?? tokens }
                let delta = (event["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any]
                if let text = delta?["content"] as? String, !text.isEmpty {
                    last = Date()
                    first = first ?? last
                }
            }
        } catch { return nil }
        guard let first, tokens > 1, last > first else { return nil }
        return (tokens - 1, last.timeIntervalSince(first))
    }
}
