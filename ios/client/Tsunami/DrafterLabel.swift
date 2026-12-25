import Foundation

/// What the Drafter row says of a drafter: "DFlash 2 (8-bit, CoreML)".
struct DrafterLabel: Hashable, Codable {
    enum Hardware: String, Codable {
        case neuralEngine = "CoreML"
        case gpu = "GPU"
    }

    let kind: String
    /// None where the file's name does not say.
    let bits: Int?
    let hardware: Hardware

    var text: String {
        "\(kind) (\([bits.map { "\($0)-bit" }, hardware.rawValue].compactMap { $0 }.joined(separator: ", ")))"
    }

    init(kind: String, bits: Int?, hardware: Hardware) {
        self.kind = kind
        self.bits = bits
        self.hardware = hardware
    }

    /// None for a file that is no drafter by its name.
    init?(fileName: String, hardware: Hardware) {
        let name = fileName.lowercased()
        guard let kind = Self.kinds.first(where: { name.contains($0.mark) })?.title else { return nil }
        self.init(kind: kind, bits: Self.bits(in: name), hardware: hardware)
    }

    /// "dflash2" is also a "dflash": the longer one first.
    private static let kinds = [(mark: "dflash2", title: "DFlash 2"), (mark: "dflash", title: "DFlash"), (mark: "dspark", title: "DSpark")]

    /// "Q4_K_M" → 4, "BF16" → 16, "MXFP4" → 4, "8bit" → 8: the last one named, as a model's own name comes before its quant.
    private static func bits(in name: String) -> Int? {
        let pattern = #/(?:^|[^a-z0-9])(?:i?q|bf|f|mxfp|nvfp)(\d{1,2})(?![0-9])|(?:^|[^a-z0-9])(\d{1,2})-?bit/#
        return name.matches(of: pattern).last.flatMap { match in (match.1 ?? match.2).flatMap { Int($0) } }
    }
}

/// How much faster a model replies with a drafter than without one.
struct DrafterSpeedup: Equatable {
    /// Its speed with the drafter over that without.
    let ratio: Double
    /// Timed on this phone; otherwise our estimate.
    let isMeasured: Bool

    /// The tokens a round gave, for the kinds we have timed.
    private static let tokensPerRound = ["DFlash 2": 4.7, "DSpark": 4.0]

    /// Ours, before a download: the tokens of a round over what the round costs, in the model's own time for a token.
    /// Fitted to our runs of LFM 3 1.7B on a Mac, four prompts each: DFlash 2 on the GPU 2.7 times and on the Neural Engine 2.2,
    /// DSpark 2.3 at both 8 and 16 bits. None for a kind we have not timed.
    static func estimate(_ label: DrafterLabel, bytes: Int64, modelBytes: Int64) -> DrafterSpeedup? {
        guard let tokens = tokensPerRound[label.kind], bytes > 0, modelBytes > 0 else { return nil }
        let cost = label.hardware == .neuralEngine ? 2.1 : 1.64 + 0.24 * Double(bytes) / Double(modelBytes)
        return DrafterSpeedup(ratio: tokens / cost, isMeasured: false)
    }

    /// "+45%", "−10%", and "~+45%" for one not measured here.
    var text: String {
        let percent = Int(((ratio - 1) * 100).rounded())
        return (isMeasured ? "" : "~") + (percent < 0 ? "−" : "+") + "\(abs(percent))%"
    }
}
