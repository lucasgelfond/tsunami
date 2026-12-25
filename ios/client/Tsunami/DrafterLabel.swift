import Foundation

/// What the Drafter row says of a drafter: "DFlash 2 (8-bit, CoreML)".
struct DrafterLabel: Equatable {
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
