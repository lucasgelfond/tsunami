import SwiftUI

/// Every model the engine runs, from Hugging Face: suggested quants until something is
/// typed, then what the search finds. One card per repository.
struct OtherModelsView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var menu: ModelMenu
    @Environment(\.pageDismiss) private var dismiss

    /// Debug: a launch with TSUNAMI_MODELS=<search> opens on that search, once.
    private static var debugSearch = LaunchSwitches.environment["TSUNAMI_MODELS"]
    @State private var query = ""
    @State private var repos: [HuggingFace.Repo] = []
    @State private var openRepos: Set<String> = []
    /// The search `repos` answers.
    @State private var answered = ""
    @State private var searchFailed = false
    /// Suggested repositories folded by the person.
    @State private var folded: Set<String> = []
    @State private var downloadCounts: [String: Int] = [:]

    /// A quant in the search ("inkling mini q2") picks rows; the rest finds repositories.
    private var quantFilter: String? {
        words.first { $0.range(of: #"^(?i)(I|P|T)?Q\d\w*$|^BF16$|^F16$"#, options: .regularExpression) != nil }
    }
    private var words: [String] { query.split(separator: " ").map(String.init) }
    private var searchText: String { words.filter { $0 != quantFilter }.joined(separator: " ") }

    /// Our quants that are not on the phone, by repository.
    private var suggestions: [(repo: String, quants: [ModelVariant])] {
        var groups: [(repo: String, quants: [ModelVariant])] = []
        let here = Set(menu.mine.map(\.id))
        for pick in ModelCatalog.suggested where !here.contains(pick.id) {
            if let at = groups.firstIndex(where: { $0.repo == pick.subtitle }) {
                groups[at].quants.append(pick)
            } else {
                groups.append((pick.subtitle, [pick]))
            }
        }
        return groups
    }

    var body: some View {
        VStack(spacing: 0) {
            PageHeader(title: "Other models") { dismiss() }
            field.padding(.horizontal, 20).padding(.bottom, 16)
            QuantColumns(height: 17) {
                Text("Quant")
                Text("GiB")
                Text("~tok/s")
                Color.clear.frame(width: 1, height: 1)
            }
            .scaled(13, .medium)
            .foregroundStyle(Theme.muted)
            .padding(.horizontal, 34)
            .padding(.bottom, 8)
            ScrollView {
                LazyVStack(spacing: 10) {
                    if searchText.count < 2 { suggested } else { results }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 40)
            }
            .scrollDismissesKeyboard(.immediately)
        }
        .foregroundStyle(Theme.text)
        .background(Theme.ground.ignoresSafeArea())
        .onAppear {
            if let search = Self.debugSearch {
                query = search
                Self.debugSearch = nil
            }
            #if DEBUG
            if DebugScreen.asked == .main { query = "inkling mini" }
            #endif
        }
        .task(id: searchText) { await search() }
        .task {
            for repo in Set(suggestions.map(\.repo)) {
                if let count = await HuggingFace.downloads(of: repo) { downloadCounts[repo] = count }
            }
        }
    }

    private var field: some View {
        HStack(spacing: 10) {
            GlyphIcon(.search, size: 18).foregroundStyle(Theme.muted)
            TextField("", text: $query, prompt: Text("Search Hugging Face").foregroundStyle(Theme.muted))
                .accessibilityLabel("Search Hugging Face")
                .scaled(16)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .submitLabel(.search)
            if !query.isEmpty {
                Button { query = "" } label: {
                    GlyphIcon(.close, size: 18).foregroundStyle(Theme.muted)
                        .padding(13).contentShape(Rectangle()).padding(-13)
                }
                .buttonStyle(Bare())
                .accessibilityLabel("Clear search")
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 44)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 12))
    }

    private var suggested: some View {
        ForEach(suggestions, id: \.repo) { group in
            let open = !folded.contains(group.repo)
            RepoCard(title: group.quants[0].title, owner: group.quants[0].owner, downloads: downloadCounts[group.repo],
                     logo: "\(group.quants[0].title) \(group.repo)", isOpen: open,
                     timeAll: timeAll(group.quants)) {
                withAnimation(.snappy(duration: 0.2)) { if folded.remove(group.repo) == nil { folded.insert(group.repo) } }
            } content: {
                ForEach(group.quants) { row($0) }
            }
        }
    }

    @ViewBuilder private var results: some View {
        if searchFailed {
            note("Couldn’t reach Hugging Face. Check your connection and search again.")
        } else if answered != searchText, repos.isEmpty {
            FoundPlaceholder()
        } else if answered == searchText, repos.isEmpty {
            note("No models this app can run match “\(searchText)”.")
        }
        ForEach(repos) { repo in
            FoundRepo(repo: repo, isOpen: openRepos.contains(repo.id), quantFilter: quantFilter, timeAll: { timeAll($0, commit: repo.commit) }) {
                withAnimation(.snappy(duration: 0.2)) { if openRepos.remove(repo.id) == nil { openRepos.insert(repo.id) } }
            } row: { row($0, commit: repo.commit) }
        }
    }

    private func row(_ variant: ModelVariant, commit: String? = nil) -> some View {
        QuantRow(variant: variant, commit: commit, engine: engine, downloads: downloads, speeds: speeds)
    }

    /// Asks for the speed of every one of `quants` that shows a clock; none when no one does.
    private func timeAll(_ quants: [ModelVariant], commit: String? = nil) -> (() -> Void)? {
        let left = quants.filter { engine.chatSpeeds[$0.id] == nil && speeds.estimates[$0.id] == nil && !speeds.running.contains($0.id) }
        guard !left.isEmpty else { return nil }
        return { for quant in left { speeds.request(quant, commit: commit) } }
    }

    private func note(_ text: String) -> some View {
        Text(text).scaled(15).foregroundStyle(Theme.figure).frame(maxWidth: .infinity, alignment: .leading).padding(14)
    }

    private func search() async {
        let text = searchText
        searchFailed = false
        guard text.count > 1 else {
            repos = []
            answered = ""
            return
        }
        // Wait for a pause in typing; a new keystroke cancels this task.
        guard (try? await Task.sleep(for: .milliseconds(250))) != nil else { return }
        do {
            let found = try await HuggingFace.search(text, architectures: speeds.architectures)
            guard !Task.isCancelled else { return }
            repos = found
            answered = text
            // A search that names a quant wants the files, not the repositories.
            openRepos = quantFilter == nil ? [] : Set(found.prefix(8).map(\.id))
            #if DEBUG
            if DebugScreen.asked == .main { openRepos = Set(found.prefix(2).map(\.id)) }
            #endif
        } catch {
            guard !Task.isCancelled else { return }
            repos = []
            searchFailed = true
        }
    }
}

/// The table's four columns: the quant on the left, the rest against their right edges.
private struct QuantColumns: Layout {
    var height: CGFloat = 56
    private let widths: [CGFloat] = [0.38, 0.15, 0.27, 0.20]

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        CGSize(width: proposal.width ?? 360, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        for (index, (view, share)) in zip(subviews, widths).enumerated() {
            let width = bounds.width * share
            let size = ProposedViewSize(width: width, height: bounds.height)
            view.place(at: CGPoint(x: index == 0 ? x : x + width, y: bounds.midY), anchor: index == 0 ? .leading : .trailing, proposal: size)
            x += width
        }
    }
}

/// One repository's card; opened, its quants.
private struct RepoCard<Content: View>: View {
    let title: String
    let owner: String
    let downloads: Int?
    let logo: String
    let isOpen: Bool
    /// Works out the speeds not known yet.
    let timeAll: (() -> Void)?
    let toggle: () -> Void
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button(action: toggle) {
                HStack(spacing: 12) {
                    MakerLogo(name: logo, size: 36)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(title).scaled(18, .semibold).frame(height: 22).minimumScaleFactor(0.8)
                        Text(downloads.map { "\(owner)  \($0.formatted(.number.notation(.compactName))) downloads" } ?? owner)
                            .scaled(13).foregroundStyle(Theme.muted).frame(height: 17)
                    }
                    .lineLimit(1)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    if isOpen, timeAll != nil { Color.clear.frame(width: 57, height: 1) }
                    GlyphIcon(isOpen ? .up : .down, size: 18).foregroundStyle(Theme.muted)
                }
                .padding(.top, 12)
                .padding(.bottom, isOpen ? 10 : 12)
                .contentShape(Rectangle())
            }
            .buttonStyle(Bare())
            .accessibilityHint(isOpen ? "Hides its quants" : "Shows its quants")
            .overlay {
                // Over the clocks of the rows below.
                if isOpen, let timeAll {
                    QuantColumns {
                        Color.clear.allowsHitTesting(false)
                        Color.clear.allowsHitTesting(false)
                        ClockButton(label: "Estimate speed of every quant of \(title)", action: timeAll)
                    }
                }
            }
            if isOpen { content }
        }
        .padding(.horizontal, 14)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 16))
    }
}

/// A repository the search found, its quants listed when it is opened.
private struct FoundRepo<Row: View>: View {
    let repo: HuggingFace.Repo
    let isOpen: Bool
    let quantFilter: String?
    let timeAll: ([ModelVariant]) -> (() -> Void)?
    let toggle: () -> Void
    @ViewBuilder let row: (ModelVariant) -> Row

    @State private var quants: [ModelVariant]?
    @State private var failed = false

    private var shown: [ModelVariant] {
        guard let quantFilter else { return quants ?? [] }
        return (quants ?? []).filter { $0.quantLabel.localizedCaseInsensitiveContains(quantFilter) }
    }

    var body: some View {
        Group {
            // A search for a quant has no use for a repository without it.
            if quantFilter == nil || quants == nil || !shown.isEmpty {
                RepoCard(title: repo.title, owner: repo.owner, downloads: repo.downloads, logo: repo.id, isOpen: isOpen, timeAll: timeAll(shown), toggle: toggle) {
                    if failed {
                        message("Couldn’t list the files. Close and open to try again.")
                    } else if quants == nil {
                        QuantsPlaceholder()
                    } else if shown.isEmpty {
                        message("No model file here that this app can load.")
                    } else {
                        ForEach(shown) { row($0) }
                    }
                }
            }
        }
        .task(id: isOpen) {
            guard isOpen, quants == nil else { return }
            failed = false
            do { quants = try await HuggingFace.quants(of: repo) } catch { failed = !Task.isCancelled }
        }
    }

    private func message(_ text: String) -> some View {
        Text(text).scaled(15).foregroundStyle(Theme.figure).padding(.bottom, 14)
    }
}

/// The shape of the search's results while it runs, as tall as closed cards, enough of them to fill the screen.
private struct FoundPlaceholder: View {
    private let widths: [(title: CGFloat, owner: CGFloat)] = [
        (148, 70), (112, 54), (170, 82), (126, 60), (140, 66), (158, 52), (118, 74), (164, 62), (132, 56), (150, 70),
    ]

    var body: some View {
        VStack(spacing: 10) {
            ForEach(widths.indices, id: \.self) { index in
                HStack(spacing: 12) {
                    PlaceholderBar(width: 36, height: 36, radius: 10)
                    VStack(alignment: .leading, spacing: 9) {
                        PlaceholderBar(width: widths[index].title, height: 13)
                        PlaceholderBar(width: widths[index].owner, height: 9)
                    }
                    Spacer(minLength: 0)
                }
                .modifier(Pulse())
                .padding(.horizontal, 14)
                .frame(height: 64)
                .background(Theme.card, in: RoundedRectangle(cornerRadius: 16))
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Searching Hugging Face")
    }
}

/// The shape of a repository's quants while they are listed.
private struct QuantsPlaceholder: View {
    private let widths: [CGFloat] = [62, 44, 52]

    var body: some View {
        VStack(spacing: 0) {
            ForEach(widths, id: \.self) { width in
                RowLine()
                QuantColumns {
                    PlaceholderBar(width: width, height: 12)
                    PlaceholderBar(width: 24, height: 12)
                    PlaceholderBar(width: 22, height: 12)
                    PlaceholderBar(width: 20, height: 20, radius: 10)
                }
                .modifier(Pulse())
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Listing the quants")
    }
}

private struct PlaceholderBar: View {
    let width: CGFloat
    let height: CGFloat
    var radius: CGFloat = 4

    var body: some View {
        RoundedRectangle(cornerRadius: radius).fill(Theme.inset).frame(width: width, height: height)
    }
}

/// A slow pulse; still with Reduce Motion.
private struct Pulse: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        content.phaseAnimator(reduceMotion ? [1] : [1, 0.45]) { bars, opacity in
            bars.opacity(opacity)
        } animation: { _ in .easeInOut(duration: 0.8) }
    }
}

/// Works out speeds; stands in their column.
private struct ClockButton: View {
    let label: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            GlyphIcon(.clock).flushRight().foregroundStyle(Theme.text)
                .frame(width: 44, height: 44, alignment: .trailing).contentShape(Rectangle())
        }
        .buttonStyle(Bare())
        .accessibilityLabel(label)
    }
}

/// One quant: size, speed on this phone, and its download.
private struct QuantRow: View {
    let variant: ModelVariant
    let commit: String?
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var speeds: SpeedEstimates

    private var estimate: SpeedEstimates.Estimate? { speeds.estimates[variant.id] }
    private var cannotRun: Bool { estimate.map { !$0.fits || $0.unsupported != nil } ?? false }

    var body: some View {
        VStack(spacing: 0) {
            RowLine()
            QuantColumns {
                VStack(alignment: .leading, spacing: 0) {
                    Text(variant.quantLabel).scaled(16, .semibold).minimumScaleFactor(0.7)
                    if let state { Text(state).font(.system(size: 13).monospacedDigit()).foregroundStyle(Theme.muted) }
                }
                .lineLimit(1)
                Text(variant.gib).font(.system(size: 16).monospacedDigit()).foregroundStyle(Theme.muted)
                speed
                DownloadControl(variant: variant, downloads: downloads, disabled: cannotRun).padding(.trailing, -12.5)
            }
            if let error = downloads.error(of: variant) {
                Text(error).scaled(13).foregroundStyle(Theme.figure).frame(maxWidth: .infinity, alignment: .leading).padding(.bottom, 10)
            }
        }
    }

    /// What is happening to it, under its name, so that every row is as tall as the others.
    private var state: String? {
        if engine.isBringing(variant) { return "Loading…" }
        return switch downloads.stage(of: variant) {
        case .running(let fraction): "Downloading, \(Int(fraction * 100))%"
        case .waiting: "Waiting"
        case .noNetwork: downloads.waitingText
        case .stopped(let fraction): "Stopped at \(Int(fraction * 100))%"
        case nil: nil
        }
    }

    @ViewBuilder private var speed: some View {
        if let measured = engine.chatSpeeds[variant.id] {
            figure(speedLabel(measured))
        } else if speeds.running.contains(variant.id) {
            Spinner().frame(height: 44).accessibilityElement().accessibilityLabel("Calculating speed")
        } else if cannotRun {
            Text(estimate?.unsupported == nil ? "Too big" : "Can’t run").scaled(13).foregroundStyle(Theme.muted)
        } else if let predicted = estimate?.decode_tokens_per_second {
            figure(speedLabel(engine.corrected(predicted, streamed: estimate?.streamed ?? false)))
        } else {
            ClockButton(label: "Estimate speed of \(variant.quantLabel)") { speeds.request(variant, commit: commit) }
        }
    }

    private func figure(_ text: String) -> some View {
        Text(text).font(.system(size: 16, weight: .semibold).monospacedDigit())
    }
}
