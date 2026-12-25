import SwiftUI

/// The first launch: measure this iPhone, then pick a model and go to the chat.
struct OnboardingView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var menu: ModelMenu
    /// Skip hardware profiling and start directly on model selection when the device is already measured.
    var startOnPick = false
    /// Chat with this model: it is on the phone.
    let onReady: (ModelVariant) -> Void

    @StateObject private var hardware = HardwareProfile()
    @State private var picking: Bool

    init(
        engine: EngineController,
        downloads: DownloadManager,
        speeds: SpeedEstimates,
        menu: ModelMenu,
        startOnPick: Bool = false,
        onReady: @escaping (ModelVariant) -> Void
    ) {
        self.engine = engine
        self.downloads = downloads
        self.speeds = speeds
        self.menu = menu
        self.startOnPick = startOnPick
        self.onReady = onReady
        #if DEBUG
        _picking = State(initialValue: startOnPick || [.onPick, .onDownload, .onReady].contains(DebugScreen.asked))
        #else
        _picking = State(initialValue: startOnPick)
        #endif
    }

    var body: some View {
        Group {
            if picking {
                PickModel(engine: engine, downloads: downloads, speeds: speeds, menu: menu, onReady: onReady)
                    .transition(.opacity)
            } else {
                HardwareScreen(hardware: hardware) { withAnimation(.easeOut(duration: 0.25)) { picking = true } }
            }
        }
        .foregroundStyle(Theme.text)
        .background(Theme.ground.ignoresSafeArea())
        .interactiveDismissDisabled()
        .task {
            guard !picking else { return }
            await hardware.run(estimating: menu, with: speeds)
        }
    }
}

/// The engine's measurements of this iPhone as they are taken (`/api/hardware`).
@MainActor
final class HardwareProfile: ObservableObject {
    struct Row: Decodable, Identifiable {
        let key: String
        let value: String?
        let details: [[String]]
        let done: Bool
        var id: String { key }
        var title: String {
            switch key {
            case "storage": return "Storage speed"
            case "memory": return "Memory speed"
            case "gpu": return "GPU math"
            case "unpacking": return "Unpacking quants"
            case "kv": return "KV cache"
            default: return "Initial model estimate"
            }
        }
    }
    private struct Status: Decodable {
        let state: String
        let progress: Double
        let active: String?
        let rows: [Row]
    }

    @Published private(set) var rows: [Row] = ["storage", "memory", "gpu", "unpacking", "kv", "models"].map { Row(key: $0, value: nil, details: [], done: false) }
    @Published private(set) var activeKey: String?
    @Published private(set) var isDone = false
    /// Never falls: what is read, or what the time taken last suggests, whichever is more.
    @Published private(set) var progress = 0.0

    private static let url = EngineController.baseURL.appendingPathComponent("api/hardware")
    private static let secondsKey = "tsunami_hardware_seconds"

    /// Whether the measurements every model needs are all stored; nil while the engine starts.
    static func isMeasured() async -> Bool? {
        guard let (data, _) = try? await URLSession.engine.data(from: url),
              let status = try? JSONDecoder().decode(Status.self, from: data) else { return nil }
        return status.state == "done"
    }

    /// How much of the bar measuring takes; our models' estimates take the rest.
    private static let measuring = 0.75

    /// Measure until done, then work out our models. A run the app's suspension cut short
    /// starts again: what it had read is stored, so it goes on from there.
    func run(estimating menu: ModelMenu, with speeds: SpeedEstimates) async {
        // Only planning is left for the last row if the files' headers are here by then.
        speeds.fetchHeaders(of: menu.all)
        let usual = max(UserDefaults.standard.double(forKey: Self.secondsKey), 45)
        let began = Date()
        let models = rows.last!
        while !Task.isCancelled {
            if let (data, _) = try? await URLSession.engine.data(from: Self.url),
               let status = try? JSONDecoder().decode(Status.self, from: data) {
                if !status.rows.isEmpty { rows = status.rows + [models] }
                activeKey = status.active
                let seconds = Date().timeIntervalSince(began)
                progress = max(progress, Self.measuring * max(status.progress, min(0.95, 1 - exp(-1.6 * seconds / usual))))
                if status.state == "done" {
                    // A run that found everything stored says nothing of how long one takes.
                    if seconds > 5 { UserDefaults.standard.set(seconds, forKey: Self.secondsKey) }
                    break
                }
                if status.state != "running" {
                    var start = URLRequest(url: Self.url)
                    start.httpMethod = "POST"
                    _ = try? await URLSession.engine.data(for: start)
                }
            }
            try? await Task.sleep(for: .milliseconds(400))
        }
        activeKey = models.key
        var details: [[String]] = []
        let all = menu.all
        for (index, model) in all.enumerated() {
            guard !Task.isCancelled else { return }
            if let estimate = await speeds.settle(model), estimate.fits, let speed = estimate.decode_tokens_per_second {
                details.append([model.displayName, "\(contextLabel(estimate.context_tokens)), ~\(speedLabel(speed)) tok/s"])
            }
            rows[rows.count - 1] = Row(key: models.key, value: nil, details: details, done: false)
            progress = max(progress, Self.measuring + (1 - Self.measuring) * Double(index + 1) / Double(all.count))
        }
        rows[rows.count - 1] = Row(key: models.key, value: details.isEmpty ? nil : "\(details.count) model\(details.count == 1 ? "" : "s")", details: details, done: true)
        activeKey = nil
        progress = 1
        withAnimation(.easeOut(duration: 0.4)) { isDone = true }
        // The finer figures no load waits on are taken now, while the person picks a model and it downloads: the phone is idle
        // and nothing is loading. The engine waits out any load or reply, and does it in short jobs.
        var refine = URLRequest(url: Self.url.appendingPathComponent("refine"))
        refine.httpMethod = "POST"
        _ = try? await URLSession.engine.data(for: refine)
    }
}

private struct HardwareScreen: View {
    @ObservedObject var hardware: HardwareProfile
    let next: () -> Void
    /// The rows the person has open; none until they tap one, and the running row is open.
    @State private var chosen: Set<String>?
    private var running: String? {
        HardwareProfileState.activeRowKey(
            rows: hardware.rows.map { .init(key: $0.key, done: $0.done) },
            reportedActive: hardware.activeKey
        )
    }
    private var open: Set<String> { chosen ?? (hardware.isDone ? [] : Set([running].compactMap { $0 })) }

    var body: some View {
        GeometryReader { screen in
            ScrollView {
                VStack(spacing: 0) {
                    TsunamiWave(color: Theme.main, fill: hardware.progress)
                        .frame(width: 196, height: 134)
                        .padding(.top, 52)
                    Text(hardware.isDone ? "Hardware profile complete" : "Running hardware profile")
                        .scaled(22, .semibold)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                        .frame(height: 28)
                        .padding(.top, 38)
                    ZStack {
                        if !hardware.isDone {
                            GeometryReader { proxy in
                                Capsule().fill(Theme.button)
                                    .overlay(alignment: .leading) { Capsule().fill(Theme.main).frame(width: proxy.size.width * hardware.progress) }
                            }
                            .animation(.linear(duration: 0.4), value: hardware.progress)
                            .accessibilityElement()
                            .accessibilityLabel("Hardware profile")
                            .accessibilityValue("\(Int(hardware.progress * 100))%")
                        }
                    }
                    .frame(height: 6)
                    .padding(.top, 22)
                    rows.padding(.top, 34)
                    Spacer(minLength: 24)
                    if hardware.isDone { WhiteButton(title: "Pick a model", action: next) }
                }
                .padding(.horizontal, 24)
                .frame(minHeight: screen.size.height)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        #if DEBUG
        .onAppear { if DebugScreen.asked == .startOpen { chosen = Set(hardware.rows.map(\.key)) } }
        #endif
    }

    private var rows: some View {
        VStack(spacing: 0) {
            ForEach(hardware.rows) { row in
                let shown = open.contains(row.key) && !row.details.isEmpty
                RowLine()
                VStack(spacing: 0) {
                    HStack(spacing: 10) {
                        Text(row.title)
                        Spacer()
                        if row.done {
                            if let value = row.value { Text(value).monospacedDigit() }
                            if !row.details.isEmpty {
                                GlyphIcon(.down, size: 16).rotationEffect(.degrees(shown ? 180 : 0)).padding(.trailing, -3.4)
                            }
                        } else if row.key == running {
                            Spinner().padding(.trailing, 1)
                        }
                    }
                    .scaled(18, .medium)
                    .foregroundStyle(row.done || row.key == running ? Theme.text : Theme.ring)
                    .frame(height: 60)
                    .contentShape(Rectangle())
                    .onTapGesture {
                        guard !row.details.isEmpty else { return }
                        var now = open
                        if now.remove(row.key) == nil { now.insert(row.key) }
                        withAnimation(.snappy(duration: 0.2)) { chosen = now }
                    }
                    .accessibilityAddTraits(row.done && !row.details.isEmpty ? .isButton : [])
                    if shown {
                        VStack(spacing: 0) {
                            ForEach(row.details, id: \.self) { detail in
                                HStack {
                                    Text(detail.first ?? "")
                                    Spacer()
                                    Text(detail.last ?? "").monospacedDigit()
                                }
                                .frame(height: 25.5)
                            }
                        }
                        .scaled(15)
                        .padding(.bottom, 14)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        }
    }
}

private struct PickModel: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var downloads: DownloadManager
    @ObservedObject var speeds: SpeedEstimates
    @ObservedObject var menu: ModelMenu
    let onReady: (ModelVariant) -> Void

    @State private var chosen: String?
    @State private var showMore = false

    private var model: ModelVariant? { menu.all.first { $0.id == chosen } ?? menu.all.first }
    /// The chosen model is coming down; stopping keeps what has arrived.
    private var progress: Double? {
        #if DEBUG
        if DebugScreen.asked == .onDownload { return 0.62 }
        #endif
        guard let model else { return nil }
        switch downloads.stage(of: model) {
        case .running(let fraction): return fraction
        case .noNetwork: return 0
        default: return nil
        }
    }
    /// With no network to start on, the button says so instead of a percentage that does not move.
    private var waitingText: String? {
        guard let model, downloads.stage(of: model) == .noNetwork else { return nil }
        return downloads.waitingText
    }
    /// Its plan, which the hardware profile or the download normally has ready.
    private var isPlanned: Bool { model.map { speeds.estimates[$0.id] != nil || speeds.failed.contains($0.id) } ?? false }

    var body: some View {
        let _ = downloads.revision
        VStack(alignment: .leading, spacing: 0) {
            Text("Pick your first model").scaled(30, .semibold).tracking(-0.4).frame(height: 34).padding(.top, 6).padding(.bottom, 24)
            ScrollView {
                VStack(spacing: 12) {
                    table
                    SheetLink(title: "More models", card: Theme.card, height: 58, corner: 24) { showMore = true }
                }
                .opacity(progress == nil ? 1 : 0.4)
                .allowsHitTesting(progress == nil)
            }
            .scrollBounceBehavior(.basedOnSize)
            if let model { button(for: model) }
        }
        .padding(.horizontal, 20)
        .task { speeds.workOut(menu.all) }
        #if DEBUG
        .onAppear { chosen = menu.all.first { $0.menuTitle.contains("Qwen") }?.id }
        #endif
        .onChange(of: menu.all) { _, items in speeds.workOut(items) }
        .onChange(of: downloads.revision) { _, _ in loadWhenReady() }
        .onChange(of: isPlanned) { _, _ in loadWhenReady() }
        .page(isPresented: $showMore) {
            MoreModelsView(engine: engine, downloads: downloads, speeds: speeds, menu: menu, title: "More models")
        }
    }

    /// Loading starts as soon as the model is here and planned, so the chat is ready sooner.
    private func loadWhenReady() {
        guard let model, ModelCatalog.isDownloaded(model), isPlanned, engine.chatModel?.id != model.id || engine.state == "idle" else { return }
        engine.setDefaultProfile(nil, of: model)
        engine.loadForChat(model)
    }

    private var table: some View {
        VStack(spacing: 0) {
            ModelColumnsHeader(widths: .firstLaunch, first: "Name")
            ForEach(Array(menu.all.enumerated()), id: \.element.id) { index, item in
                if index > 0 { RowLine(leading: 30) }
                ModelColumns(widths: .firstLaunch, model: item, gib: item.gib, figures: engine.figures(for: item, speeds: speeds), speeds: speeds, isChosen: item.id == model?.id) {
                    HStack(spacing: 10) {
                        RadioMark(on: item.id == model?.id)
                        Text(item.displayName).scaled(16, .medium).lineLimit(1)
                    }
                } icon: {
                    EmptyView()
                }
                .contentShape(Rectangle())
                .onTapGesture { Haptics.tick(); chosen = item.id }
            }
        }
        .padding(EdgeInsets(top: 4, leading: 20, bottom: 6, trailing: 20))
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 24))
    }

    @ViewBuilder private func button(for model: ModelVariant) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            if let error = downloads.error(of: model) { Text(error).font(.footnote).foregroundStyle(Theme.figure) }
            if let progress, waitingText == nil {
                DownloadLeftLine(fraction: progress)
                    .frame(maxWidth: .infinity, minHeight: 16, alignment: .leading)
            } else if progress == nil, ModelCatalog.isDownloaded(model), !isPlanned {
                OptimizingLine(engine: engine)
                    .frame(maxWidth: .infinity, minHeight: 16, alignment: .leading)
            }
            if let progress {
                Button { downloads.stop(variant: model) } label: {
                    HStack(spacing: 10) {
                        RoundedRectangle(cornerRadius: 3).frame(width: 12, height: 12)
                        Text(waitingText ?? "Downloading, \(Int(progress * 100))%")
                    }
                    .font(.system(size: 17, weight: .semibold).monospacedDigit())
                    .frame(maxWidth: .infinity)
                    .frame(height: 52)
                    .background {
                        GeometryReader { proxy in
                            Theme.inset.overlay(alignment: .leading) {
                                Theme.ring.frame(width: proxy.size.width * progress)
                            }
                        }
                    }
                    .clipShape(Capsule())
                    .animation(.linear(duration: 0.3), value: progress)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(waitingText.map { "\($0). Stop" } ?? "Stop downloading, \(Int(progress * 100))%")
            } else if ModelCatalog.isDownloaded(model) {
                if isPlanned {
                    WhiteButton(title: "Chat") { onReady(model) }
                } else {
                    HStack(spacing: 10) {
                        Spinner(color: Theme.ground)
                        Text("Optimizing").scaled(18, .semibold).foregroundStyle(Theme.onMain)
                    }
                    .frame(maxWidth: .infinity).frame(height: 52).background(Theme.main, in: Capsule())
                    .accessibilityElement(children: .combine)
                }
            } else {
                WhiteButton(title: "Download \(model.gib) GiB, optimize, and use") { downloads.download(variant: model) }
            }
        }
    }
}

/// Above the download button: single-line ETA from this phone's own pace so far (reserved height
/// above the button so the button itself never shifts). Nothing until a tenth is done.
struct DownloadLeftLine: View {
    let fraction: Double
    @State private var began = Date()

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            if let line = LoadWaitText.downloadEstimate(done: fraction, total: 1, elapsed: context.date.timeIntervalSince(began)) {
                Text(line)
                    .scaled(11).foregroundStyle(Theme.muted).monospacedDigit()
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
                    .allowsTightening(true)
                    .accessibilityIdentifier("download-left")
            }
        }
    }
}

/// Above "Optimizing": what the engine is doing for this model now, in the load line's words; before it has started, what
/// the step is for.
struct OptimizingLine: View {
    @ObservedObject var engine: EngineController

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            let steps = engine.phases.map { phase in
                LoadProgress.Step(key: phase.key, state: phase.state, detail: phase.detail, fraction: phase.progress,
                                  elapsed: engine.phaseStarted[phase.key].map { context.date.timeIntervalSince($0) } ?? phase.seconds)
            }
            Text(steps.contains { $0.state == "running" }
                ? LoadWaitText.line(model: engine.chatModel?.displayName ?? "the model", stage: engine.stage, steps: steps,
                                    firstTime: engine.calibrationRecordCount == 0, sinceChange: 0)
                : "Working out how much memory this model can use. Only the first time.")
                .scaled(11).foregroundStyle(Theme.muted).monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.6)
                .allowsTightening(true)
                .accessibilityIdentifier("optimizing-step")
        }
    }
}

struct WhiteButton: View {
    let title: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            Text(title).scaled(18, .semibold).foregroundStyle(Theme.onMain)
                .frame(maxWidth: .infinity).frame(height: 52).background(Theme.main, in: Capsule())
        }
        .buttonStyle(.plain)
    }
}
