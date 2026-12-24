import SwiftUI

/// What the Storage page reads and does, apart from how it looks. The sources are given, so that tests can stand in for the phone.
@MainActor
final class StorageModel: ObservableObject {
    struct Sources {
        var models: () -> [StorageModelRow]
        var remove: (StorageModelRow) -> Void
        var free: () -> Int64
        var stateDirectory: URL
        /// What WebKit's disk cache for artifact pages takes, or nil where it cannot be measured; and emptying it.
        var artifactBytes: () -> Int64?
        var clearArtifacts: () async -> Void
    }

    private let sources: Sources
    @Published private(set) var rows: [StorageModelRow] = []
    @Published private(set) var artifactBytes: Int64 = 0
    /// False where the cache's folder was not found: its size is then shown as unknown.
    @Published private(set) var artifactMeasured = true
    @Published private(set) var stateBytes: Int64 = 0
    @Published private(set) var free: Int64 = 0
    /// The saved conversation states exist only once the KV cache on disk does: the row is there only then.
    @Published private(set) var hasConversationState = false
    @Published var asking: StorageAsk?
    @Published var info: StorageCache?

    init(_ sources: Sources) {
        self.sources = sources
        refresh()
    }

    var summary: StorageSummary {
        StorageSummary(models: rows.reduce(0) { $0 + $1.bytes }, cache: artifactBytes + stateBytes, free: free)
    }

    func refresh() {
        rows = sources.models()
        let measured = sources.artifactBytes()
        artifactMeasured = measured != nil
        artifactBytes = measured ?? 0
        var isDirectory: ObjCBool = false
        hasConversationState = FileManager.default.fileExists(atPath: sources.stateDirectory.path, isDirectory: &isDirectory) && isDirectory.boolValue
        stateBytes = hasConversationState ? StorageDisk.bytes(at: sources.stateDirectory) : 0
        free = sources.free()
    }

    func askRemove(_ row: StorageModelRow) { asking = .remove(row) }
    func askClear(_ cache: StorageCache) { asking = .clear(cache, bytes: cache == .artifacts ? artifactBytes : stateBytes) }

    /// The person said yes.
    func confirm() {
        guard let ask = asking else { return }
        asking = nil
        switch ask {
        case .remove(let row): sources.remove(row)
        case .clear(.artifacts, _):
            Task { await sources.clearArtifacts(); refresh() }
            return
        case .clear(.conversationState, _):
            // The folder stays: what keeps the states may be writing into it.
            let fm = FileManager.default
            for name in (try? fm.contentsOfDirectory(atPath: sources.stateDirectory.path)) ?? [] { try? fm.removeItem(at: sources.stateDirectory.appendingPathComponent(name)) }
        }
        refresh()
    }

    /// The models on this phone and what takes them off.
    static func live(engine: EngineController, downloads: DownloadManager) -> StorageModel {
        StorageModel(Sources(
            models: {
                let there = ModelCatalog.variants.reduce(into: [ModelVariant]()) { list, variant in
                    if !list.contains(where: { $0.id == variant.id }), ModelCatalog.isOnPhone(variant) { list.append(variant) }
                }
                return there.map { variant in
                    let own = variant.downloadFiles.reduce(Int64(0)) { $0 + StorageDisk.bytes(at: ModelCatalog.localURL(for: $1.fileName)) }
                    let draft = ownDraft(of: variant, among: there)
                    return StorageModelRow(id: variant.id, name: variant.menuTitle, quant: ModelName.quant(in: variant.quantLabel) ?? variant.quantLabel,
                                           bytes: own + (draft.map { StorageDisk.bytes(at: ModelCatalog.localURL(for: $0.fileName)) } ?? 0))
                }
            },
            remove: { row in
                guard let variant = ModelCatalog.variants.first(where: { $0.id == row.id }) else { return }
                let there = ModelCatalog.variants.filter { ModelCatalog.isOnPhone($0) }
                let draft = ownDraft(of: variant, among: there)
                if engine.loadedVariant?.id == variant.id { engine.unload() }
                downloads.delete(variant: variant)
                if let draft { downloads.deleteDraft(draft) }
            },
            free: StorageDisk.freeBytes,
            stateDirectory: StorageDisk.conversationStateDirectory,
            artifactBytes: {
                #if DEBUG
                if FileManager.default.fileExists(atPath: ArtifactWebCache.seedFile.path) { return StorageDisk.bytes(at: ArtifactWebCache.seedFile) }
                #endif
                return ArtifactWebCache.bytes()
            },
            clearArtifacts: {
                #if DEBUG
                try? FileManager.default.removeItem(at: ArtifactWebCache.seedFile)
                #endif
                await ArtifactWebCache.clear()
            }))
    }

    /// A drafter on the phone that no other model there uses goes with its model.
    private static func ownDraft(of variant: ModelVariant, among there: [ModelVariant]) -> DraftSpec? {
        guard let draft = variant.draft, ModelCatalog.isDraftDownloaded(draft),
              !there.contains(where: { $0.id != variant.id && $0.draft?.id == draft.id }) else { return nil }
        return draft
    }
}

/// The page as the app opens it: it keeps its own model while it is open.
struct StorageScreen: View {
    @StateObject private var model: StorageModel
    init(engine: EngineController, downloads: DownloadManager) { _model = StateObject(wrappedValue: .live(engine: engine, downloads: downloads)) }
    var body: some View { StorageView(model: model) }
}

/// Storage: what Tsunami keeps on the phone, and how to give it back. Colors are the system's own.
struct StorageView: View {
    @Environment(\.pageDismiss) private var dismiss
    @ObservedObject var model: StorageModel

    var body: some View {
        ScrollView {
            VStack(spacing: 12) {
                header
                card.padding(.top, 10)
                heading("Models")
                list {
                    ForEach(Array(model.rows.enumerated()), id: \.element.id) { index, row in
                        if index > 0 { line }
                        modelRow(row)
                    }
                    if model.rows.isEmpty {
                        Text("No models on this iPhone").scaled(17).foregroundStyle(.secondary).frame(maxWidth: .infinity, minHeight: 56, alignment: .leading).padding(.horizontal, 16)
                    }
                }
                heading("Application cache")
                list {
                    if model.hasConversationState {
                        cacheRow(.conversationState, bytes: model.stateBytes)
                        line
                    }
                    cacheRow(.artifacts, bytes: model.artifactBytes, known: model.artifactMeasured)
                }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 24)
        }
        .background(Color(uiColor: .systemBackground).ignoresSafeArea())
        .alert(model.asking?.title ?? "", isPresented: Binding(get: { model.asking != nil }, set: { if !$0 { model.asking = nil } }), presenting: model.asking) { ask in
            Button(ask.button, role: .destructive) { model.confirm() }
            Button("Cancel", role: .cancel) {}
        } message: { ask in
            Text(ask.message)
        }
        .onAppear {
            model.refresh()
            #if DEBUG
            if DebugScreen.asked == .storageInfo { model.info = model.hasConversationState ? .conversationState : .artifacts }
            #endif
        }
    }

    private var header: some View {
        ZStack {
            Text("Storage").scaled(17, .semibold).accessibilityAddTraits(.isHeader)
            HStack {
                Button { dismiss() } label: {
                    GlyphIcon(.chevronBack, size: 20, line: 2.2).foregroundStyle(.secondary)
                        .frame(width: 48, height: 48).background(Color(uiColor: .secondarySystemFill), in: Circle())
                }
                .buttonStyle(Bare())
                .accessibilityLabel("Back")
                Spacer()
            }
        }
    }

    private var card: some View {
        let summary = model.summary
        return VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                Text(summary.headline).scaled(30, .semibold).tracking(-0.3).monospacedDigit().lineLimit(1)
                    .accessibilityIdentifier("storage-used")
                Spacer(minLength: 8)
                Text(summary.freeText).scaled(16).foregroundStyle(.secondary).monospacedDigit().lineLimit(1).minimumScaleFactor(0.7)
                    .accessibilityIdentifier("storage-free")
            }
            GeometryReader { proxy in
                let widths = summary.bar(width: proxy.size.width - (summary.cache > 0 && summary.models > 0 ? 2 : 0))
                HStack(spacing: 2) {
                    if widths.models > 0 {
                        Rectangle().fill(Theme.weightsPart).frame(width: widths.models)
                            .overlay { if let label = summary.modelsLabel(width: widths.models) { Text(label).scaled(13, .semibold).foregroundStyle(.white).fixedSize() } }
                    }
                    if widths.cache > 0 { Rectangle().fill(Theme.contextPart).frame(width: widths.cache) }
                    Spacer(minLength: 0)
                }
            }
            .frame(height: 40)
            .background(Color(uiColor: .tertiarySystemFill))
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .padding(.top, 18)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Models \(StorageText.size(summary.models)), application cache \(StorageText.size(summary.cache)), free \(StorageText.size(summary.free))")
            HStack(spacing: 12) {
                legend("Models", Theme.weightsPart)
                legend("Application cache", Theme.contextPart)
                legend("Free", Color(uiColor: .tertiarySystemFill))
            }
            .scaled(13).foregroundStyle(.secondary).lineLimit(1).fixedSize(horizontal: false, vertical: true)
            .padding(.top, 12)
        }
        .padding(.top, 20).padding([.horizontal, .bottom], 16)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 20))
    }

    private func legend(_ title: String, _ color: Color) -> some View {
        HStack(spacing: 6) { Circle().fill(color).frame(width: 8, height: 8); Text(title) }
    }

    private func heading(_ title: String) -> some View {
        Text(title).scaled(15, .semibold).foregroundStyle(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 4).padding(.top, 6)
            .accessibilityAddTraits(.isHeader)
    }

    private func list<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        VStack(spacing: 0, content: content)
            .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 20))
            .clipShape(RoundedRectangle(cornerRadius: 20))
    }

    private var line: some View { Rectangle().fill(Color(uiColor: .separator)).frame(height: 0.5).padding(.leading, 16) }

    private func modelRow(_ row: StorageModelRow) -> some View {
        HStack(spacing: 14) {
            (Text(row.name) + Text(" (\(row.quant))").foregroundStyle(.secondary)).scaled(17).lineLimit(2)
                .frame(maxWidth: .infinity, alignment: .leading)
            Text(StorageText.size(row.bytes)).scaled(17).foregroundStyle(.secondary).monospacedDigit()
            Button("Remove") { model.askRemove(row) }
                .scaled(17).foregroundStyle(Color(uiColor: .systemRed)).buttonStyle(Bare())
                .accessibilityIdentifier("remove-\(row.id)")
                .accessibilityLabel("Remove \(row.name)")
        }
        .padding(.horizontal, 16).frame(minHeight: 56)
        .accessibilityElement(children: .contain)
    }

    private func cacheRow(_ cache: StorageCache, bytes: Int64, known: Bool = true) -> some View {
        HStack(spacing: 14) {
            HStack(spacing: 8) {
                Text(cache.title).scaled(17).lineLimit(1)
                Button { model.info = cache } label: {
                    GlyphIcon(.info, size: 18, line: 2).foregroundStyle(Color(uiColor: .tertiaryLabel)).frame(width: 28, height: 28).contentShape(Rectangle())
                }
                .buttonStyle(Bare())
                .accessibilityLabel(cache == .artifacts ? "About the artifact cache" : "About conversation state")
                .accessibilityIdentifier("info-\(cache.rawValue)")
                .popover(isPresented: Binding(get: { model.info == cache }, set: { if !$0, model.info == cache { model.info = nil } })) {
                    Text(cache == .artifacts ? StorageText.artifactCacheInfo : StorageText.conversationStateInfo)
                        .scaled(15).lineSpacing(3).foregroundStyle(.primary)
                        .padding(.horizontal, 16).padding(.vertical, 14)
                        .frame(width: 300, alignment: .leading)
                        .presentationCompactAdaptation(.popover)
                        .presentationBackground(Color(uiColor: .tertiarySystemBackground))
                }
                Spacer(minLength: 0)
            }
            Text(known ? StorageText.size(bytes) : "Unknown").scaled(17).foregroundStyle(.secondary).monospacedDigit()
                .accessibilityIdentifier("size-\(cache.rawValue)")
            Button("Clear") { model.askClear(cache) }
                .scaled(17).foregroundStyle(Color(uiColor: .systemRed)).buttonStyle(Bare())
                .accessibilityIdentifier("clear-\(cache.rawValue)")
                .accessibilityLabel("Clear \(cache.title.lowercased())")
        }
        .padding(.horizontal, 16).frame(minHeight: 56)
    }
}
