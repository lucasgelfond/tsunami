import Foundation

/// The models the lists show: those on the phone, and ours that are not.
@MainActor
final class ModelMenu: ObservableObject {
    /// On the phone, ours first.
    @Published private(set) var mine: [ModelVariant] = []
    /// Our models with no quant on the phone, one of each, and any the person had put in the
    /// menu earlier versions had.
    @Published private(set) var recommended: [ModelVariant] = []
    var all: [ModelVariant] { mine + recommended }

    /// The menu of earlier versions, only read.
    private let saved: [ModelVariant] = UserDefaults.standard.data(forKey: "tsunami_model_menu")
        .flatMap { try? JSONDecoder().decode([ModelVariant].self, from: $0) } ?? []

    init() { refresh() }

    /// Read the model folder again: a download ended, or a model was deleted.
    func refresh() {
        let variants = ModelCatalog.variants
        Task.detached(priority: .userInitiated) { [saved] in
            let here = variants.filter(ModelCatalog.isOnPhone)
            await self.show(here, saved: saved)
        }
    }

    private func show(_ here: [ModelVariant], saved: [ModelVariant]) {
        // One of each base model, in our order.
        var bases = Set<String>()
        let ours = ModelCatalog.suggested.filter { bases.insert($0.menuTitle).inserted }
        let order = ours.map(\.menuTitle)
        let place = { (model: ModelVariant) in order.firstIndex(of: model.menuTitle) ?? order.count }
        let mine = here.enumerated().sorted { (place($0.element), $0.offset) < (place($1.element), $1.offset) }.map(\.element)
        let have = Set(mine.map(\.menuTitle)), ids = Set(mine.map(\.id))
        var listed = Set<String>()
        let recommended = (ours.filter { !have.contains($0.menuTitle) } + saved.filter { !ids.contains($0.id) && !have.contains($0.menuTitle) })
            .filter { listed.insert($0.menuTitle).inserted }
        if mine != self.mine { self.mine = mine }
        if recommended != self.recommended { self.recommended = recommended }
    }
}
