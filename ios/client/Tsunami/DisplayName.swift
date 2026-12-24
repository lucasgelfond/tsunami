import Foundation

extension ModelVariant {
    /// The name every screen shows for a model: the finetune's own ("Caveling 2 Mini"), the
    /// same in Select model, Models, the first pick, a profile's page and the chat's model
    /// button. `menuTitle` stays for grouping quants of one model, never for display.
    var displayName: String { shortTitle }
}
