import XCTest

/// Every label the demo tests look for, in one place. When a screen's wording changes, change it here.
/// Labels marked PENDING belong to screens that are still being built (tools, artifacts): they are
/// taken from SPEC.md and design/project, and have not been checked against the app.
enum Label {
    // Chat
    static let composer = "Chat with Tsunami"
    static let send = "Send"
    static let stop = "Stop"
    static let chats = "Chats"
    static let newSession = "New session"
    static let attach = "Add camera, photos or files"
    static let modelPill = "Model:"                    // "Model: <name>", matched by prefix
    static let replyFigures = "TTFT"                   // "TTFT 6.2s, 2.3 tok/s decode", matched by prefix
    static let errorDismiss = "Dismiss"
    // Select model sheet
    static let selectModel = "Select model"
    static let profileLink = "Profile"                 // "Profile, <value>", matched by prefix
    static let moreModelsLink = "Model settings"
    // Profiles
    static let profilesHeader = "Profile for"          // prefix
    static let newProfile = "New profile"
    static let save = "Save"
    static let moreContext = "More: Context"
    static let lessContext = "Less: Context"
    static let moreExperts = "More: Experts in memory"
    static let planned = "Planned"
    static let planning = "Planning"
    static let doesNotFit = "Doesn't fit"
    // More models and Hugging Face
    static let addFromHub = "Add other models from Hugging Face"
    static let searchHub = "Search Hugging Face"
    static let back = "Back"
    static let advanced = "Advanced"                    // last row of the Profile sheet (newer app), opens the profile page
    static let estimateSpeed = "Work out the speed of" // prefix: the clock
    static let calculating = "Working out the speed of" // prefix: the dots in its place
    static let downloadPrefix = "Download "            // "Download <name>, 1.0 GiB"
    static let downloaded = "Downloaded"
    // First launch
    static let hardwareRunning = "Running hardware profile"
    static let hardwareDone = "Hardware profile complete"
    static let pickModel = "Pick a model"
    static let pickHeader = "Pick your first model"
    static let chatButton = "Chat"
    // Sidebar, search, attach
    static let searchChats = "Search chats"
    static let addToChat = "Add to chat"
    static let hold = ["Pin", "Delete"]

    // Tools (confirmed against ToolViews.swift and ToolTests.swift on tsunami-app)
    static let allowOnce = "Allow once"
    static let alwaysAllow = "Always allow"
    static let refuse = "No"
    static let ranCode = "Ran code"
    static let toolsTile = "Tools"
    static let toolsScreen = "Tools"
    static let toolRows = ["Search the web", "Read web pages", "Run code", "Make and edit files"]
    static let levelAsk = "Ask", levelAlways = "Always", levelNever = "Never"
    // PENDING: artifacts
    static let play = "Play"
    static let askForChange = "Ask for a change"
    static let artifactTitle = "Marble Run"
}

/// The chats demo mode makes (Tsunami/DemoMode.swift): the only chat titles a store picture may show.
let preparedTitles = ["Three days in Lisbon", "Sourdough starter tips", "Rust or Python for a CLI", "Why is the sky blue",
                      "Cover letter feedback", "Names for a houseplant", "Compound interest, quickly"]

/// What the clips and pictures ask the model.
enum Ask {
    static let first = "How does a refrigerator keep food cold?"
    static let followUp = "Why is the back of it warm?"
    static let code = "If I save $6,000 a year at 6% for 30 years, what do I end up with?"
    static let game = "Make a 3D marble game I can play with my thumb"
    static let web = "What changed in Metal this year?"
}
