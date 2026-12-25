import Foundation
import UIKit

@MainActor
final class DownloadManager: NSObject, ObservableObject {
    struct ActiveDownload {
        let fileName: String
        var bytesWritten: Int64
        var totalBytes: Int64
        var bytesPerSecond: Double
        var sourceLabel: String
        var isPaused: Bool
    }

    @Published private(set) var activeDownloads: [String: ActiveDownload] = [:]
    @Published private(set) var errors: [String: String] = [:]
    @Published var revision: Int = 0
    /// Called with the file name when a file is complete and in place.
    var onFinished: ((String) -> Void)?

    private var tasks: [String: URLSessionDownloadTask] = [:]
    private var resumeDataMap: [String: Data] = [:]
    private var fallbackURLs: [String: URL] = [:]
    private var speedTrackers: [String: (Date, Int64)] = [:]
    /// One session for large files while mobile data is off, and one for the rest: a session's
    /// network rules are fixed when it is made.
    private lazy var wifiSession = URLSession(configuration: DownloadPolicy.configuration(forBytes: .max, allowsCellular: false), delegate: self, delegateQueue: nil)
    private lazy var anySession = URLSession(configuration: DownloadPolicy.configuration(forBytes: .max, allowsCellular: true), delegate: self, delegateQueue: nil)
    private var defaults: UserDefaults = .standard
    private var allowsCellular: Bool { DownloadPolicy.allowsCellular(defaults) }
    private func session(forBytes bytes: Int64) -> URLSession { allowsCellular || bytes < DownloadPolicy.largeBytes ? anySession : wifiSession }
    /// Files with no network to start on, and how each was asked for, to start again when mobile data is allowed.
    private var waitingForNetwork: [String: (primary: URL, bytes: Int64, label: String)] = [:]
    private var startedAsked: [String: (URL, Int64, String)] = [:]
    private var lastAllowed = false
    private var defaultsObserver: NSObjectProtocol?

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        super.init()
        lastAllowed = allowsCellular
        // The switch lives in the iOS Settings app: its change arrives when the app is opened again.
        NotificationCenter.default.addObserver(forName: UIApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.cellularSettingChanged() }
        }
        defaultsObserver = NotificationCenter.default.addObserver(forName: UserDefaults.didChangeNotification, object: defaults, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.cellularSettingChanged() }
        }
    }

    /// Turned on: what waits for Wi-Fi goes over mobile data now. Turned off: what is under way goes on,
    /// and what is asked for after this waits again.
    func cellularSettingChanged() {
        let allowed = allowsCellular
        defer { lastAllowed = allowed }
        guard allowed, !lastAllowed else { return }
        for (fileName, request) in waitingForNetwork {
            waitingForNetwork[fileName] = nil
            tasks.removeValue(forKey: fileName)?.cancel()
            startFile(fileName: fileName, primaryURL: request.primary, fallbackURL: nil, expectedBytes: request.bytes, sourceLabel: request.label)
        }
    }

    /// What a row says of a download with no network to start on.
    var waitingText: String { DownloadPolicy.waitingText(allowsCellular: allowsCellular) }

    /// The file has no network to start on yet.
    func isWaitingForNetwork(_ fileName: String) -> Bool { waitingForNetwork[fileName] != nil }

    var hasActiveDownloads: Bool {
        !activeDownloads.values.filter { !$0.isPaused }.isEmpty
    }

    /// Models accepted and not finished, in order: the first is coming down, the rest wait.
    @Published private(set) var queue: [ModelVariant] = []

    /// Where a model's download is.
    enum Stage: Equatable {
        case waiting, noNetwork, running(Double), stopped(Double)
        var fraction: Double { if case .running(let f) = self { f } else if case .stopped(let f) = self { f } else { 0 } }
    }

    func stage(of variant: ModelVariant) -> Stage? {
        if let place = queue.firstIndex(where: { $0.id == variant.id }), place > 0 { return .waiting }
        if variant.downloadFiles.contains(where: { isWaitingForNetwork($0.fileName) }) { return .noNetwork }
        guard let progress = progress(of: variant) else { return queue.contains { $0.id == variant.id } ? .running(0) : nil }
        return progress.isPaused ? .stopped(progress.fraction) : .running(progress.fraction)
    }

    /// Take `variant` into the queue, if the phone has room for it beside everything
    /// accepted before it.
    func download(variant: ModelVariant, includeDraft: Bool = false) {
        guard !queue.contains(where: { $0.id == variant.id }), !ModelCatalog.isDownloaded(variant) else { return }
        errors[variant.fileName] = nil
        queue.append(variant)
        ModelCatalog.remember(variant)
        let accepted = queue
        let written = activeDownloads.mapValues(\.bytesWritten)
        Task {
            let room = await Task.detached(priority: .userInitiated) { Self.room(for: accepted, written: written) }.value
            #if DEBUG
            let simulated = ProcessInfo.processInfo.environment["TSUNAMI_DOWNLOADS"] != nil // made-up files: no room needed
            #else
            let simulated = false
            #endif
            guard room.left >= 1 << 30 || simulated else {
                queue.removeAll { $0.id == variant.id }
                let free = ByteCountFormatter.string(fromByteCount: max(room.left + room.needed, 0), countStyle: .file)
                errors[variant.fileName] = "Needs \(variant.gib) GiB. This iPhone has \(free) free for it."
                return
            }
            if queue.first?.id == variant.id { startFiles(of: variant) }
        }
        if includeDraft, let draft = variant.draft, !ModelCatalog.isDraftDownloaded(draft) { downloadDraft(draft) }
    }

    /// What is left of the phone's free space once all of `accepted` is written, and what its
    /// last one still needs.
    private nonisolated static func room(for accepted: [ModelVariant], written: [String: Int64]) -> (left: Int64, needed: Int64) {
        let free = (try? ModelCatalog.modelsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? .max
        let missing = accepted.map { variant in
            variant.downloadFiles.reduce(Int64(0)) { sum, file in
                ModelCatalog.isComplete(file, exact: file.fileName != variant.fileName || variant.parts != nil)
                    ? sum : sum + max(file.bytes - (written[file.fileName] ?? 0), 0)
            }
        }
        return (free - missing.reduce(0, +), missing.last ?? 0)
    }

    /// Stop: a waiting one leaves the queue; the running one keeps what it has, for later.
    func stop(variant: ModelVariant) {
        let running = queue.first?.id == variant.id
        queue.removeAll { $0.id == variant.id }
        if running {
            pause(variant: variant)
            startNext()
        }
    }

    private func startNext() { if let next = queue.first { startFiles(of: next) } }

    /// A file ended, well or not: when its model has no more coming, the next one starts.
    private func settleQueue(after fileName: String) {
        guard let first = queue.first, first.downloadFiles.contains(where: { $0.fileName == fileName }) else { return }
        if error(of: first) != nil {
            pause(variant: first)
        } else if first.downloadFiles.contains(where: { tasks[$0.fileName] != nil }) {
            return
        }
        queue.removeFirst()
        startNext()
    }

    /// Start (or go on with) every file of `variant` not on the phone yet.
    private func startFiles(of variant: ModelVariant) {
        if let projector = variant.projector, !ModelCatalog.isComplete(projector, exact: true) {
            startFile(fileName: projector.fileName, primaryURL: projector.url, fallbackURL: nil,
                      expectedBytes: projector.bytes, sourceLabel: "Hugging Face")
        }
        for file in variant.files where !ModelCatalog.isComplete(file, exact: variant.parts != nil) {
            let mirrored = variant.parts == nil && variant.r2URL != variant.hfURL
            startFile(
                fileName: file.fileName,
                primaryURL: mirrored ? variant.r2URL : file.url,
                fallbackURL: mirrored ? variant.hfURL : nil,
                expectedBytes: file.bytes,
                sourceLabel: mirrored ? "Cloudflare R2" : "Hugging Face"
            )
        }
    }

    /// A download of `variant` under way, its files taken together.
    func progress(of variant: ModelVariant) -> (fraction: Double, isPaused: Bool)? {
        let active = variant.downloadFiles.compactMap { activeDownloads[$0.fileName] }
        guard !active.isEmpty else { return nil }
        var written: Int64 = 0
        var total: Int64 = 0
        for file in variant.downloadFiles {
            if let part = activeDownloads[file.fileName] {
                written += part.bytesWritten
                total += max(part.totalBytes, 1)
            } else {
                total += file.bytes
                if ModelCatalog.isComplete(file, exact: variant.parts != nil) { written += file.bytes }
            }
        }
        return (min(Double(written) / Double(max(total, 1)), 1), active.allSatisfy(\.isPaused))
    }

    func error(of variant: ModelVariant) -> String? { variant.downloadFiles.lazy.compactMap { self.errors[$0.fileName] }.first }
    func pause(variant: ModelVariant) { variant.downloadFiles.forEach { pause(fileName: $0.fileName) } }

    /// Stop, and drop the files of it that did finish.
    func cancel(variant: ModelVariant) {
        stop(variant: variant)
        for file in variant.downloadFiles {
            cancel(fileName: file.fileName)
            try? FileManager.default.removeItem(at: ModelCatalog.localURL(for: file.fileName))
        }
        ModelCatalog.filesChanged()
        revision += 1
    }

    // MARK: drafters

    /// Those Core ML is compiling, by their ids.
    @Published private var compiling: Set<String> = []
    /// Called with a drafter that is ready to use.
    var onDrafterReady: ((Drafter) -> Void)?

    func download(_ drafter: Drafter) {
        Drafters.keep(drafter)
        let missing = drafter.missingFiles
        guard !missing.isEmpty else { return compile(drafter) }
        for file in missing { startFile(fileName: file.fileName, primaryURL: file.url, fallbackURL: nil, expectedBytes: file.bytes, sourceLabel: "Hugging Face") }
    }

    func stop(_ drafter: Drafter) { drafter.files.forEach { pause(fileName: $0.fileName) } }

    func stage(of drafter: Drafter) -> Stage? {
        if compiling.contains(drafter.id) { return .running(1) }
        let active = drafter.files.compactMap { activeDownloads[$0.fileName] }
        guard !active.isEmpty else { return nil }
        if drafter.files.contains(where: { isWaitingForNetwork($0.fileName) }) { return .noNetwork }
        let toCome = drafter.missingFiles.reduce(Int64(0)) { $0 + $1.bytes - (activeDownloads[$1.fileName]?.bytesWritten ?? 0) }
        let fraction = 1 - Double(max(toCome, 0)) / Double(max(drafter.bytes, 1))
        return active.allSatisfy(\.isPaused) ? .stopped(fraction) : .running(fraction)
    }

    func error(of drafter: Drafter) -> String? { errors[drafter.id] ?? drafter.files.lazy.compactMap { self.errors[$0.fileName] }.first }

    func delete(_ drafter: Drafter) {
        for file in drafter.files {
            cancel(fileName: file.fileName)
            try? FileManager.default.removeItem(at: ModelCatalog.localURL(for: file.fileName))
        }
        try? FileManager.default.removeItem(at: drafter.folder)
        revision += 1
    }

    private func compile(_ drafter: Drafter) {
        guard !compiling.contains(drafter.id) else { return }
        compiling.insert(drafter.id)
        errors[drafter.id] = nil
        Task {
            do { try await drafter.compile() } catch { errors[drafter.id] = "Couldn’t prepare it for this iPhone" }
            compiling.remove(drafter.id)
            revision += 1
            if drafter.isOnPhone { onDrafterReady?(drafter) }
        }
    }

    private func settleDrafters(after fileName: String) {
        for drafter in Drafters.saved where drafter.files.contains(where: { $0.fileName == fileName }) && drafter.missingFiles.isEmpty { compile(drafter) }
    }

    func downloadDraft(_ draft: DraftSpec) {
        guard !ModelCatalog.isDraftDownloaded(draft) else { return }
        startFile(
            fileName: draft.fileName,
            primaryURL: draft.r2URL,
            fallbackURL: draft.hfURL,
            expectedBytes: draft.approxBytes,
            sourceLabel: "Cloudflare R2"
        )
    }

    private func startFile(
        fileName: String,
        primaryURL: URL,
        fallbackURL: URL?,
        expectedBytes: Int64,
        sourceLabel: String
    ) {
        if tasks[fileName] != nil { return }
        errors[fileName] = nil
        let asked = (primaryURL, expectedBytes, sourceLabel)
        #if DEBUG
        // Simulator: TSUNAMI_DOWNLOADS=<url> serves every file from there (dev/sim/engine.py).
        let primaryURL = ProcessInfo.processInfo.environment["TSUNAMI_DOWNLOADS"].flatMap { URL(string: $0) }?.appendingPathComponent(fileName) ?? primaryURL
        let fallbackURL: URL? = ProcessInfo.processInfo.environment["TSUNAMI_DOWNLOADS"] == nil ? fallbackURL : nil
        #endif
        if let fallbackURL {
            fallbackURLs[fileName] = fallbackURL
        }
        #if DEBUG
        // Simulator: TSUNAMI_NO_WIFI=1 leaves every download waiting for a network, as on a phone with only mobile data.
        if ProcessInfo.processInfo.environment["TSUNAMI_NO_WIFI"] == "1", !allowsCellular {
            activeDownloads[fileName] = ActiveDownload(fileName: fileName, bytesWritten: 0, totalBytes: expectedBytes, bytesPerSecond: 0, sourceLabel: sourceLabel, isPaused: false)
            waitingForNetwork[fileName] = asked
            return
        }
        #endif
        let task: URLSessionDownloadTask
        if let resume = resumeDataMap.removeValue(forKey: fileName) {
            task = session(forBytes: expectedBytes).downloadTask(withResumeData: resume)
        } else {
            var req = URLRequest(url: primaryURL)
            req.setValue("Tsunami-iOS/0.1", forHTTPHeaderField: "User-Agent")
            task = session(forBytes: expectedBytes).downloadTask(with: req)
        }
        task.taskDescription = fileName
        startedAsked[fileName] = asked
        tasks[fileName] = task
        speedTrackers[fileName] = (Date(), 0)
        activeDownloads[fileName] = ActiveDownload(
            fileName: fileName,
            bytesWritten: activeDownloads[fileName]?.bytesWritten ?? 0,
            totalBytes: expectedBytes,
            bytesPerSecond: 0,
            sourceLabel: sourceLabel,
            isPaused: false
        )
        updateIdleTimer()
        task.resume()
    }

    func pause(fileName: String) {
        guard let task = tasks.removeValue(forKey: fileName) else { return }
        waitingForNetwork.removeValue(forKey: fileName)
        task.cancel { [weak self] data in
            Task { @MainActor in
                guard let self else { return }
                if let data {
                    self.resumeDataMap[fileName] = data
                }
                if var active = self.activeDownloads[fileName] {
                    active.isPaused = true
                    active.bytesPerSecond = 0
                    self.activeDownloads[fileName] = active
                }
                self.updateIdleTimer()
            }
        }
    }

    func cancel(fileName: String) {
        tasks.removeValue(forKey: fileName)?.cancel()
        waitingForNetwork.removeValue(forKey: fileName)
        startedAsked.removeValue(forKey: fileName)
        resumeDataMap.removeValue(forKey: fileName)
        fallbackURLs.removeValue(forKey: fileName)
        activeDownloads.removeValue(forKey: fileName)
        speedTrackers.removeValue(forKey: fileName)
        errors.removeValue(forKey: fileName)
        updateIdleTimer()
    }

    func delete(variant: ModelVariant) { cancel(variant: variant) }

    func deleteDraft(_ draft: DraftSpec) {
        cancel(fileName: draft.fileName)
        let url = ModelCatalog.localURL(for: draft.fileName)
        try? FileManager.default.removeItem(at: url)
        revision += 1
    }

    private func updateIdleTimer() {
        UIApplication.shared.isIdleTimerDisabled = hasActiveDownloads
    }
}

extension DownloadManager: URLSessionDownloadDelegate {
    /// No network the task may use is there: it waits, which is not an error.
    nonisolated func urlSession(_ session: URLSession, taskIsWaitingForConnectivity task: URLSessionTask) {
        guard let fileName = task.taskDescription else { return }
        Task { @MainActor in
            guard self.tasks[fileName] === task, let asked = self.startedAsked[fileName] else { return }
            self.waitingForNetwork[fileName] = (asked.0, asked.1, asked.2)
            self.objectWillChange.send()
        }
    }

    nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        guard let fileName = downloadTask.taskDescription else { return }
        Task { @MainActor in
            if self.waitingForNetwork.removeValue(forKey: fileName) != nil { self.objectWillChange.send() }
            guard var state = self.activeDownloads[fileName] else { return }
            // A few times a second is enough to watch, and each one redraws the lists.
            guard totalBytesWritten >= totalBytesExpectedToWrite
                || Date().timeIntervalSince(self.speedTrackers[fileName]?.0 ?? .distantPast) >= 0.4 else { return }
            state.bytesWritten = totalBytesWritten
            if totalBytesExpectedToWrite > 0 {
                state.totalBytes = totalBytesExpectedToWrite
            }
            let now = Date()
            if let (lastDate, lastBytes) = self.speedTrackers[fileName] {
                let dt = now.timeIntervalSince(lastDate)
                if dt >= 0.4 {
                    let rate = Double(totalBytesWritten - lastBytes) / dt
                    state.bytesPerSecond = state.bytesPerSecond == 0
                        ? rate
                        : (0.7 * state.bytesPerSecond + 0.3 * rate)
                    self.speedTrackers[fileName] = (now, totalBytesWritten)
                }
            } else {
                self.speedTrackers[fileName] = (now, totalBytesWritten)
            }
            self.activeDownloads[fileName] = state
        }
    }

    nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        guard let fileName = downloadTask.taskDescription else { return }
        let httpStatus = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 200
        if httpStatus >= 400 {
            Task { @MainActor in
                self.handleFailure(fileName: fileName, message: "HTTP \(httpStatus)")
            }
            return
        }

        let destination = ModelCatalog.localURL(for: fileName)
        do {
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try FileManager.default.moveItem(at: location, to: destination)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var mutableDest = destination
            try? mutableDest.setResourceValues(values)
            Task { @MainActor in
                self.tasks.removeValue(forKey: fileName)
                self.waitingForNetwork.removeValue(forKey: fileName)
                self.startedAsked.removeValue(forKey: fileName)
                self.resumeDataMap.removeValue(forKey: fileName)
                self.fallbackURLs.removeValue(forKey: fileName)
                self.activeDownloads.removeValue(forKey: fileName)
                self.speedTrackers.removeValue(forKey: fileName)
                self.errors.removeValue(forKey: fileName)
                ModelCatalog.filesChanged()
                self.revision += 1
                self.updateIdleTimer()
                self.onFinished?(fileName)
                self.settleQueue(after: fileName)
                self.settleDrafters(after: fileName)
            }
        } catch {
            Task { @MainActor in
                self.handleFailure(fileName: fileName, message: error.localizedDescription)
            }
        }
    }

    nonisolated func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        guard let error, let fileName = task.taskDescription else { return }
        let nsError = error as NSError
        if nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled {
            return
        }
        Task { @MainActor in
            if let resume = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
                self.resumeDataMap[fileName] = resume
            }
            // Lost its network part-way: it picks up where it was, once there is one.
            if DownloadPolicy.isLostNetwork(nsError), self.resumeDataMap[fileName] != nil, let asked = self.startedAsked[fileName] {
                self.tasks.removeValue(forKey: fileName)
                self.startFile(fileName: fileName, primaryURL: asked.0, fallbackURL: nil, expectedBytes: asked.1, sourceLabel: asked.2)
                return
            }
            self.handleFailure(fileName: fileName, message: error.localizedDescription)
        }
    }

    private func handleFailure(fileName: String, message: String) {
        tasks.removeValue(forKey: fileName)
        waitingForNetwork.removeValue(forKey: fileName)
        if let fallback = fallbackURLs.removeValue(forKey: fileName) {
            let expected = activeDownloads[fileName]?.totalBytes ?? 0
            resumeDataMap.removeValue(forKey: fileName)
            activeDownloads.removeValue(forKey: fileName)
            startFile(
                fileName: fileName,
                primaryURL: fallback,
                fallbackURL: nil,
                expectedBytes: expected,
                sourceLabel: "Hugging Face"
            )
            return
        }
        activeDownloads.removeValue(forKey: fileName)
        speedTrackers.removeValue(forKey: fileName)
        errors[fileName] = message
        updateIdleTimer()
        settleQueue(after: fileName)
    }
}
