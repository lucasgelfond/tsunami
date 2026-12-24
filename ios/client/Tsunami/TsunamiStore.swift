import Foundation
import SQLite3
import UIKit

/// The app's own record of this phone and its models (Documents/tsunami.sqlite):
/// one-time hardware and model measurements, saved plans, named profiles, and
/// every load and timed run. Magnitude's kernel cache stays the engine's; this
/// is what the app shows and decides with. Rows carry the engine build that
/// made them, so a new engine marks old measurements and plans stale.
final class TsunamiStore {
    static let shared = TsunamiStore()

    /// Bumped when the engine changes what it measures or plans.
    static let engineBuild = "magnitude-ios-2026-12-08"

    private var db: OpaquePointer?
    private let queue = DispatchQueue(label: "tsunami.store")

    private init() {
        let docs = DemoMode.directory ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let url = docs.appendingPathComponent("tsunami.sqlite")
        if sqlite3_open_v2(url.path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nil) != SQLITE_OK {
            fputs("tsunami-store: cannot open \(url.path)\n", stderr)
            db = nil
            return
        }
        exec("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")
        migrate()
    }

    // MARK: schema

    private func migrate() {
        let version = intQuery("PRAGMA user_version") ?? 0
        if version < 1 {
            exec("""
            CREATE TABLE IF NOT EXISTS device (
              id INTEGER PRIMARY KEY,
              model_identifier TEXT NOT NULL,
              os_version TEXT NOT NULL,
              gpu_name TEXT,
              app_memory_limit_bytes INTEGER,
              created_at TEXT NOT NULL,
              UNIQUE (model_identifier, os_version)
            );
            CREATE TABLE IF NOT EXISTS hardware_profile (
              id INTEGER PRIMARY KEY,
              device_id INTEGER NOT NULL REFERENCES device(id),
              engine_build TEXT NOT NULL,
              measured_at TEXT NOT NULL,
              ssd_read_gbs REAL,
              ssd_single_read_gbs REAL,
              ssd_read_latency_ms REAL,
              gpu_cost_walk_done INTEGER NOT NULL DEFAULT 0,
              engine_measurement_count INTEGER
            );
            CREATE TABLE IF NOT EXISTS model_file (
              id INTEGER PRIMARY KEY,
              source TEXT NOT NULL,
              repo TEXT,
              file_name TEXT NOT NULL,
              revision TEXT,
              size_bytes INTEGER,
              architecture TEXT,
              weight_quant TEXT,
              layers INTEGER,
              experts INTEGER,
              experts_per_token INTEGER,
              context_limit INTEGER,
              has_mtp_head INTEGER,
              header_json TEXT,
              fetched_at TEXT NOT NULL,
              UNIQUE (repo, file_name, revision)
            );
            CREATE TABLE IF NOT EXISTS model_analysis (
              id INTEGER PRIMARY KEY,
              device_id INTEGER NOT NULL REFERENCES device(id),
              model_file_id INTEGER NOT NULL REFERENCES model_file(id),
              engine_build TEXT NOT NULL,
              analyzed_at TEXT NOT NULL,
              kernels_tuned_at TEXT,
              plan_overrun_bytes INTEGER,
              UNIQUE (device_id, model_file_id)
            );
            CREATE TABLE IF NOT EXISTS kernel_timing (
              id INTEGER PRIMARY KEY,
              model_analysis_id INTEGER NOT NULL REFERENCES model_analysis(id),
              entry TEXT NOT NULL,
              shape TEXT NOT NULL,
              default_us REAL,
              tuned_us REAL,
              config_json TEXT,
              UNIQUE (model_analysis_id, entry, shape)
            );
            CREATE TABLE IF NOT EXISTS plan_option (
              id INTEGER PRIMARY KEY,
              model_analysis_id INTEGER NOT NULL REFERENCES model_analysis(id),
              engine_build TEXT NOT NULL,
              planned_at TEXT NOT NULL,
              kv_codec TEXT NOT NULL,
              context_tokens INTEGER NOT NULL,
              drafter TEXT NOT NULL DEFAULT 'none',
              fits INTEGER NOT NULL,
              budget_bytes INTEGER,
              reserve_bytes INTEGER,
              overrun_bytes INTEGER,
              required_bytes INTEGER,
              weights_outside_bank_bytes INTEGER,
              context_bytes INTEGER,
              drafter_bytes INTEGER,
              overhead_bytes INTEGER,
              slot_bytes INTEGER,
              floor_slots INTEGER,
              fit_slots INTEGER,
              max_slots INTEGER,
              experts_per_layer INTEGER,
              decode_tps REAL,
              decode_curve_json TEXT,
              prefill_estimate_tps REAL,
              option_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS profile (
              id INTEGER PRIMARY KEY,
              name TEXT NOT NULL UNIQUE,
              model_file_id INTEGER NOT NULL REFERENCES model_file(id),
              kv_codec TEXT NOT NULL,
              context_tokens INTEGER NOT NULL,
              expert_slots INTEGER,
              weight_cap_bytes INTEGER,
              drafter TEXT NOT NULL DEFAULT 'none',
              is_default INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sweep (
              id INTEGER PRIMARY KEY,
              name TEXT,
              grid_json TEXT,
              started_at TEXT,
              finished_at TEXT
            );
            CREATE TABLE IF NOT EXISTS run (
              id INTEGER PRIMARY KEY,
              profile_id INTEGER REFERENCES profile(id),
              sweep_id INTEGER REFERENCES sweep(id),
              model_file_id INTEGER NOT NULL REFERENCES model_file(id),
              kv_codec TEXT,
              context_tokens INTEGER,
              expert_slots INTEGER,
              drafter TEXT,
              started_at TEXT NOT NULL,
              outcome TEXT NOT NULL,
              load_seconds REAL,
              planned_bytes INTEGER,
              peak_footprint_bytes INTEGER,
              ttft_ms REAL,
              prefill_tps REAL,
              decode_tps REAL,
              prompt_tokens INTEGER,
              output_tokens INTEGER,
              thermal_state TEXT,
              error TEXT
            );
            CREATE INDEX IF NOT EXISTS run_by_model ON run(model_file_id, started_at);
            CREATE INDEX IF NOT EXISTS plan_by_analysis ON plan_option(model_analysis_id, planned_at);
            PRAGMA user_version = 1;
            """)
        }
        if version < 2 {
            // Sweep quality: needles found at several depths of a long prompt, and the
            // greedy reply to a fixed prompt, compared against the sweep's reference run.
            exec("""
            ALTER TABLE run ADD COLUMN needle_hits INTEGER;
            ALTER TABLE run ADD COLUMN needle_total INTEGER;
            ALTER TABLE run ADD COLUMN reply TEXT;
            ALTER TABLE run ADD COLUMN agreement REAL;
            PRAGMA user_version = 2;
            """)
        }
    }

    // MARK: rows the app uses

    struct Profile: Identifiable, Hashable {
        let id: Int64
        var name: String
        let modelFileID: Int64
        var kvCodec: String
        var contextTokens: Int
        var expertSlots: Int?
        var weightCapBytes: UInt64?
        var drafter: String
        var isDefault: Bool
    }

    struct Run: Identifiable, Hashable {
        let id: Int64
        let startedAt: String
        let outcome: String
        let contextTokens: Int?
        let kvCodec: String?
        let expertSlots: Int?
        let drafter: String?
        let loadSeconds: Double?
        let prefillTPS: Double?
        let decodeTPS: Double?
        let error: String?
        var needleHits: Int? = nil
        var needleTotal: Int? = nil
        var agreement: Double? = nil
    }

    struct HardwareProfile {
        let measuredAt: String
        let engineBuild: String
        let ssdReadGBs: Double?
        let ssdSingleReadGBs: Double?
        let ssdReadLatencyMs: Double?
        var isCurrent: Bool { engineBuild == TsunamiStore.engineBuild }
    }

    // MARK: device

    private(set) lazy var deviceID: Int64 = {
        var sys = utsname()
        uname(&sys)
        let machine = withUnsafeBytes(of: &sys.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        let os = UIDevice.current.systemVersion
        run("INSERT OR IGNORE INTO device (model_identifier, os_version, created_at) VALUES (?, ?, ?)", [machine, os, Self.now()])
        return int64Query("SELECT id FROM device WHERE model_identifier = ? AND os_version = ?", [machine, os]) ?? 0
    }()

    func recordMemoryLimit(_ bytes: UInt64) {
        run("UPDATE device SET app_memory_limit_bytes = ? WHERE id = ?", [Int64(bytes), deviceID])
    }

    // MARK: hardware profile (model-agnostic, once)

    func saveHardwareProfile(ssdReadGBs: Double?, ssdSingleReadGBs: Double?, ssdReadLatencyMs: Double?, engineMeasurements: Int?) {
        run("""
            INSERT INTO hardware_profile (device_id, engine_build, measured_at, ssd_read_gbs, ssd_single_read_gbs, ssd_read_latency_ms, engine_measurement_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, [deviceID, Self.engineBuild, Self.now(), ssdReadGBs, ssdSingleReadGBs, ssdReadLatencyMs, engineMeasurements.map { Int64($0) }])
    }

    func latestHardwareProfile() -> HardwareProfile? {
        rows("""
            SELECT measured_at, engine_build, ssd_read_gbs, ssd_single_read_gbs, ssd_read_latency_ms
            FROM hardware_profile WHERE device_id = ? ORDER BY id DESC LIMIT 1
            """, [deviceID]) { s in
            HardwareProfile(
                measuredAt: Self.text(s, 0) ?? "",
                engineBuild: Self.text(s, 1) ?? "",
                ssdReadGBs: Self.double(s, 2),
                ssdSingleReadGBs: Self.double(s, 3),
                ssdReadLatencyMs: Self.double(s, 4)
            )
        }.first
    }

    // MARK: models

    /// The row for a model file on this phone (created on first sight).
    func localModelFileID(fileName: String, sizeBytes: Int64?, contextLimit: Int? = nil, hasMTPHead: Bool? = nil) -> Int64 {
        run("""
            INSERT OR IGNORE INTO model_file (source, repo, file_name, revision, size_bytes, context_limit, has_mtp_head, fetched_at)
            VALUES ('local', '', ?, '', ?, ?, ?, ?)
            """, [fileName, sizeBytes, contextLimit.map { Int64($0) }, hasMTPHead.map { $0 ? Int64(1) : Int64(0) }, Self.now()])
        return int64Query("SELECT id FROM model_file WHERE repo = '' AND file_name = ? AND revision = ''", [fileName]) ?? 0
    }

    func modelAnalysisID(modelFileID: Int64) -> Int64 {
        run("""
            INSERT INTO model_analysis (device_id, model_file_id, engine_build, analyzed_at) VALUES (?, ?, ?, ?)
            ON CONFLICT(device_id, model_file_id) DO NOTHING
            """, [deviceID, modelFileID, Self.engineBuild, Self.now()])
        return int64Query("SELECT id FROM model_analysis WHERE device_id = ? AND model_file_id = ?", [deviceID, modelFileID]) ?? 0
    }

    func markKernelsTuned(modelFileID: Int64) {
        let analysis = modelAnalysisID(modelFileID: modelFileID)
        run("UPDATE model_analysis SET kernels_tuned_at = ?, engine_build = ? WHERE id = ?", [Self.now(), Self.engineBuild, analysis])
    }

    func forgetKernelsTuned() { run("UPDATE model_analysis SET kernels_tuned_at = NULL", []) }

    func kernelsTunedAt(modelFileID: Int64) -> String? {
        stringQuery("SELECT kernels_tuned_at FROM model_analysis WHERE device_id = ? AND model_file_id = ?", [deviceID, modelFileID])
    }

    /// Measured footprint past the plan, added to this model's later plans.
    func recordPlanOverrun(modelFileID: Int64, bytes: Int64) {
        let analysis = modelAnalysisID(modelFileID: modelFileID)
        run("UPDATE model_analysis SET plan_overrun_bytes = ? WHERE id = ?", [bytes, analysis])
    }

    func planOverrun(modelFileID: Int64) -> Int64? {
        int64Query("SELECT plan_overrun_bytes FROM model_analysis WHERE device_id = ? AND model_file_id = ?", [deviceID, modelFileID])
    }

    // MARK: plans (saved once, read back)

    /// Replace this model's saved plan with `options` (the whole set Magnitude assessed).
    func savePlan(modelFileID: Int64, options: [PlanChoice], choices: [PlanChoice], prefill: PrefillEstimate?, reserveBytes: UInt64?) {
        let analysis = modelAnalysisID(modelFileID: modelFileID)
        let overrun = planOverrun(modelFileID: modelFileID)
        let encoder = JSONEncoder()
        transaction {
            run("DELETE FROM plan_option WHERE model_analysis_id = ?", [analysis])
            let now = Self.now()
            for option in options {
                let recommended = choices.first { $0.context_tokens == option.context_tokens && $0.kv_codec == option.kv_codec }?.key
                var tagged = (try? JSONSerialization.jsonObject(with: encoder.encode(option))) as? [String: Any] ?? [:]
                if let recommended { tagged["recommended"] = recommended }
                if let prefill, let data = try? encoder.encode(prefill) { tagged["prefill"] = try? JSONSerialization.jsonObject(with: data) }
                let json = (try? JSONSerialization.data(withJSONObject: tagged)).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
                let curve = option.decode_curve.flatMap { try? encoder.encode($0) }.flatMap { String(data: $0, encoding: .utf8) }
                run("""
                    INSERT INTO plan_option (model_analysis_id, engine_build, planned_at, kv_codec, context_tokens, drafter, fits,
                      budget_bytes, reserve_bytes, overrun_bytes, required_bytes, weights_outside_bank_bytes, context_bytes,
                      overhead_bytes, slot_bytes, floor_slots, fit_slots, max_slots, experts_per_layer, decode_tps,
                      decode_curve_json, prefill_estimate_tps, option_json)
                    VALUES (?, ?, ?, ?, ?, 'none', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, [
                        analysis, Self.engineBuild, now, option.kv_codec, Int64(option.context_tokens), (option.fits ?? false) ? Int64(1) : Int64(0),
                        Int64(option.budget_bytes), reserveBytes.map { Int64($0) }, overrun, Int64(option.required_bytes),
                        option.weights_outside_bank_bytes.map { Int64($0) }, Int64(option.context_bytes),
                        option.fixed_bytes.map { Int64($0) - Int64(option.context_bytes) - Int64(option.weights_outside_bank_bytes ?? 0) },
                        option.slot_bytes.map { Int64($0) }, option.floor_slots.map { Int64($0) }, option.expert_slots.map { Int64($0) },
                        option.max_slots.map { Int64($0) }, option.experts_per_layer.map { Int64($0) }, option.decode_tokens_per_second,
                        curve, prefill.map { $0.tokens_per_second }, json,
                    ])
            }
        }
    }

    /// The saved plan for a model: every option, the recommended choices, and the prefill estimate.
    func loadPlan(modelFileID: Int64) -> (options: [PlanChoice], choices: [PlanChoice], prefill: PrefillEstimate?, stale: Bool)? {
        let analysis = modelAnalysisID(modelFileID: modelFileID)
        var stale = false
        var prefill: PrefillEstimate?
        var choices: [PlanChoice] = []
        let decoder = JSONDecoder()
        let options: [PlanChoice] = rows("SELECT option_json, engine_build FROM plan_option WHERE model_analysis_id = ? ORDER BY context_tokens DESC", [analysis]) { s in
            if Self.text(s, 1) != Self.engineBuild { stale = true }
            guard let json = Self.text(s, 0), let data = json.data(using: .utf8),
                  let option = try? decoder.decode(PlanChoice.self, from: data) else { return nil }
            if let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let key = object["recommended"] as? String {
                    var tagged = object
                    tagged["key"] = key
                    if let d = try? JSONSerialization.data(withJSONObject: tagged), let c = try? decoder.decode(PlanChoice.self, from: d) {
                        choices.append(c)
                    }
                }
                if prefill == nil, let p = object["prefill"], let d = try? JSONSerialization.data(withJSONObject: p) {
                    prefill = try? decoder.decode(PrefillEstimate.self, from: d)
                }
            }
            return option
        }.compactMap { $0 }
        guard !options.isEmpty else { return nil }
        return (options, choices, prefill, stale)
    }

    // MARK: profiles

    @discardableResult
    func saveProfile(name: String, modelFileID: Int64, kvCodec: String, contextTokens: Int, expertSlots: Int?, weightCapBytes: UInt64?, drafter: String, makeDefault: Bool) -> Int64? {
        let now = Self.now()
        // Names are unique in the table but belong to a model: keep them apart by file.
        let name = name + Self.nameMark + String(modelFileID)
        transaction {
            if makeDefault {
                run("UPDATE profile SET is_default = 0 WHERE model_file_id = ?", [modelFileID])
            }
            run("""
                INSERT INTO profile (name, model_file_id, kv_codec, context_tokens, expert_slots, weight_cap_bytes, drafter, is_default, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET model_file_id = excluded.model_file_id, kv_codec = excluded.kv_codec,
                  context_tokens = excluded.context_tokens, expert_slots = excluded.expert_slots,
                  weight_cap_bytes = excluded.weight_cap_bytes, drafter = excluded.drafter,
                  is_default = excluded.is_default, updated_at = excluded.updated_at
                """, [name, modelFileID, kvCodec, Int64(contextTokens), expertSlots.map { Int64($0) }, weightCapBytes.map { Int64($0) },
                      drafter, makeDefault ? Int64(1) : Int64(0), now, now])
        }
        return int64Query("SELECT id FROM profile WHERE name = ?", [name])
    }

    func profiles(modelFileID: Int64) -> [Profile] {
        rows("""
            SELECT id, name, model_file_id, kv_codec, context_tokens, expert_slots, weight_cap_bytes, drafter, is_default
            FROM profile WHERE model_file_id = ? ORDER BY is_default DESC, updated_at DESC
            """, [modelFileID]) { s in
            Profile(
                id: sqlite3_column_int64(s, 0),
                name: (Self.text(s, 1) ?? "").components(separatedBy: Self.nameMark)[0],
                modelFileID: sqlite3_column_int64(s, 2),
                kvCodec: Self.text(s, 3) ?? "affine-k8v4",
                contextTokens: Int(sqlite3_column_int64(s, 4)),
                expertSlots: Self.int(s, 5),
                weightCapBytes: Self.int(s, 6).map { UInt64($0) },
                drafter: Self.text(s, 7) ?? "none",
                isDefault: sqlite3_column_int64(s, 8) != 0
            )
        }
    }

    private static let nameMark = "\u{1F}"

    /// None: no saved profile is the default.
    func setDefaultProfile(_ id: Int64?, modelFileID: Int64) {
        transaction {
            run("UPDATE profile SET is_default = 0 WHERE model_file_id = ?", [modelFileID])
            if let id { run("UPDATE profile SET is_default = 1, updated_at = ? WHERE id = ?", [Self.now(), id]) }
        }
    }

    func renameProfile(_ id: Int64, to name: String, modelFileID: Int64) {
        run("UPDATE OR IGNORE profile SET name = ? WHERE id = ?", [name + Self.nameMark + String(modelFileID), id])
    }

    func deleteProfile(_ id: Int64) {
        // Loads that used it are kept, without it: they would otherwise hold it in place.
        transaction {
            run("UPDATE run SET profile_id = NULL WHERE profile_id = ?", [id])
            run("DELETE FROM profile WHERE id = ?", [id])
        }
    }

    // MARK: runs

    @discardableResult
    func recordRun(modelFileID: Int64, profileID: Int64?, sweepID: Int64? = nil, kvCodec: String, contextTokens: Int, expertSlots: Int?, drafter: String,
                   outcome: String, loadSeconds: Double?, plannedBytes: UInt64?, peakFootprintBytes: UInt64?, error: String?) -> Int64? {
        let thermal: String = {
            switch ProcessInfo.processInfo.thermalState {
            case .nominal: return "nominal"
            case .fair: return "fair"
            case .serious: return "serious"
            case .critical: return "critical"
            @unknown default: return "unknown"
            }
        }()
        run("""
            INSERT INTO run (profile_id, sweep_id, model_file_id, kv_codec, context_tokens, expert_slots, drafter, started_at, outcome,
              load_seconds, planned_bytes, peak_footprint_bytes, thermal_state, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [profileID, sweepID, modelFileID, kvCodec, Int64(contextTokens), expertSlots.map { Int64($0) }, drafter, Self.now(), outcome,
                  loadSeconds, plannedBytes.map { Int64($0) }, peakFootprintBytes.map { Int64($0) }, thermal, error])
        return int64Query("SELECT last_insert_rowid()", [])
    }

    func recordSpeed(runID: Int64, ttftMs: Double, prefillTPS: Double, decodeTPS: Double, promptTokens: Int, outputTokens: Int) {
        run("UPDATE run SET ttft_ms = ?, prefill_tps = ?, decode_tps = ?, prompt_tokens = ?, output_tokens = ? WHERE id = ?",
            [ttftMs, prefillTPS, decodeTPS, Int64(promptTokens), Int64(outputTokens), runID])
    }

    func recordQuality(runID: Int64, needleHits: Int, needleTotal: Int, reply: String, agreement: Double?) {
        run("UPDATE run SET needle_hits = ?, needle_total = ?, reply = ?, agreement = ? WHERE id = ?",
            [Int64(needleHits), Int64(needleTotal), reply, agreement, runID])
    }

    /// The greedy reply of a sweep's reference run: its first 16-bit KV run, else its first run with a reply.
    func sweepReferenceReply(_ sweepID: Int64) -> String? {
        rows("""
            SELECT reply FROM run WHERE sweep_id = ? AND reply IS NOT NULL
            ORDER BY (kv_codec = 'dense') DESC, id LIMIT 1
            """, [sweepID]) { s in Self.text(s, 0) }.first
    }

    func startSweep(name: String, gridJSON: String) -> Int64? {
        run("INSERT INTO sweep (name, grid_json, started_at) VALUES (?, ?, ?)", [name, gridJSON, Self.now()])
        return int64Query("SELECT last_insert_rowid()", [])
    }

    func finishSweep(_ id: Int64) {
        run("UPDATE sweep SET finished_at = ? WHERE id = ?", [Self.now(), id])
    }

    func sweepRuns(_ sweepID: Int64) -> [Run] {
        rows("""
            SELECT id, started_at, outcome, context_tokens, kv_codec, expert_slots, drafter, load_seconds, prefill_tps, decode_tps, error,
                   needle_hits, needle_total, agreement
            FROM run WHERE sweep_id = ? ORDER BY id
            """, [sweepID]) { s in
            Run(id: sqlite3_column_int64(s, 0), startedAt: Self.text(s, 1) ?? "", outcome: Self.text(s, 2) ?? "",
                contextTokens: Self.int(s, 3), kvCodec: Self.text(s, 4), expertSlots: Self.int(s, 5), drafter: Self.text(s, 6),
                loadSeconds: Self.double(s, 7), prefillTPS: Self.double(s, 8), decodeTPS: Self.double(s, 9), error: Self.text(s, 10),
                needleHits: Self.int(s, 11), needleTotal: Self.int(s, 12), agreement: Self.double(s, 13))
        }
    }

    func recentRuns(modelFileID: Int64, limit: Int = 20) -> [Run] {
        rows("""
            SELECT id, started_at, outcome, context_tokens, kv_codec, expert_slots, drafter, load_seconds, prefill_tps, decode_tps, error
            FROM run WHERE model_file_id = ? ORDER BY started_at DESC LIMIT ?
            """, [modelFileID, Int64(limit)]) { s in
            Run(
                id: sqlite3_column_int64(s, 0),
                startedAt: Self.text(s, 1) ?? "",
                outcome: Self.text(s, 2) ?? "",
                contextTokens: Self.int(s, 3),
                kvCodec: Self.text(s, 4),
                expertSlots: Self.int(s, 5),
                drafter: Self.text(s, 6),
                loadSeconds: Self.double(s, 7),
                prefillTPS: Self.double(s, 8),
                decodeTPS: Self.double(s, 9),
                error: Self.text(s, 10)
            )
        }
    }

    // MARK: SQLite plumbing

    static func now() -> String { ISO8601DateFormatter().string(from: Date()) }

    private func exec(_ sql: String) {
        queue.sync {
            guard let db else { return }
            var err: UnsafeMutablePointer<CChar>?
            if sqlite3_exec(db, sql, nil, nil, &err) != SQLITE_OK {
                fputs("tsunami-store: \(err.map { String(cString: $0) } ?? "error")\n", stderr)
                sqlite3_free(err)
            }
        }
    }

    private func transaction(_ body: () -> Void) {
        exec("BEGIN")
        body()
        exec("COMMIT")
    }

    private static let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    private func bind(_ statement: OpaquePointer?, _ args: [Any?]) {
        for (i, arg) in args.enumerated() {
            let index = Int32(i + 1)
            switch arg {
            case nil: sqlite3_bind_null(statement, index)
            case let v as Int64: sqlite3_bind_int64(statement, index, v)
            case let v as Int: sqlite3_bind_int64(statement, index, Int64(v))
            case let v as Double: sqlite3_bind_double(statement, index, v)
            case let v as String: sqlite3_bind_text(statement, index, v, -1, Self.transient)
            default: sqlite3_bind_null(statement, index)
            }
        }
    }

    private func run(_ sql: String, _ args: [Any?]) {
        queue.sync {
            guard let db else { return }
            var statement: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &statement, nil) == SQLITE_OK else {
                fputs("tsunami-store: \(String(cString: sqlite3_errmsg(db)))\n", stderr)
                return
            }
            defer { sqlite3_finalize(statement) }
            bind(statement, args)
            if sqlite3_step(statement) != SQLITE_DONE {
                fputs("tsunami-store: \(String(cString: sqlite3_errmsg(db)))\n", stderr)
            }
        }
    }

    private func rows<T>(_ sql: String, _ args: [Any?], _ map: (OpaquePointer?) -> T?) -> [T] {
        queue.sync {
            guard let db else { return [] }
            var statement: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &statement, nil) == SQLITE_OK else {
                fputs("tsunami-store: \(String(cString: sqlite3_errmsg(db)))\n", stderr)
                return []
            }
            defer { sqlite3_finalize(statement) }
            bind(statement, args)
            var out: [T] = []
            while sqlite3_step(statement) == SQLITE_ROW {
                if let value = map(statement) { out.append(value) }
            }
            return out
        }
    }

    private func intQuery(_ sql: String) -> Int? {
        rows(sql, []) { s in Int(sqlite3_column_int64(s, 0)) }.first
    }

    private func int64Query(_ sql: String, _ args: [Any?]) -> Int64? {
        rows(sql, args) { s in sqlite3_column_type(s, 0) == SQLITE_NULL ? nil : sqlite3_column_int64(s, 0) }.first
    }

    private func stringQuery(_ sql: String, _ args: [Any?]) -> String? {
        rows(sql, args) { s in Self.text(s, 0) }.first
    }

    private static func text(_ s: OpaquePointer?, _ i: Int32) -> String? {
        guard sqlite3_column_type(s, i) != SQLITE_NULL, let c = sqlite3_column_text(s, i) else { return nil }
        return String(cString: c)
    }

    private static func double(_ s: OpaquePointer?, _ i: Int32) -> Double? {
        sqlite3_column_type(s, i) == SQLITE_NULL ? nil : sqlite3_column_double(s, i)
    }

    private static func int(_ s: OpaquePointer?, _ i: Int32) -> Int? {
        sqlite3_column_type(s, i) == SQLITE_NULL ? nil : Int(sqlite3_column_int64(s, i))
    }
}
