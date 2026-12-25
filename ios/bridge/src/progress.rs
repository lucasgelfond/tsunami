//! Live load progress for the app: named load phases with timings, a ring
//! buffer of the engine's own log lines, the one-time hardware measurements run
//! with visible progress, a persisted history of loads, and a readable summary
//! of what the kernel cache holds.

use magnitude_engine::options::ExecutionManifest;
use magnitude_engine::worker::measure::{InProcessJobs, JobsStopped};
use magnitude_executor::assessment::PointRequest;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

// MARK: engine log ring buffer

const LOG_LINES: usize = 300;

fn log_buffer() -> &'static Mutex<VecDeque<String>> {
    static LOG: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
    LOG.get_or_init(|| Mutex::new(VecDeque::with_capacity(LOG_LINES)))
}

fn started() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// Record a line for the app's live log (and stderr, which the app keeps in a file).
pub fn log_line(line: impl AsRef<str>) {
    let line = line.as_ref().trim_end();
    if line.is_empty() {
        return;
    }
    eprintln!("{line}");
    push(line);
}

fn push(line: &str) {
    let stamped = format!("{:>7.1}s  {line}", started().elapsed().as_secs_f64());
    if let Ok(mut log) = log_buffer().lock() {
        if log.len() == LOG_LINES {
            log.pop_front();
        }
        log.push_back(stamped);
    }
}

pub fn recent_log(lines: usize) -> Vec<String> {
    log_buffer()
        .lock()
        .map(|log| log.iter().rev().take(lines).rev().cloned().collect())
        .unwrap_or_default()
}

/// Route the engine's `tracing` events (kernel preparation, measurement jobs,
/// volume curves, planning) to stderr and the live log.
pub fn init_tracing() {
    struct Writer;
    impl std::io::Write for Writer {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let text = String::from_utf8_lossy(buf);
            for line in text.lines() {
                if !line.trim().is_empty() {
                    eprintln!("{line}");
                    push(line.trim());
                }
            }
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_target(false)
        .with_env_filter(filter)
        .with_writer(|| Writer)
        .try_init();
    let _ = started();
}

// MARK: load phases

#[derive(Clone, Serialize, Deserialize)]
pub struct Phase {
    pub key: String,
    pub title: String,
    /// pending | running | done | cached | failed
    pub state: String,
    pub detail: String,
    pub progress: Option<f64>,
    pub seconds: f64,
    /// The phase's steps so far (its detail as it changed), newest last.
    #[serde(default)]
    pub steps: Vec<String>,
    #[serde(skip)]
    pub began: Option<Instant>,
}

impl Phase {
    fn new(key: &str, title: &str) -> Self {
        Self {
            key: key.into(),
            title: title.into(),
            state: "pending".into(),
            detail: String::new(),
            progress: None,
            seconds: 0.0,
            steps: Vec::new(),
            began: None,
        }
    }

    fn note(&mut self, detail: &str) {
        let detail = short_error(detail, 160);
        if !detail.is_empty() && self.steps.last() != Some(&detail) {
            if self.steps.len() == 24 {
                self.steps.remove(0);
            }
            self.steps.push(detail);
        }
    }

    pub fn start(&mut self, detail: impl Into<String>) {
        if self.state != "running" {
            self.began = Some(Instant::now());
        }
        self.state = "running".into();
        self.detail = detail.into();
        let detail = self.detail.clone();
        self.note(&detail);
    }

    /// End the phase: `cached` when it found everything already done.
    pub fn finish(&mut self, state: &str, detail: impl Into<String>) {
        if let Some(began) = self.began.take() {
            self.seconds = began.elapsed().as_secs_f64();
        }
        self.state = state.into();
        self.detail = short_error(&detail.into(), 280);
        self.progress = Some(1.0);
        let detail = self.detail.clone();
        self.note(&detail);
    }

    pub fn tick(&mut self) {
        if let Some(began) = self.began {
            self.seconds = began.elapsed().as_secs_f64();
        }
    }
}

pub fn load_phases() -> Vec<Phase> {
    vec![
        Phase::new("measure", "Hardware measurements (GPU + NVMe)"),
        Phase::new("plan", "Plan memory (fit to this app's limit)"),
        Phase::new("tune", "Compile & tune Metal kernels"),
        Phase::new("weights", "Load model weights"),
        Phase::new("finalize", "KV cache & prefix store"),
    ]
}

// MARK: measurements with progress

fn request_label(request: &PointRequest) -> &'static str {
    match request {
        PointRequest::Volume { .. } => "NVMe read curve",
        PointRequest::Storage { .. } => "NVMe storage line",
        PointRequest::Costs(_) => "GPU kernel costs",
        PointRequest::Site(_) | PointRequest::CpuSite(_) => "CPU expert site",
        PointRequest::Convert(_) => "expert dequant rate",
        PointRequest::HostMemory { .. } => "host memory bandwidth",
        PointRequest::TierCopy => "GPU↔host copy",
        PointRequest::GraphCost => "graph memory",
    }
}

fn describe(requests: &[&PointRequest]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for request in requests {
        *counts.entry(request_label(request)).or_default() += 1;
    }
    counts
        .into_iter()
        .map(|(label, n)| if n > 1 { format!("{label} ×{n}") } else { label.to_owned() })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Run the measurement job until nothing a load needs is outstanding (the
/// whole-cost-walk refinement is left out: no load waits on it). Reports each
/// round through `report(detail, fraction)`. Returns how many job rounds ran.
fn settle(
    jobs: &mut InProcessJobs,
    stage: &str,
    report: &mut dyn FnMut(String, Option<f64>),
) -> Result<usize, String> {
    let mut first = None;
    let mut rounds = 0;
    loop {
        let left = jobs.outstanding()?;
        let required: Vec<&PointRequest> = left
            .loads
            .iter()
            .chain(left.standing.iter().filter(|r| !r.is_refining()))
            .collect();
        if required.is_empty() {
            return Ok(rounds);
        }
        let total = *first.get_or_insert(required.len());
        let done = total.saturating_sub(required.len());
        let detail = format!("{stage}: measuring {}", describe(&required));
        log_line(format!("[measure] {detail} ({} left)", required.len()));
        report(detail, Some(done as f64 / total.max(1) as f64));
        rounds += 1;
        match jobs.run() {
            Ok(run) => {
                for failure in &run.failures {
                    log_line(format!("[measure] could not measure: {failure:?}"));
                }
            }
            Err(stopped @ JobsStopped::Stalled { .. }) => {
                log_line(format!("[measure] stalled, continuing with estimates: {stopped}"));
                return Ok(rounds);
            }
            Err(stopped) => return Err(stopped.to_string()),
        }
    }
}

/// The marker that this model's own load points (its SSD read curve and CPU
/// sites) were measured: they depend on the model file, not on the context or
/// precision a load picks, so a model needs them once.
fn model_points_marker(manifest: &ExecutionManifest) -> Option<std::path::PathBuf> {
    Some(points_marker(manifest.kernel_cache.as_ref()?, manifest.package.target.path()))
}

fn points_marker(root: &Path, target: &Path) -> std::path::PathBuf {
    let size = std::fs::metadata(target).map(|m| m.len()).unwrap_or(0);
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    // v2: paired with reboot-stable iOS measurement keys (Registry(0) + APFS UUID volume)
    // so an older pre-reboot marker never masks missing volume curves.
    root.join("tsunami-model-points").join(format!("{name}-{size}.v2.done"))
}

/// Whether the NVMe read curve for `model`'s volume is actually stored under the
/// current volume key. If missing, loading would fall back to unprobed bounds
/// (128 MiB / 32 concurrent threads) which stalls prefill and triggers Metal GPU hangs.
pub fn model_volume_is_probed(cache_dir: &Path, model: &Path) -> bool {
    use magnitude_executor::assessment::{StoredVolume, VolumeCosts};
    use magnitude_executor::platform::{self, DeviceRequest, ReleaseRate};
    let check = || -> Option<bool> {
        let catalog = seismic::Devices::discover(&[cache_dir.to_path_buf()]).ok()?;
        let selected = platform::select_recorded(
            &catalog,
            magnitude_executor::ExecutionPath::Native,
            DeviceRequest::Automatic,
            &ReleaseRate::of_machine(None),
            Some(cache_dir),
        )
        .ok()?;
        let records = magnitude_executor::KernelCache::measurement_records(cache_dir);
        let stored = VolumeCosts::stored(
            &selected.reading.topology,
            &selected.info,
            model,
            None,
            &records,
        )
        .ok()?;
        Some(matches!(stored, Some(StoredVolume::Current(_))))
    };
    check().unwrap_or(false)
}

/// Whether the reads a load of `model` waits on were measured by an earlier one
/// AND the model's NVMe volume curve is actually present in the record store.
pub fn model_is_measured(cache_dir: &Path, model: &Path) -> bool {
    points_marker(cache_dir, model).exists() && model_volume_is_probed(cache_dir, model)
}

/// Settle the machine's measurements (a quick check once stored) and, on a
/// model's first load only, its own load points. Measuring is reported through
/// `report`; nothing is reported when everything is already stored. Returns
/// whether anything had to be measured.
/// Settle only the machine's measurements: what a speed estimate of a model that is not
/// on the phone needs (its own load points would read weights that are not there).
pub fn settle_machine(manifest: &ExecutionManifest) -> Result<(), String> {
    let _alone = PLANNING.write().unwrap_or_else(|e| e.into_inner());
    let _one = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let paths = vec![manifest.store().to_path_buf()];
    let catalog = Rc::new(seismic::Devices::discover(&paths).map_err(|e| e.to_string())?);
    if let Some(mut jobs) = InProcessJobs::of_load(&catalog, paths, manifest)? {
        settle(&mut jobs, "machine", &mut |detail, _| log_line(format!("[measure] {detail}")))?;
    }
    Ok(())
}

/// The machine's own measurements, by what they are of, as the first launch shows them.
#[derive(Clone, Serialize, Default)]
pub struct Hardware {
    /// idle | running | done | failed
    pub state: String,
    /// 0 to 1, by what is read so far.
    pub progress: f64,
    pub seconds: f64,
    pub active: Option<&'static str>,
    pub rows: Vec<HardwareRow>,
    pub error: Option<String>,
}

#[derive(Clone, Serialize)]
pub struct HardwareRow {
    /// storage | memory | gpu | unpacking | kv
    pub key: &'static str,
    /// The measured figure with its unit, once read.
    pub value: Option<String>,
    pub details: Vec<(String, String)>,
    /// Nothing is left to measure of it (its figure may not be obtainable).
    pub done: bool,
}

static HARDWARE: std::sync::Mutex<Option<Hardware>> = std::sync::Mutex::new(None);

pub fn hardware() -> Hardware {
    let held = HARDWARE.lock().unwrap_or_else(|e| e.into_inner());
    held.clone().unwrap_or_else(|| Hardware { state: "idle".into(), ..Hardware::default() })
}

fn set_hardware(value: Hardware) {
    *HARDWARE.lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
}

fn per_second(bytes: f64) -> String {
    let gb = bytes / 1e9;
    if gb < 10.0 { format!("{gb:.1} GB/s") } else { format!("{gb:.0} GB/s") }
}

/// The rows as the stored records give them. `left`: what a load of any model still waits
/// on; `room`: the bytes a model may take here, and the machine's memory.
fn hardware_rows(jobs: &InProcessJobs, left: &[&PointRequest], room: Option<(u64, u64)>) -> Vec<HardwareRow> {
    let waits = |of: fn(&PointRequest) -> bool| left.iter().any(|r| of(r));
    let costs_left = waits(|r| matches!(r, PointRequest::Costs(_)));
    let (costs, line, host) = jobs.figures();
    let storage = line.map(|line| 1.0 / line.seconds_per_byte());
    let memory = costs.as_ref().map(|c| c.first.activation.bytes_per_second.value);
    let flops = costs.as_ref().and_then(|c| c.activation_matrix.as_ref()).map(|m| m.flops.value);
    // One token's read of the history behind it, in the two precisions the engine times.
    let history: Vec<(String, String)> = costs
        .iter()
        .flat_map(|c| [("16-bit", &c.dense), ("8/4-bit", &c.affine)])
        .flat_map(|(bits, costs)| {
            costs.rungs().filter(|(depth, _)| *depth <= 16_384).map(move |(depth, cost)| {
                (format!("{bits} at {}K tokens", depth / 1024), format!("{:.2} ms", cost.value * 1e3))
            })
        })
        .collect();
    let formats: Vec<(String, f64)> = costs
        .iter()
        .flat_map(|c| &c.first.formats)
        .map(|(element, rates)| (element.name().to_owned(), rates.streamed.as_ref().unwrap_or(&rates.pilot).bytes_per_second.value))
        .collect();
    vec![
        HardwareRow {
            key: "storage",
            value: storage.map(per_second),
            details: line
                .map(|l| {
                    // One read at a time of the size the engine's probe uses for it.
                    let small = seismic_io::disk::LONE_READ as f64;
                    vec![
                        ("Large reads".to_owned(), per_second(1.0 / l.seconds_per_byte())),
                        ("Small reads".to_owned(), per_second(small / (l.latency_seconds() + small * l.seconds_per_byte()))),
                    ]
                })
                .unwrap_or_default(),
            done: !waits(|r| matches!(r, PointRequest::Storage { .. } | PointRequest::Volume { .. })),
        },
        HardwareRow {
            key: "memory",
            value: memory.map(per_second),
            // The processor's own reads are measured only where the engine keeps experts in
            // a memory apart from the GPU's, which an iPhone has not.
            details: [("GPU reads", memory), ("CPU reads", host)]
                .into_iter()
                .filter_map(|(label, rate)| Some((label.to_owned(), per_second(rate?))))
                .chain(room.map(|(room, total)| {
                    ("App entitlement allowance".to_owned(), format!("{:.1} of {:.0} GB", room as f64 / 1e9, total as f64 / 1e9))
                }))
                .collect(),
            done: memory.is_some() && !waits(|r| matches!(r, PointRequest::HostMemory { .. } | PointRequest::TierCopy)),
        },
        HardwareRow {
            key: "gpu",
            value: flops.map(|f| format!("{:.1} TFLOPS", f / 1e12)),
            details: costs
                .as_ref()
                .map(|c| {
                    // Arithmetic on weights of a format, as its matrix product runs it.
                    let on = |label: &str, name: &str| {
                        let (_, matrix) = c.matrices.iter().find(|(element, _)| element.name().starts_with(name))?;
                        Some((label.to_owned(), format!("{:.1} TFLOPS", matrix.flops.value / 1e12)))
                    };
                    [on("2-bit weights", "iq2"), on("4-bit weights", "q4")]
                        .into_iter()
                        .flatten()
                        .chain([
                            ("Kernel launch".to_owned(), format!("{:.1} µs", c.launch() * 1e6)),
                            ("Delay".to_owned(), format!("{:.0} µs", c.step_round_trip_seconds.value * 1e6)),
                        ])
                        .collect()
                })
                .unwrap_or_default(),
            done: !costs_left,
        },
        HardwareRow {
            key: "unpacking",
            value: formats.iter().map(|(_, rate)| *rate).reduce(f64::min).map(per_second),
            details: [("2-bit", "iq2"), ("3-bit", "iq3"), ("4-bit", "q4"), ("8-bit", "q8")]
                .into_iter()
                .filter_map(|(label, name)| {
                    let rate = formats.iter().find(|(format, _)| format.starts_with(name)).map(|(_, rate)| *rate)?;
                    Some((label.to_owned(), per_second(rate)))
                })
                .collect(),
            done: !costs_left && !waits(|r| matches!(r, PointRequest::Convert(_))),
        },
        HardwareRow {
            key: "kv",
            value: history.first().map(|(_, seconds)| seconds.clone()),
            details: history,
            done: !costs_left,
        },
    ]
}

/// The bytes a model may take now, and the machine's memory.
fn room_for_models(catalog: &seismic::Devices, kernels: &Path) -> Result<Option<(u64, u64)>, String> {
    use magnitude_executor::platform::{self, DeviceRequest, ReleaseRate};
    let selected = platform::select_recorded(
        catalog,
        magnitude_executor::ExecutionPath::Native,
        DeviceRequest::Automatic,
        &ReleaseRate::of_machine(None),
        Some(kernels),
    )
    .map_err(|e| e.to_string())?;
    let room = magnitude_executor::MemoryBudget::of_selected_live(&selected).ok().map(|b| b.available());
    let total = selected.reading.status.sample.host.total;
    Ok(room.map(|room| (room, total)))
}

/// The bytes this app may give a model, whatever it holds now; 0 when they cannot be read.
pub fn memory_budget(cache_dir: &Path) -> u64 {
    use magnitude_executor::platform::{self, DeviceRequest, ReleaseRate};
    static READ: OnceLock<u64> = OnceLock::new();
    let read = || {
        let catalog = seismic::Devices::discover(&[cache_dir.to_path_buf()]).ok()?;
        let path = magnitude_executor::ExecutionPath::Native;
        let selected = platform::select_recorded(&catalog, path, DeviceRequest::Automatic, &ReleaseRate::of_machine(None), Some(cache_dir)).ok()?;
        magnitude_executor::MemoryBudget::of_selected_stable(&selected).ok().map(|b| b.capacity())
    };
    READ.get().copied().or_else(|| read().inspect(|&room| { let _ = READ.set(room); })).unwrap_or(0)
}

/// Read the stored measurements into the engine's memory, where the first plan, check or
/// load would otherwise wait seconds for them.
pub fn warm_costs(cache_dir: &Path) {
    use magnitude_executor::platform::{self, DeviceRequest, ReleaseRate};
    let began = Instant::now();
    let read = || -> Option<()> {
        let catalog = seismic::Devices::discover(&[cache_dir.to_path_buf()]).ok()?;
        let path = magnitude_executor::ExecutionPath::Native;
        let selected = platform::select_recorded(&catalog, path, DeviceRequest::Automatic, &ReleaseRate::of_machine(None), Some(cache_dir)).ok()?;
        let records = magnitude_executor::KernelCache::measurement_records(cache_dir);
        magnitude_executor::assessment::ExecutorCosts::stored(&selected.reading.topology, &selected.info, &records).ok()?;
        Some(())
    };
    let done = read().is_some();
    log_line(format!("[time] stored measurements {} in {:.1}s", if done { "read" } else { "not readable" }, began.elapsed().as_secs_f64()));
}

/// Minimum stored measurement records indicating an earlier build already ran a full
/// hardware profile on this device (even before `hardware-profile-done.v1` existed).
const EXISTING_CALIBRATION_RECORDS: usize = 50;

fn hardware_profile_marker(cache_dir: &Path) -> PathBuf {
    cache_dir.join("hardware-profile-done.v1")
}

fn stored_measurement_record_count(cache_dir: &Path) -> usize {
    let dir = cache_dir.join("records").join("record.1");
    std::fs::read_dir(&dir)
        .ok()
        .map(|rd| {
            rd.filter_map(Result::ok)
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
                .count()
        })
        .unwrap_or(0)
}

/// Whether the measurement store on disk actually contains recorded measurements (so a stale
/// marker in an empty/wiped cache never tricks the app into skipping first-time calibration).
fn has_stored_measurement_records(cache_dir: &Path) -> bool {
    stored_measurement_record_count(cache_dir) > 0
}

pub fn mark_hardware_measured(cache_dir: &Path) {
    if !has_stored_measurement_records(cache_dir) {
        return;
    }
    let _ = std::fs::create_dir_all(cache_dir);
    let _ = std::fs::write(hardware_profile_marker(cache_dir), b"done\n");
}

fn hardware_marker_valid(cache_dir: &Path) -> bool {
    hardware_profile_marker(cache_dir).exists() && has_stored_measurement_records(cache_dir)
}

/// What every estimate and load of any model needs of this machine is stored.
pub fn hardware_is_measured(cache_dir: &Path) -> bool {
    // Fast O(1) check: once a hardware profile has completed and persisted measurements on this
    // device, never re-trigger the full-screen hardware profile on subsequent launches or model
    // loads (even if an unsupported standing point stalled, a newer engine build added a few
    // incremental points, or a model load is concurrently initializing Metal).
    if hardware_marker_valid(cache_dir) {
        return true;
    }
    // Upgrading from an earlier build that already completed calibration (e.g. hundreds of
    // stored records) before `hardware-profile-done.v1` existed should not re-run onboarding;
    // any few new points an engine upgrade adds settle silently during model load.
    if stored_measurement_record_count(cache_dir) >= EXISTING_CALIBRATION_RECORDS {
        mark_hardware_measured(cache_dir);
        return true;
    }
    let read = || -> Result<bool, String> {
        let catalog = seismic::Devices::discover(&[cache_dir.to_path_buf()]).map_err(|e| e.to_string())?;
        let jobs = InProcessJobs::of_machine(&catalog, cache_dir.to_path_buf(), cache_dir.to_path_buf())?;
        Ok(jobs.outstanding()?.standing.iter().all(|r| r.is_refining()))
    };
    if read().unwrap_or(false) {
        mark_hardware_measured(cache_dir);
        return true;
    }
    false
}

/// Measure what every estimate and load of any model needs of this machine, no model
/// among it, reporting through [`hardware`]. Each figure is stored as it is read, so a run
/// cut short goes on where it stopped. Returns at once when one is already running.
pub fn measure_hardware(cache_dir: std::path::PathBuf) {
    if hardware().state == "running" {
        return;
    }
    set_hardware(Hardware { state: "running".into(), ..Hardware::default() });
    let _ = seismic::threads::spawn("tsunami-hardware", move || {
        let _one = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
        let began = Instant::now();
        let outcome = (|| -> Result<(), String> {
            let catalog = seismic::Devices::discover(&[cache_dir.clone()]).map_err(|e| e.to_string())?;
            let mut jobs = InProcessJobs::of_machine(&catalog, cache_dir.clone(), cache_dir.clone())?;
            let room = room_for_models(&catalog, &cache_dir)?;
            let mut total = 0usize;
            loop {
                let all = jobs.outstanding()?;
                let left: Vec<&PointRequest> = all.standing.iter().filter(|r| !r.is_refining()).collect();
                total = total.max(left.len());
                let rows = hardware_rows(&jobs, &left, room);
                let active = rows.iter().find(|r| !r.done).map(|r| r.key);
                let done = rows.iter().filter(|r| r.done).count() as f64 / rows.len() as f64;
                let asked = 1.0 - left.len() as f64 / total.max(1) as f64;
                set_hardware(Hardware {
                    state: "running".into(),
                    progress: done.max(asked).min(0.99),
                    seconds: began.elapsed().as_secs_f64(),
                    active,
                    rows,
                    error: None,
                });
                if left.is_empty() {
                    return Ok(());
                }
                match jobs.run() {
                    Ok(_) => {}
                    // What it could not read is estimated from what it did.
                    Err(JobsStopped::Stalled { .. }) => return Ok(()),
                    Err(stopped) => return Err(stopped.to_string()),
                }
            }
        })();
        let mut result = hardware();
        result.seconds = began.elapsed().as_secs_f64();
        result.active = None;
        match outcome {
            Ok(()) => {
                result.state = "done".into();
                result.progress = 1.0;
                result.rows.iter_mut().for_each(|r| r.done = true);
                mark_hardware_measured(&cache_dir);
                invalidate_planning_caches();
            }
            Err(err) => {
                result.state = "failed".into();
                result.error = Some(short_error(&err, 200));
            }
        }
        log_line(format!("[hardware] {} in {:.1}s", result.state, result.seconds));
        set_hardware(result);
    });
}

/// Two measurement jobs at once would time each other.
static MEASURING: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Held for reading by each estimate's plan, and for writing by a measurement, which plans
/// running beside it would slow.
static PLANNING: std::sync::RwLock<()> = std::sync::RwLock::new(());

pub fn beside_plans<T>(plan: impl FnOnce() -> T) -> T {
    let _reading = PLANNING.read().unwrap_or_else(|e| e.into_inner());
    plan()
}

pub fn settle_measurements(
    manifest: &ExecutionManifest,
    report: &mut dyn FnMut(String, Option<f64>),
) -> Result<bool, String> {
    let _one = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let paths = vec![manifest.store().to_path_buf()];
    let catalog = Rc::new(seismic::Devices::discover(&paths).map_err(|e| e.to_string())?);
    let cache_dir = manifest.kernel_cache.as_deref().unwrap_or_else(|| manifest.store());
    let target = manifest.package.target.path();
    let marker = model_points_marker(manifest);
    let model_ready = marker.as_ref().is_some_and(|m| m.exists()) && model_volume_is_probed(cache_dir, target);

    let mut rounds = 0usize;
    // Always settle required standing points when either the hardware marker is absent OR
    // this model needs probing (e.g. first load or key migration), so `in_process_priced`
    // never fails with pending standing prices. Once both are present, skip cleanly.
    if !hardware_marker_valid(cache_dir) || !model_ready {
        if let Some(mut jobs) = InProcessJobs::of_load(&catalog, paths.clone(), manifest)? {
            rounds = settle(&mut jobs, "machine", report)?;
            mark_hardware_measured(cache_dir);
        }
    }
    if model_ready {
        if rounds > 0 {
            invalidate_planning_caches();
        }
        return Ok(rounds > 0);
    }
    // First load of this model (or volume curve missing): price its plan and request the
    // points its loads read (NVMe read curves + expert dequant + CPU sites), then measure them.
    report("first load of this model: finding the reads it needs".into(), Some(0.0));
    if let Err(err) = magnitude_engine::composition::in_process_priced(manifest, || Ok(())) {
        log_line(format!("[measure] pricing skipped: {err}"));
        if rounds > 0 {
            invalidate_planning_caches();
        }
        return Ok(rounds > 0);
    }
    let package = magnitude_artifacts::Package::open_manifest(&manifest.package)
        .map_err(|e| e.to_string())?;
    if let Err(err) = magnitude_engine::request_load_points(&catalog, manifest, &package) {
        log_line(format!("[measure] model load points skipped: {err}"));
        if rounds > 0 {
            invalidate_planning_caches();
        }
        return Ok(rounds > 0);
    }
    if let Some(mut jobs) = InProcessJobs::of_load(&catalog, paths, manifest)? {
        let _ = settle(&mut jobs, "this model", report)?;
    }
    if let Some(marker) = marker {
        if model_volume_is_probed(cache_dir, target) {
            let _ = std::fs::create_dir_all(marker.parent().unwrap_or(Path::new(".")));
            let _ = std::fs::write(&marker, b"settled\n");
        } else {
            log_line("[measure] volume curve still missing after settle; not writing model-points marker");
        }
    }
    invalidate_planning_caches();
    Ok(true)
}

// MARK: load history

#[derive(Clone, Serialize, Deserialize)]
pub struct LoadRecord {
    pub model_id: String,
    pub method: String,
    pub unix: u64,
    pub outcome: String,
    pub total_seconds: f64,
    pub phases: Vec<Phase>,
    pub records_before: usize,
    pub records_after: usize,
}

fn history_path(cache_dir: &Path) -> std::path::PathBuf {
    cache_dir.join("tsunami-load-history.json")
}

pub fn read_history(cache_dir: &Path) -> Vec<LoadRecord> {
    std::fs::read(history_path(cache_dir))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

pub fn append_history(cache_dir: &Path, record: LoadRecord) {
    let mut history = read_history(cache_dir);
    history.push(record);
    let keep = history.len().saturating_sub(30);
    let history = &history[keep..];
    if let Ok(bytes) = serde_json::to_vec_pretty(history) {
        let _ = std::fs::write(history_path(cache_dir), bytes);
    }
}

pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

// MARK: readable cache summary

fn json_files(dir: &Path) -> Vec<(std::path::PathBuf, u64)> {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(Result::ok)
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
                .map(|e| {
                    let mtime = e
                        .metadata()
                        .ok()
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    (e.path(), mtime)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// What the kernel cache holds, in words: measurement counts by day, tuned
/// kernels by entry point and shape, machine figures, and recent loads.
pub fn cache_summary(cache_dir: &Path) -> serde_json::Value {
    let records = json_files(&cache_dir.join("records").join("record.1"));
    let mut by_day: BTreeMap<u64, usize> = BTreeMap::new();
    for (_, mtime) in &records {
        *by_day.entry(mtime / 86_400 * 86_400).or_default() += 1;
    }
    let sessions: Vec<_> = by_day
        .iter()
        .map(|(day, n)| json!({ "day_unix": day, "records": n }))
        .collect();

    // Tuning records name the kernel entry they tuned through their evidence.
    let mut evidence_entry: BTreeMap<String, String> = BTreeMap::new();
    for (path, _) in json_files(&cache_dir.join("evidence")) {
        let Some(name) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        let short = name.rsplit('.').next().unwrap_or("").to_owned();
        if let Some(entry) = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| v.get("entry").and_then(|e| e.as_str()).map(str::to_owned))
        {
            evidence_entry.insert(short, entry);
        }
    }
    let mut kernels = Vec::new();
    for (path, mtime) in json_files(&cache_dir.join("tuning")) {
        let Some(value) = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        else {
            continue;
        };
        let evidence = value.get("evidence").and_then(|e| e.as_str()).unwrap_or("");
        let choice = value.get("choice");
        let statics = choice
            .and_then(|c| c.pointer("/overall/statics"))
            .and_then(|s| s.as_object())
            .map(|s| {
                s.iter()
                    .filter(|(_, v)| v.as_u64().is_some_and(|n| n > 1))
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        let disposition = choice
            .and_then(|c| c.get("disposition"))
            .map(|d| match d {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Object(o) => o.keys().next().cloned().unwrap_or_default(),
                _ => String::new(),
            })
            .unwrap_or_default();
        kernels.push(json!({
            "entry": evidence_entry.get(evidence).cloned().unwrap_or_else(|| "kernel".into()),
            "shape": statics,
            "disposition": disposition,
            "modified_unix": mtime,
        }));
    }
    let machine: Vec<_> = std::fs::read_dir(cache_dir.join("machine-figures"))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .flat_map(|dir| {
            let kind = dir.file_name().to_string_lossy().into_owned();
            json_files(&dir.path()).into_iter().filter_map(move |(path, _)| {
                let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
                let rate = v.get("bytes_per_second")?.as_f64()?;
                Some(json!({ "kind": kind, "gb_per_s": rate / 1e9 }))
            })
        })
        .collect();
    json!({
        "measurement_records": records.len(),
        "measurement_days": sessions,
        "tuned_kernels": kernels,
        "machine_figures": machine,
        "loads": read_history(cache_dir).into_iter().rev().take(10).collect::<Vec<_>>(),
    })
}

// MARK: plan first (Magnitude's assessment), then load

/// One context size as Magnitude's assessment sees it on this phone.
#[derive(Clone, Serialize, Deserialize, Default)]
pub struct PlanOption {
    pub context_tokens: u32,
    pub fits: bool,
    pub required_bytes: u64,
    pub deficit_bytes: u64,
    pub context_bytes: u64,
    pub resident_weight_bytes: u64,
    pub expert_slots: Option<u64>,
    pub expert_share: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    /// For the configurator: what one more expert slot costs, the bytes that
    /// don't depend on slots (weights outside the bank, context, overhead), the
    /// slot range, experts per layer, and decode speed at sampled slot counts.
    pub slot_bytes: u64,
    pub fixed_bytes: u64,
    pub weights_outside_bank_bytes: u64,
    pub floor_slots: u64,
    pub max_slots: u64,
    pub experts_per_layer: u64,
    pub budget_bytes: u64,
    pub decode_curve: Vec<(u64, f64)>,
}

/// The plan Magnitude's assessment makes for a model before anything loads:
/// the largest context that fits this app's memory, what that memory holds,
/// where the weights live, and the decode speed the measurements predict;
/// plus the same assessment at every offered context size.
#[derive(Clone, Serialize, Deserialize, Default)]
pub struct LoadPlan {
    pub fits: bool,
    /// The context the load will serve (the largest offered size that fits).
    pub context_tokens: u32,
    pub requested_context_tokens: u32,
    /// The model's own maximum context.
    pub model_context_limit: u32,
    /// Bytes the app may use (iOS's per-app limit less the engine's reserve).
    pub budget_bytes: u64,
    pub required_bytes: u64,
    /// When it does not fit even at the smallest context: by how much.
    pub deficit_bytes: u64,
    pub weights_bytes: u64,
    pub context_bytes: u64,
    pub overhead_bytes: u64,
    /// Weights held in memory, and expert bytes left on the SSD to stream.
    pub resident_weight_bytes: u64,
    pub ssd_weight_bytes: u64,
    pub expert_slots: Option<u64>,
    pub streamed: bool,
    pub expert_share: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    pub method: String,
    pub kv_codec: String,
    pub options: Vec<PlanOption>,
}

impl LoadPlan {
    /// Put the loader's own figure in place of the assessment's, and its verdict.
    pub fn checked(mut self, need: u64, accepted: bool) -> Self {
        let more = need.saturating_sub(self.required_bytes);
        log_line(format!(
            "[plan] {} tokens: assessed {:.2} GB, the loader commits {:.2} GB of {:.2}: {}",
            self.context_tokens,
            self.required_bytes as f64 / 1e9,
            need as f64 / 1e9,
            self.budget_bytes as f64 / 1e9,
            if accepted { "fits" } else { "does not leave the margin" }
        ));
        self.required_bytes += more;
        self.overhead_bytes += more;
        let context = self.context_tokens;
        for o in self.options.iter_mut().filter(|o| o.context_tokens == context) {
            o.fixed_bytes += more;
            o.required_bytes += more;
            o.fits = accepted;
        }
        if !accepted {
            self.fits = false;
            self.deficit_bytes = (self.required_bytes + margin()).saturating_sub(self.budget_bytes).max(1);
        }
        self
    }
}

impl LoadPlan {
    pub fn option(&self) -> Option<&PlanOption> {
        self.options.iter().find(|o| o.context_tokens == self.context_tokens)
    }

    /// The KV precision it serves; none where the model's own default was planned.
    pub fn codec(&self) -> Option<magnitude_state::KvCodec> {
        self.kv_codec.parse().ok()
    }

    /// What it needs with the fewest experts in memory.
    pub fn least_bytes(&self) -> u64 {
        self.option()
            .filter(|o| o.slot_bytes > 0)
            .map_or(self.required_bytes, |o| o.fixed_bytes + o.floor_slots * o.slot_bytes)
    }

    /// The experts a weight cap leaves room for; the fewest a step needs without one. More
    /// left the phone 0.1 GB from its limit and lost the GPU once, so only a profile asks.
    pub fn slots_under(&self, weight_cap: Option<u64>) -> u64 {
        let Some(o) = self.option().filter(|o| o.slot_bytes > 0) else { return 0 };
        let room = weight_cap.map_or(0, |cap| cap.saturating_sub(o.weights_outside_bank_bytes) / o.slot_bytes);
        let free = self.budget_bytes.saturating_sub(margin() + o.fixed_bytes) / o.slot_bytes;
        room.min(free).clamp(o.floor_slots, o.max_slots.max(o.floor_slots))
    }

    /// The same plan with `slots` experts in memory.
    pub fn holding(mut self, slots: u64) -> Self {
        let Some(o) = self.option().filter(|o| o.slot_bytes > 0).cloned() else { return self };
        self.expert_slots = Some(slots);
        self.expert_share = Some(slots as f64 / o.experts_per_layer.max(1) as f64);
        self.weights_bytes = o.weights_outside_bank_bytes + slots * o.slot_bytes;
        self.required_bytes = o.fixed_bytes + slots * o.slot_bytes;
        let above = o.decode_curve.iter().position(|&(at, _)| at >= slots);
        self.decode_tokens_per_second = match above {
            Some(0) => o.decode_curve.first().map(|&(_, tps)| tps),
            Some(i) => {
                let ((x0, y0), (x1, y1)) = (o.decode_curve[i - 1], o.decode_curve[i]);
                Some(y0 + (y1 - y0) * (slots - x0) as f64 / (x1 - x0).max(1) as f64)
            }
            None => o.decode_curve.last().map(|&(_, tps)| tps).or(self.decode_tokens_per_second),
        };
        self
    }
}

fn performance_tps(performance: &magnitude_engine::assessment::Performance) -> Option<f64> {
    match performance {
        magnitude_engine::assessment::Performance::Estimated(estimates) => {
            estimates.first().map(|e| e.tokens_per_second)
        }
        _ => None,
    }
}

/// Context sizes the app offers: Magnitude's own rungs (powers of two and the
/// 1.5x steps between them) from 8K up to the model's limit.
pub fn offered_contexts(limit: u32) -> Vec<u32> {
    let mut sizes: Vec<u32> = magnitude_engine::assessment::context_rungs(limit)
        .into_iter()
        .filter(|&c| c >= 8192 && c <= limit)
        .collect();
    sizes.sort_unstable();
    sizes.dedup();
    if sizes.is_empty() {
        sizes.push(limit);
    }
    sizes
}

/// Assess `model` against this phone's live memory budget at every offered
/// context size, as the Magnitude service does before a load, and choose the
/// largest that fits within `max_context` (or report the shortfall).
pub fn plan_load(
    cache_dir: &Path,
    model: &Path,
    draft: Option<&Path>,
    method: magnitude_engine::options::ModelMethod,
    kv_codec: Option<magnitude_state::KvCodec>,
    max_context: u32,
) -> Result<LoadPlan, String> {
    plan_load_within(cache_dir, model, draft, method, kv_codec, max_context, PlanScope::default())
}

/// Which contexts a plan considers, and what else the load holds.
#[derive(Clone, Copy, Default)]
pub struct PlanScope<'a> {
    /// Only the band's own top, not every size under it.
    pub exact: bool,
    /// The vision projector the load holds beside the model.
    pub projector: Option<&'a Path>,
}

/// The largest context a load the app did not configure serves.
pub const AUTO_CONTEXT: u32 = 131_072;
/// What every load leaves free of the app's memory. `TSUNAMI_MARGIN_MB` (a launch
/// environment, never set by the app) changes it, to measure what the room is worth.
pub fn margin() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| std::env::var("TSUNAMI_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(512)) << 20
}

/// A KV precision by the name a load takes it as.
pub fn codec_name(codec: magnitude_state::KvCodec) -> Option<&'static str> {
    ["dense", "affine-k8v8", "affine-k8v4", "affine-k8v2", "affine-k4v8", "affine-k4v4", "affine-k4v2", "affine-k2v8", "affine-k2v4", "affine-k2v2"]
        .into_iter()
        .find(|name| name.parse() == Ok::<_, String>(codec))
}

/// Every file of the model whose first (or only) file is `model`: GGUF splits are named
/// `<stem>-00001-of-0000N.gguf` and lie side by side.
pub fn shards(model: &Path) -> Vec<std::path::PathBuf> {
    let name = model.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let split = name.strip_suffix(".gguf").and_then(|stem| {
        let (head, count) = stem.rsplit_once("-of-")?;
        let (head, first) = head.rsplit_once('-')?;
        let count = count.parse::<usize>().ok()?;
        (first.len() == 5 && first.parse() == Ok(1usize) && count > 1).then_some((head, count))
    });
    match split {
        Some((head, count)) => (1..=count).map(|n| model.with_file_name(format!("{head}-{n:05}-of-{count:05}.gguf"))).collect(),
        None => vec![model.to_path_buf()],
    }
}

/// The context the model file says it was trained for.
pub fn model_context_limit(model: &Path) -> Option<u32> {
    let header = magnitude_artifacts::gguf::inspect_header(model).ok()?;
    magnitude_service_models::gguf::training_context_length(&header)
}

/// The contexts an automatic load may serve, the smallest first.
pub fn auto_contexts(model: &Path) -> Vec<u32> {
    let limit = model_context_limit(model).unwrap_or(u32::MAX);
    let mut sizes: Vec<u32> = (13..=AUTO_CONTEXT.ilog2()).map(|n| 1 << n).filter(|&c| c <= limit).collect();
    if limit < AUTO_CONTEXT && !limit.is_power_of_two() {
        sizes.push(limit);
        sizes.sort_unstable();
    }
    sizes
}

static MEASUREMENTS_EPOCH: AtomicU64 = AtomicU64::new(1);

pub fn measurements_epoch() -> u64 {
    MEASUREMENTS_EPOCH.load(Ordering::Acquire)
}

/// Drop cached device/measurement/plan structures after new hardware or kernel records land.
pub fn invalidate_planning_caches() {
    MEASUREMENTS_EPOCH.fetch_add(1, Ordering::AcqRel);
    ASSESSMENT_BASE_CACHE.lock().unwrap_or_else(|e| e.into_inner()).clear();
    crate::plans::clear_memory_caches();
}

struct CachedAssessmentBase {
    cache_dir: PathBuf,
    /// Measurements belong to a volume, not to a folder: every quant's header has a folder of its own.
    volume: Option<u64>,
    epoch: u64,
    structure: magnitude_engine::assessment::AssessmentStructure,
    measurements: magnitude_engine::assessment::Measurements,
}

static ASSESSMENT_BASE_CACHE: Mutex<VecDeque<CachedAssessmentBase>> = Mutex::new(VecDeque::new());

fn volume_of(storage: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(storage).ok().map(|m| m.dev())
}

/// What `read` takes from the cached base of `storage`'s volume, where there is one.
fn cached_base<T>(cache_dir: &Path, storage: &Path, read: impl FnOnce(&CachedAssessmentBase) -> T) -> Option<T> {
    let (epoch, volume) = (measurements_epoch(), volume_of(storage)?);
    let guard = ASSESSMENT_BASE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.iter().rev().find(|e| e.epoch == epoch && e.cache_dir == cache_dir && e.volume == Some(volume)).map(read)
}

/// Discover (or reuse) the device topology, selected device, and stored measurement records
/// for `(cache_dir, storage)` so repeated plans do not re-probe Metal and re-read disk records.
fn assessment_base(
    cache_dir: &Path,
    storage: &Path,
    policy: magnitude_engine::options::ModelPolicy,
    served_context: Option<usize>,
    laps: &mut Laps,
) -> Result<(magnitude_engine::assessment::AssessmentStructure, magnitude_engine::assessment::Measurements), String> {
    use magnitude_engine::assessment::AssessmentStructure;
    use magnitude_executor::platform::{DeviceRequest, ReleaseRate};

    let epoch = measurements_epoch();
    let cached = || {
        cached_base(cache_dir, storage, |hit| {
            let structure = AssessmentStructure {
                topology: Arc::clone(&hit.structure.topology),
                status: hit.structure.status.clone(),
                device: hit.structure.device,
                device_selection: hit.structure.device_selection.clone(),
                selected: hit.structure.selected.clone(),
                devices: hit.structure.devices.clone(),
                release: hit.structure.release,
                policy: policy.clone(),
                service: hit.structure.service.clone(),
                served_context,
            };
            (structure, hit.measurements.clone())
        })
    };
    if let Some(hit) = cached() {
        laps.lap("cached base")?;
        return Ok(hit);
    }
    // Plans that start together wait for the first one's.
    static READING: Mutex<()> = Mutex::new(());
    let _one = READING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = cached() {
        laps.lap("cached base")?;
        return Ok(hit);
    }

    let catalog = seismic::Devices::discover(&[storage.to_path_buf()]).map_err(|e| e.to_string())?;
    laps.lap("devices")?;
    let mut structure = AssessmentStructure::discover(
        &catalog,
        DeviceRequest::Automatic,
        Some(cache_dir),
        ReleaseRate::of_machine(None),
        policy.clone(),
        magnitude_engine::options::standard_service_limits(),
    )
    .map_err(|e| e.to_string())?;
    laps.lap("structure")?;
    let measurements = structure.stored_measurements(cache_dir, storage);
    laps.lap("measurements")?;

    let cached_structure = AssessmentStructure {
        topology: Arc::clone(&structure.topology),
        status: structure.status.clone(),
        device: structure.device,
        device_selection: structure.device_selection.clone(),
        selected: structure.selected.clone(),
        devices: structure.devices.clone(),
        release: structure.release,
        policy: magnitude_engine::options::ModelPolicy::default(),
        service: structure.service.clone(),
        served_context: None,
    };
    {
        let mut guard = ASSESSMENT_BASE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let volume = volume_of(storage);
        guard.retain(|e| !(e.epoch == epoch && e.cache_dir == cache_dir && e.volume == volume));
        if guard.len() >= 4 {
            guard.pop_front();
        }
        guard.push_back(CachedAssessmentBase {
            cache_dir: cache_dir.to_path_buf(),
            volume,
            epoch,
            structure: cached_structure,
            measurements: measurements.clone(),
        });
    }
    structure.served_context = served_context;
    Ok((structure, measurements))
}

/// Select the load device (reusing the cached discovery when available) and build the
/// resident plan, which is independent of `manifest.model.weight_bound`.
pub fn prepare_loader_resident(
    manifest: &ExecutionManifest,
    cache_dir: &Path,
) -> Result<(magnitude_executor::platform::SelectedDevice, magnitude_executor::ExecutionPlanDraft), String> {
    use magnitude_engine::planning;
    let mut laps = Laps::begin();
    let storage = manifest.store();
    let selected = match cached_base(cache_dir, storage, |e| e.structure.selected.clone()) {
        Some(selected) => selected,
        None => {
            let catalog = seismic::Devices::discover(&[storage.to_path_buf()]).map_err(|e| e.to_string())?;
            planning::select_load_device(&catalog, manifest).map_err(|e| e.to_string())?
        }
    };
    laps.lap("loader's device")?;
    let resident = planning::plan_resident(manifest, &selected).map_err(|e| e.to_string())?;
    laps.lap("resident plan")?;
    Ok((selected, resident))
}

/// Run only the banked sizing pass against an already-prepared resident plan.
pub fn loader_need_banked(
    manifest: &ExecutionManifest,
    selected: &magnitude_executor::platform::SelectedDevice,
    resident: magnitude_executor::ExecutionPlanDraft,
) -> Result<(u64, bool), String> {
    use magnitude_engine::planning;
    let mut laps = Laps::begin();
    let mut budget = magnitude_executor::MemoryBudget::of_selected_stable(selected).map_err(|e| e.to_string())?;
    // The GPU's share and what the app holds beside it count against one limit.
    let limit = budget.device.available.saturating_sub(margin());
    budget.device.available = limit;
    if let Some(ram) = budget.unified_host_ram.as_mut() {
        ram.available = ram.available.min(limit);
    }
    type Charge = magnitude_executor::AssessmentMemoryCharge;
    let measured = manifest.kernel_cache.as_deref().and_then(|kernels| cached_base(kernels, manifest.store(), |e| e.measurements.clone()));
    let banked = match &measured {
        Some(measured) => planning::plan_banked_measured::<Charge>(manifest, selected, resident, None, &budget, measured),
        None => planning::plan_banked::<Charge>(manifest, selected, resident, None, &budget),
    };
    laps.lap("banked plan")?;
    match banked {
        Ok((planned, _)) => {
            let need = planned.charge().store_demands(&selected.reading.topology, &selected.info)?;
            let need = need.allocation_bytes();
            Ok((need, need <= limit))
        }
        Err(err) => {
            // "... 6034371785 bytes are required but 5637193727 are available"
            let text = err.to_string();
            let before = text.split(" bytes are required").next().filter(|b| b.len() < text.len());
            before
                .and_then(|b| b.rsplit(|c: char| !c.is_ascii_digit()).next()?.parse().ok())
                .map(|need| (need, false))
                .ok_or(text)
        }
    }
}

/// What the loader itself will commit for `manifest`, and whether it would accept it with
/// [`margin`] of the app's memory to spare: the same planning pass a load runs, so a
/// setting it accepts does not fail for memory when it loads.
pub fn loader_need(manifest: &ExecutionManifest) -> Result<(u64, bool), String> {
    let cache_dir = manifest.kernel_cache.as_deref().unwrap_or_else(|| manifest.store());
    let (selected, resident) = prepare_loader_resident(manifest, cache_dir)?;
    loader_need_banked(manifest, &selected, resident)
}

/// One model at one context and KV precision, and nothing else.
pub fn plan_point(
    cache_dir: &Path,
    model: &Path,
    draft: Option<&Path>,
    method: magnitude_engine::options::ModelMethod,
    kv_codec: Option<magnitude_state::KvCodec>,
    context: u32,
    projector: Option<&Path>,
) -> Result<LoadPlan, String> {
    let began = Instant::now();
    let plan = plan_band(cache_dir, model, draft, method, kv_codec, context, PlanScope { exact: true, projector }, 0, context);
    log_line(format!("[plan] {context} tokens, {} took {:.1}s", kv_codec.and_then(codec_name).unwrap_or("default KV"), began.elapsed().as_secs_f64()));
    plan
}

/// [`plan_band`] over every context `scope` offers. A plan is prepared at one context and
/// its expert bank is bounded by the room that context's prompt tables leave: prepared at
/// 1M tokens, Qwen4 could hold only the 11 experts a step needs at every smaller size
/// too, though 53 fit at 32K. So the sizes are planned in bands, each prepared at its top.
fn plan_load_within(
    cache_dir: &Path,
    model: &Path,
    draft: Option<&Path>,
    method: magnitude_engine::options::ModelMethod,
    kv_codec: Option<magnitude_state::KvCodec>,
    max_context: u32,
    scope: PlanScope<'_>,
) -> Result<LoadPlan, String> {
    let limit = model_context_limit(model).unwrap_or(u32::MAX);
    let bands = [32_768u32, 131_072, max_context.max(1 << 20)];
    let mut merged: Option<LoadPlan> = None;
    let mut above = 0;
    for top in bands.into_iter().map(|top| top.min(limit)) {
        if top <= above {
            break;
        }
        crate::plans::wait_for_quiet()?;
        let plan = plan_band(cache_dir, model, draft, method, kv_codec, max_context, scope, above, top)?;
        above = top;
        merged = Some(match merged {
            None => plan,
            Some(mut best) => {
                let larger = plan.fits && plan.context_tokens > best.context_tokens;
                let mut options = std::mem::take(&mut best.options);
                options.extend(plan.options.iter().cloned());
                let mut kept = if larger || !best.fits { plan } else { best };
                kept.options = options;
                kept
            }
        });
    }
    merged.ok_or_else(|| "no context to plan".into())
}

#[allow(clippy::too_many_arguments)]
fn plan_band(
    cache_dir: &Path,
    model: &Path,
    draft: Option<&Path>,
    method: magnitude_engine::options::ModelMethod,
    kv_codec: Option<magnitude_state::KvCodec>,
    max_context: u32,
    scope: PlanScope<'_>,
    above: u32,
    ceiling: u32,
) -> Result<LoadPlan, String> {
    use magnitude_engine::assessment::{
        finish_model_assessment_at_tiers, prepare_model_assessment, AssessmentSetup,
        ModelAssessment, ModelExecution, ModelPackagePaths, ModelResidency,
        PreparedModelAssessment,
    };

    let mut laps = Laps::begin();
    crate::plans::check_cancelled()?;
    let storage = model.parent().unwrap_or(model).to_path_buf();
    let policy = magnitude_engine::options::ModelPolicy {
        method,
        kv_codec,
        ..magnitude_engine::options::ModelPolicy::default()
    };
    let (structure, measurements) = assessment_base(cache_dir, &storage, policy, Some(ceiling as usize), &mut laps)?;
    let package = ModelPackagePaths {
        target_shards: shards(model),
        projector: scope.projector.map(Path::to_path_buf),
        draft: draft.map(Path::to_path_buf),
        method,
    };
    let prepared = prepare_model_assessment(&package, &structure).map_err(|e| e.to_string())?;
    laps.lap("prepare")?;
    let context_limit = match &prepared {
        PreparedModelAssessment::Planned { facts, .. } => facts.context_limit,
        PreparedModelAssessment::Unsupported { unsupported, .. } => {
            return Err(format!("the engine cannot run this model: {unsupported:?}"));
        }
    };
    let release = structure.release;
    let setup = AssessmentSetup { structure: std::sync::Arc::new(structure), measurements };
    let prepared_execution = match &prepared {
        PreparedModelAssessment::Planned { execution, .. } => Some(&**execution),
        PreparedModelAssessment::Unsupported { .. } => None,
    };

    let mut plan = LoadPlan {
        requested_context_tokens: max_context,
        model_context_limit: context_limit,
        method: format!("{method:?}").to_lowercase(),
        kv_codec: kv_codec.and_then(codec_name).unwrap_or("default").into(),
        ..LoadPlan::default()
    };
    let mut chosen: Option<LoadPlan> = None;
    let mut smallest_shortfall: Option<LoadPlan> = None;
    let mut tiers = offered_contexts(context_limit);
    tiers.retain(|&t| t > above && t <= ceiling);
    if scope.exact {
        tiers = vec![ceiling.min(context_limit)];
    }
    for tier in tiers {
        crate::plans::check_cancelled()?;
        let assessment = finish_model_assessment_at_tiers(&prepared, &setup, Some(&[tier]), &[1024], 1)
            .map_err(|e| e.to_string())?;
        laps.lap(&format!("finish {tier}"))?;
        let execution = match assessment {
            ModelAssessment::Assessed { execution, .. } => execution,
            ModelAssessment::Unsupported { unsupported, .. } => {
                return Err(format!("the engine cannot run this model: {unsupported:?}"));
            }
        };
        let mut at = plan.clone();
        let mut option = PlanOption { context_tokens: tier, ..PlanOption::default() };
        match execution {
            ModelExecution::Fits { fit, residency } => {
                at.fits = true;
                at.context_tokens = fit.fit_context_tokens;
                at.budget_bytes = fit.domains.iter().map(|d| d.capacity_bytes).max().unwrap_or(0);
                at.required_bytes = fit.domains.iter().map(|d| d.required_bytes).max().unwrap_or(0);
                at.weights_bytes = fit.breakdown.weights_bytes;
                at.context_bytes = fit.breakdown.context_bytes;
                at.overhead_bytes = fit.breakdown.overhead_bytes;
                at.resident_weight_bytes = fit.placement.device_bytes + fit.placement.host_bytes;
                at.ssd_weight_bytes = fit.placement.disk_bytes + fit.placement.lookup_disk_bytes;
                at.expert_slots = fit.bank.as_ref().map(|b| b.slots);
                match residency {
                    ModelResidency::Resident { performance } => {
                        at.decode_tokens_per_second = performance_tps(&performance);
                    }
                    ModelResidency::Streamed { shares, performance, .. } => {
                        at.streamed = true;
                        at.expert_share = Some(shares.share());
                        at.decode_tokens_per_second = performance_tps(&performance);
                        // The configurator's inputs: what a slot costs and decode at
                        // other slot counts, from the same cost model.
                        if let Some(bank) = fit.bank.as_ref() {
                            let slot_bytes = bank.slot_bytes().unwrap_or(0);
                            let experts = shares.experts().get();
                            let floor = (shares.floor_share() * experts as f64).round() as u64;
                            let slots = shares.slots();
                            option.slot_bytes = slot_bytes;
                            option.floor_slots = floor;
                            // The assessment's bank is the most slots that fit; never past it.
                            option.max_slots = bank.ceiling.max(slots);
                            option.experts_per_layer = experts;
                            option.weights_outside_bank_bytes =
                                fit.breakdown.weights_bytes.saturating_sub(slots * slot_bytes);
                            let required = fit.domains.iter().map(|d| d.required_bytes).max().unwrap_or(0);
                            option.fixed_bytes = required.saturating_sub(slots * slot_bytes);
                            if let (
                                Some(execution),
                                magnitude_engine::assessment::Measurements::Measured {
                                    costs,
                                    streamed: magnitude_executor::assessment::Priced::Measured(figures),
                                    ..
                                },
                            ) = (prepared_execution, &setup.measurements)
                            {
                                let request = magnitude_executor::assessment::AssessmentRequest {
                                    context_limit: tier,
                                    performance_depths: vec![1024],
                                    sequences: 1,
                                    release,
                                };
                                let top = option.max_slots.max(floor + 1);
                                let mut samples: Vec<u64> = (0..=8u64).map(|i| floor + (top - floor) * i / 8).collect();
                                samples.push(slots);
                                samples.sort_unstable();
                                samples.dedup();
                                for s in samples {
                                    crate::plans::check_cancelled()?;
                                    if let Ok(perf) = magnitude_engine::assessment::streamed_estimate(
                                        costs, figures, execution, bank, &request, shares.held(s),
                                    ) {
                                        if let Some(tps) = performance_tps(&perf) {
                                            option.decode_curve.push((s, tps));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                option.fits = true;
            }
            ModelExecution::DoesNotFit(shortfall) => {
                at.context_tokens = shortfall.fit_context_tokens;
                at.budget_bytes = shortfall.domains.iter().map(|d| d.capacity_bytes).max().unwrap_or(0);
                at.required_bytes = shortfall.domains.iter().map(|d| d.required_bytes).max().unwrap_or(0);
                at.deficit_bytes = shortfall.deficit_bytes.get();
            }
        }
        option.required_bytes = at.required_bytes;
        option.deficit_bytes = at.deficit_bytes;
        option.context_bytes = at.context_bytes;
        option.resident_weight_bytes = at.resident_weight_bytes;
        option.expert_slots = at.expert_slots;
        option.expert_share = at.expert_share;
        option.decode_tokens_per_second = at.decode_tokens_per_second;
        option.budget_bytes = at.budget_bytes;
        plan.options.push(option);
        plan.budget_bytes = plan.budget_bytes.max(at.budget_bytes);
        if at.fits && tier <= max_context {
            chosen = Some(at);
        } else if !at.fits && smallest_shortfall.is_none() {
            smallest_shortfall = Some(at);
        }
    }
    laps.lap("curve")?;
    let options = std::mem::take(&mut plan.options);
    let mut result = chosen.or(smallest_shortfall).unwrap_or(plan);
    result.options = options;
    result.requested_context_tokens = max_context;
    result.model_context_limit = context_limit;
    Ok(result)
}

/// Logs what each stage of planning took.
struct Laps(Instant, Vec<String>);
impl Laps {
    fn begin() -> Self {
        Self(Instant::now(), Vec::new())
    }
    fn lap(&mut self, stage: &str) -> Result<(), String> {
        self.1.push(format!("{stage} {:.1}", self.0.elapsed().as_secs_f64()));
        let paused = crate::plans::stand_aside()?;
        if paused.as_millis() > 0 {
            self.1.push(format!("paused {:.1}", paused.as_secs_f64()));
        }
        self.0 = Instant::now();
        Ok(())
    }
}
impl Drop for Laps {
    fn drop(&mut self) {
        log_line(format!("[plan] seconds: {}", self.1.join(", ")));
    }
}

pub fn describe_plan(plan: &LoadPlan) -> String {
    let gb = |b: u64| b as f64 / 1e9;
    if !plan.fits {
        return format!(
            "does not fit even at {} tokens: needs {:.2} GB, this app may use {:.2} GB ({:.2} GB short)",
            plan.context_tokens,
            gb(plan.required_bytes),
            gb(plan.budget_bytes),
            gb(plan.deficit_bytes)
        );
    }
    let speed = plan
        .decode_tokens_per_second
        .map(|t| format!(" · ~{t:.1} tok/s predicted"))
        .unwrap_or_default();
    format!(
        "{} tokens of context · {:.2} of {:.2} GB (weights {:.2}, context {:.2}, other {:.2}) · {:.1} GB of experts stream from SSD{speed}",
        plan.context_tokens,
        gb(plan.required_bytes),
        gb(plan.budget_bytes),
        gb(plan.weights_bytes),
        gb(plan.context_bytes),
        gb(plan.overhead_bytes),
        gb(plan.ssd_weight_bytes),
    )
}

/// A long engine error cut to what a person needs: engine errors can embed whole
/// kernel bindings (thousands of characters). The full text stays in the log.
pub fn short_error(text: &str, limit: usize) -> String {
    // Drop embedded binding dumps: "... with HeadBinding { ... }: reason" keeps the reason.
    let mut text = text.to_owned();
    if let (Some(start), Some(end)) = (text.find(" with "), text.rfind("}: ")) {
        if end > start {
            text = format!("{}: {}", &text[..start], &text[end + 3..]);
        }
    }
    if text.chars().count() > limit {
        let cut: String = text.chars().take(limit).collect();
        format!("{cut}…")
    } else {
        text
    }
}

/// One of the three ready-made settings the plan offers.
#[derive(Clone, Serialize, Deserialize, Default)]
pub struct PlanChoice {
    /// "most-context" | "balanced" | "fastest"
    pub key: String,
    pub context_tokens: u32,
    /// The `--kv-codec` name the load takes.
    pub kv_codec: String,
    pub decode_tokens_per_second: Option<f64>,
    pub expert_share: Option<f64>,
    /// Experts held in RAM per layer (bank slots).
    pub expert_slots: Option<u64>,
    pub required_bytes: u64,
    pub context_bytes: u64,
    pub budget_bytes: u64,
    pub fits: bool,
    pub deficit_bytes: u64,
    pub slot_bytes: u64,
    pub fixed_bytes: u64,
    pub weights_outside_bank_bytes: u64,
    pub floor_slots: u64,
    pub max_slots: u64,
    pub experts_per_layer: u64,
    pub decode_curve: Vec<(u64, f64)>,
    /// none | mtp | dflash2: what drafts tokens for this option.
    #[serde(default)]
    pub drafter: String,
}

/// Plan every drafter in `drafters` (`(method, draft file, name)`) at every
/// context and KV precision, and pick the three settings across all of them.
pub fn plan_choices_across(
    cache_dir: &Path,
    model: &Path,
    drafters: &[(magnitude_engine::options::ModelMethod, Option<std::path::PathBuf>, &str)],
    only: Option<&[String]>,
) -> Result<(Vec<PlanChoice>, Vec<PlanChoice>), String> {
    let mut all = Vec::new();
    let mut last_err = None;
    for (method, draft, name) in drafters {
        match plan_choices(cache_dir, model, draft.as_deref(), *method, only) {
            Ok((_, options)) => {
                for mut option in options {
                    option.drafter = (*name).to_owned();
                    option.key = format!("{}-{}-{}", option.context_tokens, option.kv_codec, name);
                    all.push(option);
                }
            }
            Err(err) => {
                log_line(format!("[plan] drafter {name}: {err}"));
                last_err = Some(err);
            }
        }
    }
    if all.is_empty() {
        return Err(last_err.unwrap_or_else(|| "this model could not be planned".into()));
    }
    let fitting: Vec<&PlanChoice> = all.iter().filter(|c| c.fits).collect();
    let tps = |c: &PlanChoice| c.decode_tokens_per_second.unwrap_or(0.0);
    let most = fitting.iter().max_by(|a, b| a.context_tokens.cmp(&b.context_tokens).then(tps(a).total_cmp(&tps(b)))).map(|c| (*c).clone());
    let fastest = fitting.iter().max_by(|a, b| tps(a).total_cmp(&tps(b)).then(a.context_tokens.cmp(&b.context_tokens))).map(|c| (*c).clone());
    let top = fastest.as_ref().map(tps).unwrap_or(0.0);
    let balanced = fitting
        .iter()
        .filter(|c| tps(c) >= 0.85 * top)
        .max_by(|a, b| a.context_tokens.cmp(&b.context_tokens).then(tps(a).total_cmp(&tps(b))))
        .map(|c| (*c).clone());
    let mut choices = Vec::new();
    for (key, choice) in [("most-context", most), ("balanced", balanced), ("fastest", fastest)] {
        if let Some(mut choice) = choice {
            choice.key = key.into();
            choices.push(choice);
        }
    }
    all.sort_by(|a, b| b.context_tokens.cmp(&a.context_tokens).then(tps(b).total_cmp(&tps(a))));
    Ok((choices, all))
}

/// Plan every offered context at every KV precision (or `only` those named) and pick
/// three settings: the most context that fits, the fastest, and the most context within
/// 15% of the fastest decode. Stands aside for loads and replies.
pub fn plan_choices(
    cache_dir: &Path,
    model: &Path,
    draft: Option<&Path>,
    method: magnitude_engine::options::ModelMethod,
    only: Option<&[String]>,
) -> Result<(Vec<PlanChoice>, Vec<PlanChoice>), String> {
    use magnitude_state::KvCodec;
    let mut fitting: Vec<PlanChoice> = Vec::new();
    let mut last_err = None;
    // The Metal backend runs dense and affine K8/V4 KV; rotated K4/V4 is CUDA/CPU only
    // ("unsupported on the metal backend: native rotated K4/V4 KV codec").
    let codecs = vec![
        (KvCodec::AffineK2V2, "affine-k2v2"),
        (KvCodec::AffineK2V4, "affine-k2v4"),
        (KvCodec::AffineK4V2, "affine-k4v2"),
        (KvCodec::AffineK2V8, "affine-k2v8"),
        (KvCodec::AffineK4V8, "affine-k4v8"),
        (KvCodec::AffineK8V2, "affine-k8v2"),
        (KvCodec::AffineK4V4, "affine-k4v4"),
        (KvCodec::AffineK8V4, "affine-k8v4"),
        (KvCodec::AffineK8V8, "affine-k8v8"),
        (KvCodec::Dense, "dense"),
    ];
    for (codec, name) in codecs {
        if only.is_some_and(|only| !only.iter().any(|o| o == name)) {
            continue;
        }
        match plan_load(cache_dir, model, draft, method, Some(codec), 1 << 20) {
            Ok(plan) => {
                let from = fitting.len();
                for option in &plan.options {
                    fitting.push(PlanChoice {
                        key: String::new(),
                        context_tokens: option.context_tokens,
                        kv_codec: name.into(),
                        decode_tokens_per_second: option.decode_tokens_per_second,
                        expert_share: option.expert_share,
                        expert_slots: option.expert_slots,
                        required_bytes: option.required_bytes,
                        context_bytes: option.context_bytes,
                        budget_bytes: plan.budget_bytes,
                        fits: option.fits,
                        deficit_bytes: option.deficit_bytes,
                        slot_bytes: option.slot_bytes,
                        fixed_bytes: option.fixed_bytes,
                        weights_outside_bank_bytes: option.weights_outside_bank_bytes,
                        floor_slots: option.floor_slots,
                        max_slots: option.max_slots,
                        experts_per_layer: option.experts_per_layer,
                        decode_curve: option.decode_curve.clone(),
                        drafter: String::new(),
                    });
                }
                check_contexts(cache_dir, model, draft, method, codec, &mut fitting[from..]);
            }
            Err(err) => last_err = Some(err),
        }
    }
    let all = fitting.clone();
    fitting.retain(|c| c.fits);
    if fitting.is_empty() {
        if !all.is_empty() {
            return Ok((Vec::new(), all));
        }
        return Err(last_err.unwrap_or_else(|| "no context size fits this app's memory".into()));
    }
    let tps = |c: &PlanChoice| c.decode_tokens_per_second.unwrap_or(0.0);
    let most = fitting
        .iter()
        .max_by(|a, b| a.context_tokens.cmp(&b.context_tokens).then(tps(a).total_cmp(&tps(b))))
        .cloned();
    let fastest = fitting
        .iter()
        .max_by(|a, b| tps(a).total_cmp(&tps(b)).then(a.context_tokens.cmp(&b.context_tokens)))
        .cloned();
    let top = fastest.as_ref().map(tps).unwrap_or(0.0);
    let balanced = fitting
        .iter()
        .filter(|c| tps(c) >= 0.85 * top)
        .max_by(|a, b| a.context_tokens.cmp(&b.context_tokens).then(tps(a).total_cmp(&tps(b))))
        .cloned();
    let mut choices = Vec::new();
    for (key, choice) in [("most-context", most), ("balanced", balanced), ("fastest", fastest)] {
        if let Some(mut choice) = choice {
            choice.key = key.into();
            choices.push(choice);
        }
    }
    // Every setting planned (fitting or not), largest context first.
    let mut all = all;
    all.sort_by(|a, b| b.context_tokens.cmp(&a.context_tokens).then(tps(b).total_cmp(&tps(a))));
    for option in &mut all {
        option.key = format!("{}-{}", option.context_tokens, option.kv_codec);
    }
    Ok((choices, all))
}

/// Put one precision's contexts to the loader's own check, from the largest down to the
/// first it accepts: smaller ones need less. What it commits beyond the assessment is kept
/// off the experts the smaller ones may hold.
fn check_contexts(
    cache_dir: &Path,
    model: &Path,
    draft: Option<&Path>,
    method: magnitude_engine::options::ModelMethod,
    codec: magnitude_state::KvCodec,
    choices: &mut [PlanChoice],
) {
    choices.sort_by_key(|c| std::cmp::Reverse(c.context_tokens));
    let mut more = None;
    for c in choices.iter_mut().filter(|c| c.fits) {
        let least = if c.slot_bytes > 0 { c.fixed_bytes + c.floor_slots * c.slot_bytes } else { c.required_bytes };
        if more.is_none() {
            let passes = least + margin() <= c.budget_bytes && {
                if crate::plans::wait_for_quiet().is_err() {
                    return;
                }
                let cap = (c.slot_bytes > 0).then(|| {
                    magnitude_executor::WeightBound::Cap(c.weights_outside_bank_bytes + c.floor_slots * c.slot_bytes)
                });
                let context = Some(c.context_tokens as usize);
                let need = crate::resolve_engine(model, draft.map(Path::to_path_buf), method, Some(codec), true, context, cache_dir, cap, None)
                    .and_then(|resolved| loader_need(&resolved.manifest));
                match need {
                    Ok((need, accepted)) => {
                        let beyond = need.saturating_sub(least);
                        c.fixed_bytes += beyond;
                        c.required_bytes += beyond;
                        more = accepted.then_some(beyond);
                        accepted
                    }
                    Err(err) => {
                        log_line(format!("[plan] {} at {} tokens was not checked: {err}", c.kv_codec, c.context_tokens));
                        false
                    }
                }
            };
            c.fits = passes;
            if !passes {
                continue;
            }
        }
        if c.slot_bytes > 0 {
            let kept = if c.fixed_bytes + c.floor_slots * c.slot_bytes > least { 0 } else { more.unwrap_or(0) };
            let room = c.budget_bytes.saturating_sub(margin() + c.fixed_bytes + kept) / c.slot_bytes;
            c.max_slots = room.min(c.max_slots).max(c.floor_slots);
        }
    }
}

/// Magnitude's prefill estimate for a resolved load: the whole-context prompt's
/// seconds split into the part that doesn't depend on the expert bank and the
/// routed (expert) part at the plan's holding (`PlanPrices::streamed_prefill_costs`).
#[derive(Clone, Copy, Serialize, Deserialize, Default)]
pub struct PrefillEstimate {
    pub tokens_per_second: f64,
    pub non_routed_seconds: f64,
    pub routed_seconds: f64,
    pub prompt_tokens: u64,
    pub slots: u64,
}

pub fn prefill_estimate(manifest: &ExecutionManifest) -> Result<PrefillEstimate, String> {
    use magnitude_executor::assessment::Priced;
    let paths = vec![manifest.store().to_path_buf()];
    let catalog = seismic::Devices::discover(&paths).map_err(|e| e.to_string())?;
    let selected = magnitude_engine::planning::select_load_device(&catalog, manifest).map_err(|e| e.to_string())?;
    let budget = magnitude_executor::MemoryBudget::of_selected_live(&selected).map_err(|e| e.to_string())?;
    let resident = magnitude_engine::planning::plan_resident(manifest, &selected).map_err(|e| e.to_string())?;
    let (charged, _) = magnitude_engine::planning::plan_banked::<magnitude_executor::AssessmentMemoryCharge>(
        manifest, &selected, resident.clone(), None, &budget,
    )
    .map_err(|e| e.to_string())?;
    let kernels = manifest.kernel_cache.as_deref().ok_or("no kernel cache")?;
    let measurements = magnitude_engine::assessment::stored_measurements(
        &selected.reading.topology,
        &selected.info,
        kernels,
        manifest.store(),
    );
    let prices = match magnitude_engine::planning::plan_prices(&measurements, &resident) {
        Priced::Measured(prices) => prices,
        Priced::Pending(_) => return Err("measurements pending".into()),
        Priced::Unavailable(reason) => return Err(reason),
    };
    let held_pass = charged.charge().held_pass.get() as u64;
    let costs = match prices
        .streamed_prefill_costs(charged.draft(), &manifest.definition, held_pass)
        .map_err(|e| e.to_string())?
    {
        Priced::Measured(costs) => costs,
        Priced::Pending(_) => return Err("measurements pending".into()),
        Priced::Unavailable(reason) => return Err(reason),
    };
    let prompt_tokens = manifest.definition.decoder.context_limit as u64;
    let slots = charged.draft().load().expert_bank().map(|b| b.slots).unwrap_or(0);
    Ok(PrefillEstimate {
        tokens_per_second: prompt_tokens as f64 / costs.prefill_prompt_s.max(1e-9),
        non_routed_seconds: costs.non_routed_prompt_s,
        routed_seconds: costs.routed_prompt_s,
        prompt_tokens,
        slots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_marker_requires_stored_records_and_persists_once_measured() {
        let dir = std::env::temp_dir().join(format!(
            "tsunami-hw-test-{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // Fresh empty cache must run hardware profile.
        assert!(!hardware_marker_valid(&dir));
        mark_hardware_measured(&dir);
        assert!(!hardware_marker_valid(&dir), "marker must not be written without stored measurement records");

        // Once records exist and hardware profile completes (even after JobsStopped::Stalled),
        // the marker stays valid across restarts and new model loads.
        let records = dir.join("records").join("record.1");
        std::fs::create_dir_all(&records).unwrap();
        std::fs::write(records.join("sample.json"), b"{}").unwrap();
        mark_hardware_measured(&dir);
        assert!(hardware_marker_valid(&dir));
        assert!(hardware_is_measured(&dir));

        // Upgrading from an older calibrated build (without the marker file yet, but with a
        // populated record store) must also be treated as already measured and write the marker.
        let _ = std::fs::remove_file(hardware_profile_marker(&dir));
        for i in 0..EXISTING_CALIBRATION_RECORDS {
            std::fs::write(records.join(format!("r{i}.json")), b"{}").unwrap();
        }
        assert!(hardware_is_measured(&dir));
        assert!(hardware_marker_valid(&dir));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
