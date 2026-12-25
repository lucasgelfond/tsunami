//! Tsunami iOS static library bridge.
//! Exposes a clean C ABI to SwiftUI that runs Magnitude's Rust/Metal SSD-streaming
//! engine in-process behind an HTTP server on 127.0.0.1, serving both the bundled
//! Pi web UI and OpenAI/Anthropic + model lifecycle + zero-CORS web search endpoints.

mod fetching;
mod listening;
mod plans;
mod watch;
mod progress;

use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::future::BoxFuture;
use magnitude_engine::chat::SessionLimits;
use magnitude_engine::composition::{EngineConfiguration, start_in_process};
use magnitude_engine::invocation::{InvocationSource, SingleEngine};
use magnitude_engine::options::{
    ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection, standard_service_limits,
};
use magnitude_engine::worker::EngineClient;
use magnitude_executor::platform::{DeviceRequest, ReleaseRate};
use magnitude_executor::{ExecutionPath, TuningSettings};
use magnitude_serving::engine::{EngineHost, EngineInvocation};
use magnitude_serving::{
    BoundInvocation, HostChat, LoadProgress, ModelInvocation, ModelLookup, ModelUnavailable,
    ServedModels, Serving, ServingError,
};
use magnitude_service_contracts::inventory::ModelPreviewSource;
use magnitude_service_models::{InventoryConfig, ManagedModelStore};
use magnitude_state::KvCodec;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::ffi::{CStr, c_char};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

fn available_memory_bytes() -> u64 {
    tsunami_ios::telemetry::available_memory_bytes()
}

struct LoadedModel {
    model_id: String,
    model_name: String,
    context_tokens: u64,
    drafting: String,
    single: SingleEngine,
    client: EngineClient,
}

#[derive(Clone, Serialize)]
struct ModelStatus {
    state: String,
    model_id: Option<String>,
    model_name: Option<String>,
    stage: Option<String>,
    progress: Option<f64>,
    calibration_records: usize,
    error: Option<String>,
    context_tokens: Option<u64>,
    drafting: Option<String>,
    available_memory_bytes: u64,
    /// The load's phases in order, each with its state, detail and timing.
    phases: Vec<progress::Phase>,
    /// The latest engine log lines (filled when the status is read).
    log: Vec<String>,
    /// Seconds since the current load began.
    load_seconds: Option<f64>,
    #[serde(skip)]
    load_began: Option<std::time::Instant>,
    /// Magnitude's plan for the current load, once made.
    plan: Option<progress::LoadPlan>,
    /// Every setting the load's plan considered (choices + options), for the app.
    plan_options: Option<serde_json::Value>,
    /// The loaded model takes pictures.
    vision: bool,
    /// The KV precision the load serves, by its `kv_codec` name.
    kv_codec: Option<&'static str>,
    /// The setting asked for does not fit this phone; the automatic one was loaded.
    setting_refused: bool,
    /// How many of the loaded setting's kernels have no stored tuning.
    untuned: Option<u64>,
}

struct AppState {
    cache_dir: PathBuf,
    loaded: RwLock<Option<Arc<LoadedModel>>>,
    status: RwLock<ModelStatus>,
    http_client: reqwest::Client,
    /// Magnitude's model store, opened on the first estimate: it reads a Hugging Face
    /// GGUF's header, sharing the tokenizer between a repo's quants, and caches it.
    previews: tokio::sync::OnceCell<ManagedModelStore>,
    /// Estimates run one at a time.
    /// A permit for each plan that may be made at once.
    estimating: tokio::sync::Semaphore,
    /// Counts loads and unloads: a load that is not the latest of them gives its model up.
    asked: std::sync::atomic::AtomicU64,
    /// Held while a model loads or is let go of, so no two are ever in memory.
    turn: std::sync::Mutex<()>,
    /// Counts interactive foreground plans so a newer setting supersedes any earlier one.
    foreground_plan_gen: Arc<std::sync::atomic::AtomicU64>,
    /// Serializes interactive foreground plans so stale and new ones never compete for CPU/RAM.
    foreground_plan_lock: Arc<tokio::sync::Mutex<()>>,
}

impl AppState {
    fn set_status(&self, f: impl FnOnce(&mut ModelStatus)) {
        if let Ok(mut guard) = self.status.write() {
            f(&mut guard);
            guard.available_memory_bytes = available_memory_bytes();
        }
    }

    /// Update one load phase and mirror it into the headline stage/progress.
    fn phase(&self, key: &str, f: impl FnOnce(&mut progress::Phase)) {
        self.set_status(|s| {
            let mut running = false;
            if let Some(phase) = s.phases.iter_mut().find(|p| p.key == key) {
                f(phase);
                if phase.state == "running" {
                    running = true;
                    s.stage = Some(format!("{} · {}", phase.title, phase.detail));
                }
            }
            // Phases run one after another: starting one closes any still open.
            if running {
                for other in s.phases.iter_mut().filter(|p| p.key != key && p.state == "running") {
                    let detail = other.detail.clone();
                    other.finish("done", detail);
                }
            }
            let n = s.phases.len().max(1) as f64;
            let done = s
                .phases
                .iter()
                .map(|p| match p.state.as_str() {
                    "done" | "cached" => 1.0,
                    "running" => p.progress.unwrap_or(0.0),
                    _ => 0.0,
                })
                .sum::<f64>();
            s.progress = Some((done / n).clamp(0.0, 1.0));
        });
    }
}

struct DynamicServedModels {
    state: Arc<AppState>,
    limits: SessionLimits,
}

impl ServedModels for DynamicServedModels {
    fn invoke(
        &self,
        _model: Option<&str>,
        _progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
        let state = Arc::clone(&self.state);
        let limits = self.limits;
        Box::pin(async move {
            let loaded = state
                .loaded
                .read()
                .ok()
                .and_then(|g| g.clone())
                .ok_or_else(|| {
                    ServingError::Model(ModelUnavailable::NotFound(
                        "no model is currently loaded".to_owned(),
                    ))
                })?;
            let invocation = loaded.single.resolve(&loaded.model_id).await?;
            Ok(BoundInvocation {
                model: loaded.model_id.clone(),
                invocation: Box::new(EngineInvocation::new(invocation, limits))
                    as Box<dyn ModelInvocation>,
            })
        })
    }

    fn host(&self, _lookup: ModelLookup<'_>) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        let state = Arc::clone(&self.state);
        Box::pin(async move {
            let loaded = state
                .loaded
                .read()
                .ok()
                .and_then(|g| g.clone())
                .ok_or_else(|| {
                    ServingError::Model(ModelUnavailable::NotFound(
                        "no model is currently loaded".to_owned(),
                    ))
                })?;
            let invocation = loaded.single.resolve(&loaded.model_id).await?;
            Ok(Arc::new(EngineHost::new(invocation.host)) as Arc<dyn HostChat>)
        })
    }
}

#[derive(Deserialize)]
struct LoadRequest {
    model_id: String,
    model_name: Option<String>,
    model_path: String,
    draft_path: Option<String>,
    /// The same drafter compiled for Core ML, in a folder with its `drafter.json` and
    /// `codebooks.bin`: it then drafts on the Neural Engine in place of `draft_path`'s.
    coreml_draft: Option<PathBuf>,
    /// The model's vision projector: with it the load takes pictures, and holds fewer
    /// experts for the memory it needs.
    projector_path: Option<PathBuf>,
    /// Speculative method: "auto" (default: separate draft if given, else the
    /// model's embedded MTP head, else plain), "mtp", "plain", "dflash2", "dflash", "dspark".
    method: Option<String>,
    context_tokens: Option<usize>,
    kv_codec: Option<String>,
    lookahead: Option<bool>,
    /// Tune missing kernels during this load (one-time, minutes). Off by
    /// default: a first load serves the engine's default kernels quickly and
    /// the app offers tuning later.
    tune_kernels: Option<bool>,
    /// Cap on the weight bytes held in memory: fewer expert slots than would fit.
    weight_cap_bytes: Option<u64>,
    /// Let the engine choose the context (`progress::plan_auto`): the app has no
    /// settings saved for this model.
    auto: Option<bool>,
}

fn count_calibration_records(cache_dir: &Path) -> usize {
    let dir = cache_dir.join("records").join("record.1");
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(Result::ok)
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
                .count()
        })
        .unwrap_or(0)
}

async fn api_status(State(state): State<Arc<AppState>>) -> Json<ModelStatus> {
    let cal_count = count_calibration_records(&state.cache_dir);
    // The engine drops its model when the GPU is taken from it (iOS does that to an app
    // in the background): say so, so the app loads it again.
    let lost = state.loaded.read().ok().and_then(|g| g.as_ref().and_then(|m| m.client.check().err()));
    if let Some(err) = lost {
        progress::log_line(format!("[load] the engine lost the model: {err}"));
        watch::settled();
        drop_model(&state);
    }
    let mut snapshot = state
        .status
        .read()
        .map(|g| g.clone())
        .unwrap_or(ModelStatus {
            state: "error".into(),
            model_id: None,
            model_name: None,
            stage: None,
            progress: None,
            calibration_records: cal_count,
            error: Some("status lock poisoned".into()),
            context_tokens: None,
            drafting: None,
            available_memory_bytes: available_memory_bytes(),
            phases: Vec::new(),
            log: Vec::new(),
            load_seconds: None,
            load_began: None,
            plan: None,
            plan_options: None,
            vision: false,
            kv_codec: None,
            setting_refused: false,
            untuned: None,
        });
    snapshot.calibration_records = cal_count;
    if snapshot.state == "loading" {
        for phase in &mut snapshot.phases {
            if phase.state == "running" {
                phase.tick();
            }
        }
        snapshot.load_seconds = snapshot.load_began.map(|b| b.elapsed().as_secs_f64());
    }
    // The GPU is lost and the engine still lets go of the model: nothing answers. Where it
    // never does, its memory is taken until the app closes.
    if watch::stuck() {
        snapshot.state = "stuck".into();
    } else if snapshot.state == "ready" && watch::losing() {
        snapshot.state = "losing".into();
    }
    snapshot.log = progress::recent_log(60);
    snapshot.available_memory_bytes = available_memory_bytes();
    Json(snapshot)
}

async fn api_calibration_records(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let dir = state.cache_dir.join("records").join("record.1");
    let mut entries: Vec<(u64, String, String)> = Vec::new();
    let mut total_bytes: u64 = 0;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for entry in rd.filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let meta = entry.metadata().ok();
            let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            total_bytes = total_bytes.saturating_add(size);
            let mtime = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_owned();
            let raw = std::fs::read_to_string(&path).unwrap_or_default();
            entries.push((mtime, id, raw));
        }
    }
    entries.sort_by(|a, b| b.0.cmp(&a.0));
    let total_records = entries.len();
    let sample: Vec<serde_json::Value> = entries
        .into_iter()
        .take(60)
        .map(|(mtime, id, raw)| {
            let short_id = if id.len() > 12 { &id[..12] } else { &id };
            json!({
                "id": short_id,
                "modified_unix": mtime,
                "raw": raw.trim(),
            })
        })
        .collect();
    Json(json!({
        "total_records": total_records,
        "cache_bytes": total_bytes,
        "records": sample,
    }))
}

/// Let go of the model, and of one still loading. Answers once its memory is free, or, after
/// a limit, that it is not: the status then says "stuck".
/// End the reply being written in order: its stream still brings what was made, with its
/// tokens, and then closes. The engine keeps the state it reached, so that going on with the
/// reply (`continue_token_ids`) computes next to nothing. Answers once nothing is written.
async fn api_chat_stop() -> Response {
    let ended = tokio::time::timeout(std::time::Duration::from_secs(3), magnitude_engine::chat::cut_off()).await;
    Json(json!({ "ok": ended.is_ok() })).into_response()
}

/// Optional chat-state persistence hooks used by the client when KV-on-disk is enabled.
async fn api_chat_save() -> Response {
    Json(json!({ "ok": false })).into_response()
}

async fn api_chat_delete() -> Response {
    Json(json!({ "ok": true })).into_response()
}

async fn api_chat_keep() -> Response {
    Json(json!({ "ok": true })).into_response()
}

async fn api_unload(State(state): State<Arc<AppState>>) -> Response {
    drop_model(&state);
    let gone = tokio::task::spawn_blocking(move || {
        // A load under way ends first: it finds itself no longer wanted.
        let _turn = state.turn.lock().unwrap_or_else(|e| e.into_inner());
        // One asked for meanwhile takes its turn after this, and waits for the same.
        watch::let_go()
    })
    .await
    .unwrap_or(false);
    let status = if gone { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (status, Json(json!({ "ok": gone }))).into_response()
}

/// No model is loaded, or wanted, from here on; its memory follows.
fn drop_model(state: &AppState) {
    state.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if let Ok(mut guard) = state.loaded.write() {
        *guard = None;
    }
    state.set_status(|s| {
        s.state = "idle".into();
        s.model_id = None;
        s.model_name = None;
        s.stage = None;
        s.progress = None;
        s.error = None;
        s.context_tokens = None;
        s.drafting = None;
        s.phases = Vec::new();
        s.load_seconds = None;
        s.load_began = None;
    });
}

async fn api_load(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadRequest>,
) -> Response {
    // One load at a time: a second concurrent load would hold two models' worth of
    // memory and is the quickest way to get the app killed.
    if state.status.read().is_ok_and(|s| s.state == "loading") {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": "A model is already loading; wait for it to finish." })),
        )
            .into_response();
    }
    // Drop any previous model immediately to reclaim Metal/RAM before loading.
    let number = state.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
    if let Ok(mut guard) = state.loaded.write() {
        *guard = None;
    }

    let model_id = req.model_id.clone();
    let model_name = req.model_name.unwrap_or_else(|| model_id.clone());
    let model_path = PathBuf::from(&req.model_path);
    if !model_path.exists() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("Model file not found: {}", model_path.display()) })),
        )
            .into_response();
    }
    let method = match req.method.as_deref().map(str::to_ascii_lowercase).as_deref() {
        None | Some("auto") => ModelMethod::Auto,
        Some("mtp") => ModelMethod::Mtp,
        Some("plain") => ModelMethod::Plain,
        Some("dflash2") => ModelMethod::DFlash2,
        Some("dflash") => ModelMethod::DFlash,
        Some("dspark") => ModelMethod::DSpark,
        Some(other) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("Unknown speculative method: {other}") })),
            )
                .into_response();
        }
    };
    // The embedded MTP head and plain decoding never read a separate draft; leaving
    // one in the package would only cost its resident memory.
    let draft_path = match method {
        ModelMethod::Mtp | ModelMethod::Plain => None,
        _ => req.draft_path.map(PathBuf::from).filter(|p| p.exists()),
    };

    let coreml_draft = req.coreml_draft.filter(|_| draft_path.is_some());

    state.set_status(|s| {
        s.state = "loading".into();
        s.model_id = Some(model_id.clone());
        s.model_name = Some(model_name.clone());
        s.stage = Some("Reading model & planning memory…".into());
        s.progress = Some(0.0);
        s.error = None;
        s.drafting = None;
        s.phases = progress::load_phases();
        s.plan = None;
        s.load_began = Some(std::time::Instant::now());
        s.load_seconds = Some(0.0);
    });
    let method_name = req.method.clone().unwrap_or_else(|| "auto".into());
    progress::log_line(format!("[load] {model_id} method={method_name} path={}", model_path.display()));

    let kv_codec = match req.kv_codec.as_deref().map(str::parse::<KvCodec>) {
        // Magnitude picks per model: 8/4-bit where it can, 16-bit for models whose
        // history rows must be exact (Inkling 2 Mini).
        _ if req.auto == Some(true) => None,
        None => Some(KvCodec::AffineK8V4),
        Some(Ok(codec)) => Some(codec),
        Some(Err(err)) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response();
        }
    };
    let lookahead = req.lookahead.unwrap_or(true);
    let context_tokens = req.context_tokens.filter(|_| req.auto != Some(true)).unwrap_or(32768);
    // A size past the model's own limit is refused, not lowered.
    let limit = progress::model_context_limit(&model_path).unwrap_or(u32::MAX) as usize;
    let context_tokens = Some(context_tokens.min(limit));
    let tune_kernels = req.tune_kernels.unwrap_or(false);
    let auto = req.auto.unwrap_or(false);
    let weight_cap_bytes = req.weight_cap_bytes.filter(|_| !auto);
    magnitude_engine::worker::PREPARE_ON_THREAD.store(tune_kernels, std::sync::atomic::Ordering::Relaxed);
    // This bridge settles measurements itself (once per model, with progress).
    magnitude_engine::composition::HOST_SETTLED.store(true, std::sync::atomic::Ordering::Relaxed);

    let projector = req.projector_path.filter(|p| p.exists());
    let sees = projector.is_some();
    state.set_status(|s| s.vision = sees);

    let state_bg = Arc::clone(&state);
    let cache_dir = state.cache_dir.clone();
    let _ = seismic::threads::spawn("tsunami-loader", move || {
        // After the load or unload before it, and once the model before is gone completely.
        let _turn = state_bg.turn.lock().unwrap_or_else(|e| e.into_inner());
        let is_latest = || state_bg.asked.load(std::sync::atomic::Ordering::SeqCst) == number;
        if !is_latest() {
            return;
        }
        if !watch::let_go() {
            // The status says "stuck" until the model before is gone, and idle from then on.
            drop_model(&state_bg);
            return;
        }
        if cfg!(feature = "debug-api") && std::env::var("TSUNAMI_HEAP").is_ok_and(|v| v == "1") {
            // The model before is gone by here, so what is counted is what loads leave.
            if let Ok(mut held) = state_bg.loaded.write() {
                *held = None;
            }
            std::thread::sleep(std::time::Duration::from_secs(2));
            progress::log_line(format!("[heap] {}", watch::heap()));
        }
        let _ = std::fs::create_dir_all(&cache_dir);
        let records_before = count_calibration_records(&cache_dir);
        let model_for_history = model_id.clone();
        let loading = plans::Loading::begin();
        let began = std::time::Instant::now();
        let lap = |what: &str| progress::log_line(format!("[time] {what} at {:.1}s", began.elapsed().as_secs_f64()));
        let max_context = context_tokens.unwrap_or(32768);
        let request = plans::PlanRequest {
            model: model_path.clone(),
            draft: draft_path.clone(),
            method,
            projector: projector.clone(),
            at: (!auto).then(|| (max_context as u32, kv_codec.unwrap_or(KvCodec::AffineK8V4))),
            weight_cap_bytes,
        };
        let key = plans::PlanKey::of(&request, &cache_dir);

        // The one-time hardware measurements, taken against the smallest context so
        // planning has its prices; later loads of the model find them stored.
        let mut measured = progress::model_is_measured(&cache_dir, &model_path);
        let measure = || -> Result<bool, String> {
            let probe = resolve_engine(&model_path, draft_path.clone(), method, kv_codec, lookahead, Some(4096), &cache_dir, None, projector.as_deref())?;
            let state_m = Arc::clone(&state_bg);
            let did_measure = progress::settle_measurements(&probe.manifest, &mut |detail, frac| {
                state_m.phase("measure", |p| {
                    p.start(detail);
                    p.progress = frac;
                });
            })?;
            let after = count_calibration_records(&cache_dir);
            state_bg.phase("measure", |p| {
                if did_measure {
                    p.finish("done", format!("{} new measurements stored ({after} total)", after.saturating_sub(records_before)));
                } else {
                    p.finish("cached", format!("all {after} measurements already stored"));
                }
            });
            Ok(did_measure)
        };
        // The setting's plan, from the store or worked out now for it alone. A setting the
        // loader would refuse gives way to the automatic one, and one that needs more than
        // the app can have at this moment to a smaller plan already made.
        let mut from_store = false;
        let mut refused = false;
        let planned: Result<progress::LoadPlan, String> = (|| {
            let mut known = plans::stored(&cache_dir, &key);
            if !measured {
                if measure()? {
                    known = None;
                }
                lap("measured");
            }
            from_store = known.is_some();
            let find = |request: &plans::PlanRequest, known: Option<progress::LoadPlan>| match known {
                Some(plan) => Ok(plan),
                None => {
                    state_bg.phase("plan", |p| p.start("working out what fits this app's memory"));
                    plans::plan(&cache_dir, request, &plans::PlanKey::of(request, &cache_dir), plans::Behind::Nothing)
                }
            };
            let mut plan = match find(&request, known.take()) {
                Ok(plan) => plan,
                Err(err) if measured && (err.contains("prices are pending") || err.contains("not measured")) => {
                    // Standing prices are missing for the current device/volume key; settle once
                    // and retry planning so we never fall back to an uncapped load on iOS.
                    progress::log_line(format!("[measure] plan saw pending prices ({err}); settling measurements"));
                    measured = false;
                    let _ = measure()?;
                    lap("measured after pending prices");
                    from_store = false;
                    find(&request, None)?
                }
                Err(err) => return Err(err),
            };
            if !plan.fits && !auto {
                refused = true;
                let auto = plans::PlanRequest { at: None, weight_cap_bytes: None, ..request.clone() };
                progress::log_line(format!("[plan] {}; using the automatic setting", progress::describe_plan(&plan)));
                plan = find(&auto, plans::stored(&cache_dir, &plans::PlanKey::of(&auto, &cache_dir)))?;
            }
            let need = plan.required_bytes;
            let room = || match available_memory_bytes() { 0 => u64::MAX, bytes => bytes };
            // What a model just dropped held comes back within a moment.
            for _ in 0..20 {
                if !plan.fits || need <= room() { break }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            let room = room();
            if !plan.fits || need <= room {
                return Ok(plan);
            }
            let fewest = plan.clone().holding(plan.slots_under(None));
            let smaller = std::iter::once(fewest).chain(plans::smaller(&cache_dir, &key, need)).find(|p| p.required_bytes <= room);
            progress::log_line(format!(
                "[plan] {:.2} GB wanted, {:.2} GB there now: {}",
                need as f64 / 1e9, room as f64 / 1e9,
                smaller.as_ref().map_or("no smaller plan is stored".into(), |p| format!("using the stored plan of {:.2} GB", p.required_bytes as f64 / 1e9))
            ));
            Ok(smaller.unwrap_or(plan))
        })();
        state_bg.set_status(|s| s.setting_refused = refused);
        lap(if from_store { "stored plan found" } else { "planned" });
        let mut plan_failure: Option<String> = None;
        match &planned {
            Ok(plan) => {
                let summary = progress::describe_plan(plan);
                progress::log_line(format!("[plan] {summary}"));
                state_bg.phase("plan", |p| p.finish(if !plan.fits { "failed" } else if from_store { "cached" } else { "done" }, summary.clone()));
                if !plan.fits {
                    plan_failure = Some(format!("Not enough memory: {summary}."));
                }
                let plan = plan.clone();
                state_bg.set_status(|s| s.plan = Some(plan));
            }
            Err(err) => {
                // The assessment could not run (e.g. a measurement is still pending):
                // load at the requested context and let the engine's own planning decide.
                progress::log_line(format!("[plan] assessment unavailable, loading at {max_context}: {err}"));
                state_bg.phase("plan", |p| p.finish("failed", format!("assessment unavailable: {err}")));
            }
        }

        let mut on_neural_engine = false;
        let result: Result<LoadedModel, String> = if let Some(failure) = plan_failure.clone() {
            Err(failure)
        } else {
        let drafter = coreml_draft.as_deref().map(|folder| tsunami_ios::coreml_drafter::CoreMlDrafter::open(folder, &model_path)).transpose();
        let drafter = match drafter {
            Ok(drafter) => drafter,
            Err(err) => {
                progress::log_line(format!("[draft] Core ML drafter not used, drafting on the GPU: {err}"));
                None
            }
        };
        if drafter.is_some() {
            on_neural_engine = true;
            lap("Core ML drafter ready");
        }
        tsunami_ios::install_external_drafter(drafter.map(|d| std::sync::Arc::new(d) as _));
        let model_path = model_path.clone();
        let draft_path = draft_path.clone();
        let model_id = model_id.clone();
        let model_name = model_name.clone();
        // Load what `plan` says, or (none) the request as it came.
        let run = |method: ModelMethod, plan: Option<&progress::LoadPlan>, cap: Option<u64>| -> Result<LoadedModel, String> {
            let kv_codec = plan.and_then(|p| p.codec()).or(kv_codec);
            let mut context_tokens = plan.map(|p| p.context_tokens as usize).or(context_tokens);
            // Hold the expert bank to what the plan chose: on iOS it otherwise grows after
            // the load into the room each request's state needs, and the first finds none.
            // Even when planning was unavailable, never load uncapped on iOS — an uncapped
            // streamed MoE bank grows past 5 GB and triggers Jetsam proc-thrashing kills.
            let mut resolved_cap = cap.or(plan.map(|p| p.weights_bytes).filter(|&b| b > 0));
            #[cfg(target_os = "ios")]
            if resolved_cap.is_none() {
                let budget = match available_memory_bytes() {
                    0 => progress::memory_budget(&cache_dir),
                    bytes => bytes,
                };
                if budget > 2_500_000_000 {
                    // Leave >= 2.2 GB for KV cache, Metal runtime, WebKit artifacts, and iOS.
                    let safe_cap = budget.saturating_sub(2_200_000_000);
                    progress::log_line(format!(
                        "[load] fallback weight cap {:.2} GB (budget {:.2} GB)",
                        safe_cap as f64 / 1e9,
                        budget as f64 / 1e9
                    ));
                    resolved_cap = Some(safe_cap);
                }
                if plan.is_none() && budget > 0 && budget < 7_000_000_000 {
                    context_tokens = Some(context_tokens.unwrap_or(24_576).min(24_576));
                }
            }
            let weight_bound = resolved_cap.map(magnitude_executor::WeightBound::Cap);
            let resolved = resolve_engine(&model_path, draft_path.clone(), method, kv_codec, lookahead, context_tokens, &cache_dir, weight_bound, projector.as_deref())?;

            let served_method = resolved
                .manifest
                .model
                .served_method(&resolved.manifest.definition)
                .map(|m| m.name().to_owned())
                .unwrap_or_else(|_| "plain".to_owned());
            let ctx_limit = resolved.host.definition().decoder.context_limit;
            let codec = progress::codec_name(resolved.manifest.model.kv_codec);
            state_bg.set_status(|s| s.kv_codec = codec);
            progress::log_line(format!("[load] resolved: drafting={served_method} context={ctx_limit}"));

            lap("resolved");
            // The planned context's own load points (expert reads, CPU sites), if this is
            // the model's first load and planning at it asks for any not measured above.
            if !measured {
                let state_m = Arc::clone(&state_bg);
                progress::settle_measurements(&resolved.manifest, &mut |detail, frac| {
                    if frac.is_some() {
                        state_m.phase("measure", |p| {
                            p.start(detail);
                            p.progress = frac;
                        });
                    }
                })?;
                state_bg.phase("measure", |p| p.finish("done", "measurements stored"));
                lap("measured at this context");
            }

            // Phases 2–4 come from the engine: kernel preparation (only for
            // kernels without a stored tuning record), weights, finalize.
            state_bg.phase("tune", |p| {
                p.start(if tune_kernels { "checking stored kernel tuning" } else { "default kernels (tune later in Metal Lab)" })
            });
            let dummy_cmd = std::process::Command::new("/nonexistent-ios-worker");
            let state_prog = Arc::clone(&state_bg);
            let ready = start_in_process(resolved, dummy_cmd, move |update| {
                use magnitude_engine::worker::protocol::LoadProgress as LP;
                let frac = |done: u64, total: u64| if total > 0 { Some((done as f64 / total as f64).clamp(0.0, 1.0)) } else { None };
                if !matches!(update, LP::ImportingWeights { completed_bytes, total_bytes } if completed_bytes > 0 && completed_bytes < total_bytes)
                    && !matches!(update, LP::Compiling { .. } | LP::Tuning { .. })
                {
                    let step = format!("{update:?}");
                    progress::log_line(format!("[time] {} at {:.1}s", step.split([' ', '{']).next().unwrap_or(""), began.elapsed().as_secs_f64()));
                }
                match update {
                    LP::Preparing => state_prog.phase("tune", |p| p.start("opening the Metal device")),
                    LP::Compiling { completed, total } => state_prog.phase("tune", |p| {
                        p.start(format!("compiling kernels {completed}/{total}"));
                        p.progress = frac(completed as u64, total as u64).map(|f| f * 0.5);
                    }),
                    LP::Tuning { completed, total, measured_configurations, .. } => state_prog.phase("tune", |p| {
                        p.start(format!("tuning kernels {completed}/{total} · {measured_configurations} configs timed"));
                        p.progress = frac(completed as u64, total as u64).map(|f| 0.5 + f * 0.5);
                    }),
                    LP::Initializing => {
                        state_prog.phase("tune", |p| {
                            let state = if p.began.is_some() && p.progress.is_some() { "done" } else { "cached" };
                            let detail = if state == "done" {
                                "kernels tuned and stored"
                            } else if tune_kernels {
                                "kernel tuning already stored"
                            } else {
                                "using stored tuning where present, defaults elsewhere"
                            };
                            p.finish(state, detail);
                        });
                        state_prog.phase("weights", |p| p.start("building the execution graph"));
                    }
                    LP::ImportingWeights { completed_bytes, total_bytes } => state_prog.phase("weights", |p| {
                        let gb = |b: u64| b as f64 / 1_073_741_824.0;
                        p.start(format!("{:.2} / {:.2} GB", gb(completed_bytes), gb(total_bytes)));
                        p.progress = frac(completed_bytes, total_bytes);
                    }),
                    LP::Finalizing => {
                        state_prog.phase("weights", |p| p.finish("done", "weights resident"));
                        state_prog.phase("finalize", |p| p.start("allocating KV cache & prefix store"));
                    }
                }
            })
            .map_err(|e| e.to_string())?;

            // SAFETY: an atomic the engine defines.
            let untuned = tsunami_ios::telemetry::untuned_kernels();
            progress::mark_hardware_measured(&cache_dir);
            if tune_kernels {
                progress::invalidate_planning_caches();
            }
            state_bg.set_status(|s| s.untuned = Some(untuned));
            let (host, client, _info) = ready.into_parts();
            let single = SingleEngine::new(model_id.clone(), host, client.clone());
            Ok(LoadedModel {
                model_id: model_id.clone(),
                model_name: model_name.clone(),
                context_tokens: ctx_limit,
                drafting: served_method,
                single,
                client,
            })
        };
        let mut used = planned.ok();
        let mut first = run(method, used.as_ref(), None);
        // The plan's weight figure can fall short of what the target import commits (seen:
        // ~0.1 GB at 8K plain on Qwen4): where the plan left room, once more with the cap
        // raised by the shortfall and a margin, and keep that cap for later loads.
        let raised = |plan: &progress::LoadPlan, err: &str| -> Option<u64> {
            let raise = import_shortfall(err)? + (128 << 20);
            let spare = plan.budget_bytes.saturating_sub(plan.required_bytes + progress::margin() / 2);
            (plan.fits && plan.weights_bytes > 0 && raise <= spare).then(|| plan.weights_bytes + raise)
        };
        if let (Err(err), Some(plan)) = (&first, &used) {
            if let Some(cap) = raised(plan, err) {
                progress::log_line(format!("[load] the import needed more than the plan's weights; again with {:.2} GB", cap as f64 / 1e9));
                first = run(method, Some(plan), Some(cap));
                if first.is_ok() {
                    used = Some(progress::LoadPlan { weights_bytes: cap, ..plan.clone() });
                }
            }
        }
        // A stored plan that memory refuses is wrong for this phone now: one fresh plan.
        if first.as_ref().is_err_and(|e| from_store && (import_shortfall(e).is_some() || e.contains("memory") || e.contains("bytes are required"))) {
            progress::log_line("[plan] the stored plan did not fit; planning again");
            plans::forget(&cache_dir, &key);
            if let Ok(plan) = plans::plan(&cache_dir, &request, &key, plans::Behind::Nothing) {
                if plan.fits {
                    first = run(method, Some(&plan), None);
                    used = Some(plan);
                }
            }
        }
        if let (Ok(_), Some(plan)) = (&first, &mut used) {
            // An automatic plan leaves the precision to the engine: now it is known.
            if plan.codec().is_none() {
                if let Some(codec) = state_bg.status.read().ok().and_then(|s| s.kv_codec) {
                    plan.kv_codec = codec.into();
                }
            }
            let served = request.at.is_none_or(|(context, codec)| plan.context_tokens == context && plan.codec() == Some(codec));
            // A smaller plan used for lack of memory does not replace the setting's own.
            if served && plans::stored(&cache_dir, &key).is_none_or(|p| p.required_bytes <= plan.required_bytes) {
                plans::store(&cache_dir, &key, plan);
            }
            let plan = plan.clone();
            state_bg.set_status(|s| s.plan = Some(plan));
        }
        match first {
            // Qwen4's built-in MTP head (4 hyper-connection streams) does not yet build
            // on Metal in this engine; serve the model without drafting rather than not
            // at all.
            Err(err)
                if matches!(method, ModelMethod::Mtp | ModelMethod::Auto)
                    && (err.contains("head program") || err.contains("head class") || err.contains("HeadBinding")) =>
            {
                progress::log_line(format!(
                    "[load] the built-in MTP head failed to build ({}); loading without drafting",
                    progress::short_error(&err, 200)
                ));
                state_bg.set_status(|s| {
                    for phase in s.phases.iter_mut().filter(|p| ["tune", "weights", "finalize"].contains(&p.key.as_str())) {
                        *phase = progress::Phase { state: "pending".into(), detail: String::new(), progress: None, seconds: 0.0, steps: Vec::new(), began: None, ..phase.clone() };
                    }
                });
                // The drafting plan's cap counts the head's weights: plain decoding has
                // a plan of its own.
                let request = plans::PlanRequest { method: ModelMethod::Plain, draft: None, ..request.clone() };
                let key = plans::PlanKey::of(&request, &cache_dir);
                let plan = plans::stored(&cache_dir, &key)
                    .or_else(|| plans::plan(&cache_dir, &request, &key, plans::Behind::Nothing).ok())
                    .filter(|plan| plan.fits);
                run(ModelMethod::Plain, plan.as_ref(), None)
            }
            other => other,
        }
        };

        let total_seconds = state_bg
            .status
            .read()
            .ok()
            .and_then(|s| s.load_began.map(|b| b.elapsed().as_secs_f64()))
            .unwrap_or(0.0);
        // The loaded model holds it from here, and lets go of it when it goes.
        tsunami_ios::install_external_drafter(None);
        if let Err(err) = &result {
            progress::log_line(format!("[load] full error: {err}"));
        }
        let outcome = match &result {
            Ok(_) => "ready".to_owned(),
            Err(err) => progress::short_error(&humanize_load_error(err), 400),
        };
        // Unloaded meanwhile, or another model asked for: this one goes again.
        if !is_latest() {
            progress::log_line("[load] no longer wanted: given up");
            drop(result);
            watch::let_go();
            return;
        }
        match result {
            Ok(loaded) => {
                let ctx = loaded.context_tokens;
                // What really drafts: a Core ML drafter that did not open leaves the GPU's.
                let drafting = if on_neural_engine && loaded.drafting != "plain" { "coreml".to_owned() } else { loaded.drafting.clone() };
                progress::log_line(format!("[load] ready: {} ctx={ctx} drafting={drafting} in {total_seconds:.1}s", loaded.model_id));
                // Under the lock an unload takes too, so that it finds this model or stops it.
                let Ok(mut held) = state_bg.loaded.write() else { return };
                if !is_latest() {
                    drop(held);
                    drop(loaded);
                    watch::let_go();
                    return;
                }
                *held = Some(Arc::new(loaded));
                state_bg.set_status(|s| {
                    for phase in &mut s.phases {
                        if phase.state == "running" {
                            phase.finish("done", phase.detail.clone());
                        } else if phase.state == "pending" {
                            phase.finish("cached", "nothing to do");
                        }
                    }
                    s.state = "ready".into();
                    s.stage = Some("Ready".into());
                    s.progress = Some(1.0);
                    s.context_tokens = Some(ctx);
                    s.drafting = Some(drafting);
                    s.error = None;
                    s.load_seconds = Some(total_seconds);
                });
            }
            Err(_) => {
                progress::log_line(format!("[load] failed: {outcome}"));
                state_bg.set_status(|s| {
                    for phase in &mut s.phases {
                        if phase.state == "running" {
                            phase.finish("failed", outcome.clone());
                        }
                    }
                    s.state = "error".into();
                    s.stage = None;
                    s.progress = None;
                    s.error = Some(outcome.clone());
                    s.load_seconds = Some(total_seconds);
                });
            }
        }
        let phases = state_bg.status.read().map(|s| s.phases.clone()).unwrap_or_default();
        progress::append_history(
            &cache_dir,
            progress::LoadRecord {
                model_id: model_for_history,
                method: method_name,
                unix: progress::unix_now(),
                outcome,
                total_seconds,
                phases,
                records_before,
                records_after: count_calibration_records(&cache_dir),
            },
        );
        drop(loading);
        // Once per setting: a smaller plan for the day there is less memory, worked out
        // after the first replies have had the phone to themselves.
        let plan = state_bg.status.read().ok().filter(|s| s.state == "ready").and_then(|s| s.plan.clone());
        if let Some(plan) = plan {
            std::thread::sleep(std::time::Duration::from_secs(45));
            let _quiet = Quiet::begin();
            let request = plans::PlanRequest { at: request.at, ..request };
            plans::prepare_smaller(&cache_dir, &request, &key, &plan);
        }
    });

    (StatusCode::ACCEPTED, Json(json!({ "status": "loading" }))).into_response()
}

/// The engine configuration a load of `model` resolves to at `context_tokens`.
#[allow(clippy::too_many_arguments)]
fn resolve_engine(
    model: &Path,
    draft: Option<PathBuf>,
    method: ModelMethod,
    kv_codec: Option<KvCodec>,
    lookahead: bool,
    context_tokens: Option<usize>,
    cache_dir: &Path,
    weight_bound: Option<magnitude_executor::WeightBound>,
    projector: Option<&Path>,
) -> Result<magnitude_engine::composition::ResolvedEngineConfiguration, String> {
    let mut resolved = EngineConfiguration {
        package: PackageOptions {
            target_shards: progress::shards(model),
            projector: projector.map_or(ProjectorSelection::Disabled, |p| ProjectorSelection::Explicit(p.to_path_buf())),
            draft,
        },
        model: ModelPolicy {
            draft_policy: None,
            method,
            mtp_proposals: None,
            kv_codec,
            lookahead,
            exported_logits_rows: 0,
            numerical_profile: None,
            weight_bound,
            record_routes: false,
        },
        context_tokens,
        service: standard_service_limits(),
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: Some(cache_dir.to_path_buf()),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .map_err(|e| e.to_string())?;
    resolved.manifest.tuning = TuningSettings::STANDARD;
    Ok(resolved)
}

/// Turn engine load errors into something a person can act on.
fn humanize_load_error(err: &str) -> String {
    // "execution planning in host-ram: 4866267607 bytes are required but 4679269024 are available"
    if let Some(rest) = err.split("host-ram: ").nth(1) {
        let nums: Vec<f64> = rest
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|s| s.parse::<f64>().ok())
            .collect();
        if let [need, have, ..] = nums.as_slice() {
            let gb = |b: f64| b / 1_073_741_824.0;
            return format!(
                "Not enough memory: this load needs {:.2} GB but this app may use {:.2} GB (iOS's per-app limit, \
                 less a safety margin; closing other apps does not raise it). Use a smaller context, \
                 the built-in MTP head instead of a separate drafter, or a smaller quant. ({err})",
                gb(*need),
                gb(*have)
            );
        }
    }
    err.to_owned()
}

#[derive(Deserialize)]
struct PlanRequest {
    #[serde(default)]
    model_path: String,
    /// For `choices`: a model that may not be on the phone, in place of `model_path`.
    source: Option<ModelSource>,
    draft_path: Option<String>,
    method: Option<String>,
    /// Drafters to plan side by side: any of none, mtp, dflash2.
    drafters: Option<Vec<String>>,
    context_tokens: Option<u32>,
    kv_codec: Option<String>,
    /// For `choices`: only these KV precisions (default: all).
    kv_codecs: Option<Vec<String>>,
    /// For `plan`: the weights the setting may hold.
    weight_cap_bytes: Option<u64>,
    /// For `plan`: nobody waits for it.
    #[serde(default)]
    background: bool,
}

/// What the profile page works every setting out from: the model's stored plans, the
/// contexts it offers, and the memory they are judged by. Reads only what is stored.
async fn api_table(State(state): State<Arc<AppState>>, Json(req): Json<ModelSource>) -> Response {
    let source = match state.open_source(req).await {
        Ok(source) => source,
        Err(err) => return (StatusCode::BAD_GATEWAY, Json(json!({ "error": err }))).into_response(),
    };
    let cache_dir = state.cache_dir.clone();
    let table = tokio::task::spawn_blocking(move || {
        let request = plans::PlanRequest {
            model: source.model.clone(),
            draft: None,
            method: ModelMethod::Plain,
            projector: None,
            at: None,
            weight_cap_bytes: None,
        };
        let key = plans::PlanKey::of(&request, &cache_dir);
        let (stored, automatic) = plans::of_model(&cache_dir, &key);
        let cell = |plan: &progress::LoadPlan| {
            let option = plan.option().cloned().unwrap_or_default();
            json!({
                "context_tokens": plan.context_tokens,
                "kv_codec": plan.kv_codec,
                "fits": plan.fits,
                "required_bytes": plan.required_bytes,
                "context_bytes": plan.context_bytes,
                "weights_bytes": plan.weights_bytes,
                "fixed_bytes": option.fixed_bytes,
                "slot_bytes": option.slot_bytes,
                "weights_outside_bank_bytes": option.weights_outside_bank_bytes,
                "floor_slots": option.floor_slots,
                "experts_per_layer": option.experts_per_layer,
                "decode_tokens_per_second": plan.decode_tokens_per_second,
                "decode_curve": option.decode_curve,
            })
        };
        let limit = progress::model_context_limit(&source.model).unwrap_or(progress::AUTO_CONTEXT);
        let mut contexts = progress::offered_contexts(limit);
        contexts.extend(stored.iter().map(|p| p.context_tokens));
        contexts.sort_unstable();
        contexts.dedup();
        json!({
            "contexts": contexts,
            "budget_bytes": progress::memory_budget(&cache_dir),
            "margin_bytes": progress::margin(),
            "plans": stored.iter().map(cell).collect::<Vec<_>>(),
            "automatic": automatic.iter().map(cell).collect::<Vec<_>>(),
        })
    })
    .await;
    match table {
        Ok(table) => Json(table).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": err.to_string() }))).into_response(),
    }
}

/// The checked plan of exactly one setting, from the store or worked out now and stored:
/// what a profile with it will load with, and whether it fits (`fits`).
async fn api_plan(State(state): State<Arc<AppState>>, Json(req): Json<PlanRequest>) -> Response {
    let method = match req.method.as_deref() {
        Some("mtp") => ModelMethod::Mtp,
        Some("dflash2") => ModelMethod::DFlash2,
        Some("auto") => ModelMethod::Auto,
        _ => ModelMethod::Plain,
    };
    let codec = match req.kv_codec.as_deref().map(str::parse::<KvCodec>) {
        None => KvCodec::AffineK8V4,
        Some(Ok(codec)) => codec,
        Some(Err(err)) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response(),
    };
    let cache_dir = state.cache_dir.clone();
    let source = req.source.clone().unwrap_or(ModelSource {
        path: Some(PathBuf::from(&req.model_path)),
        repository: None,
        revision: None,
        files: Vec::new(),
    });
    let source = match state.open_source(source).await {
        Ok(source) => source,
        Err(err) => return (StatusCode::BAD_GATEWAY, Json(json!({ "error": err }))).into_response(),
    };
    let model = source.model.clone();
    let limit = progress::model_context_limit(&model).unwrap_or(u32::MAX);
    let request = plans::PlanRequest {
        draft: match method {
            ModelMethod::Mtp | ModelMethod::Plain => None,
            _ => req.draft_path.map(PathBuf::from).filter(|p| p.exists()),
        },
        model,
        method,
        projector: None,
        at: req.context_tokens.map(|context| (context.min(limit), codec)),
        weight_cap_bytes: req.weight_cap_bytes,
    };
    let behind = if req.background { plans::Behind::Everything } else { plans::Behind::Work };
    let cancel_on_drop = plans::CancelOnDrop::new();
    let token = if req.background {
        plans::CancelToken::background(cancel_on_drop.flag())
    } else {
        let seq = state.foreground_plan_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        plans::CancelToken::foreground(cancel_on_drop.flag(), Arc::clone(&state.foreground_plan_gen), seq)
    };

    // Fast path: if this exact plan is already stored on disk, return immediately without
    // waiting on any foreground lock or waking up a heavy planner pass.
    let key = plans::PlanKey::of(&request, &cache_dir);
    if let Some(hit) = plans::stored(&cache_dir, &key) {
        return Json(hit).into_response();
    }

    let _fg_lock = if req.background {
        None
    } else {
        let guard = state.foreground_plan_lock.lock().await;
        if token.is_cancelled() {
            return (
                StatusCode::from_u16(499).unwrap_or(StatusCode::REQUEST_TIMEOUT),
                Json(json!({ "error": plans::CANCELLED_ERR })),
            )
                .into_response();
        }
        Some(guard)
    };
    let is_background = req.background;
    let planned = tokio::task::spawn_blocking(move || {
        let _source = source;
        let _cancel = plans::CancelScope::enter(token);
        let _fg = (!is_background).then(plans::ForegroundPlan::begin);
        let _qos = if is_background { ThreadQos::utility() } else { ThreadQos::user_initiated() };
        plans::stored(&cache_dir, &key).map_or_else(|| plans::plan(&cache_dir, &request, &key, behind), Ok)
    })
    .await;
    drop(cancel_on_drop);
    match planned {
        Ok(Ok(plan)) => Json(plan).into_response(),
        Ok(Err(err)) if plans::is_cancelled_err(&err) => (
            StatusCode::from_u16(499).unwrap_or(StatusCode::REQUEST_TIMEOUT),
            Json(json!({ "error": err })),
        )
            .into_response(),
        Ok(Err(err)) => (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "error": err }))).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": err.to_string() }))).into_response(),
    }
}

/// Plans are worked out on the CPU alone, each from its own header.
const PLANS_AT_ONCE: u32 = 3;

/// Three ready-made settings (most context, balanced, fastest) from Magnitude's
/// plan at 8-bit and 4-bit KV, without loading the model.
async fn api_plan_choices(State(state): State<Arc<AppState>>, Json(req): Json<PlanRequest>) -> Response {
    let method = match req.method.as_deref() {
        Some("mtp") => ModelMethod::Mtp,
        Some("plain") => ModelMethod::Plain,
        Some("dflash2") => ModelMethod::DFlash2,
        _ => ModelMethod::Auto,
    };
    let cache_dir = state.cache_dir.clone();
    let _all = state.estimating.acquire_many(PLANS_AT_ONCE).await;
    let source = req.source.clone().unwrap_or(ModelSource {
        path: Some(PathBuf::from(&req.model_path)),
        repository: None,
        revision: None,
        files: Vec::new(),
    });
    let source = match state.open_source(source).await {
        Ok(source) => source,
        Err(err) => return (StatusCode::BAD_GATEWAY, Json(json!({ "error": err }))).into_response(),
    };
    let draft = match method {
        ModelMethod::Mtp | ModelMethod::Plain => None,
        _ => req.draft_path.map(PathBuf::from).filter(|p| p.exists()),
    };
    let drafters: Vec<(ModelMethod, Option<PathBuf>, &'static str)> = req
        .drafters
        .clone()
        .unwrap_or_default()
        .iter()
        .filter_map(|d| match d.as_str() {
            "none" => Some((ModelMethod::Plain, None, "none")),
            "mtp" => Some((ModelMethod::Mtp, None, "mtp")),
            "dflash2" => draft.clone().map(|path| (ModelMethod::DFlash2, Some(path), "dflash2")),
            _ => None,
        })
        .collect();
    let only = req.kv_codecs.clone();
    let planned = tokio::task::spawn_blocking(move || {
        let _quiet = Quiet::begin();
        let source = source;
        let model = source.model.clone();
        let (choices, options) = if drafters.is_empty() {
            progress::plan_choices(&cache_dir, &model, draft.as_deref(), method, only.as_deref())?
        } else {
            progress::plan_choices_across(&cache_dir, &model, &drafters, only.as_deref())?
        };
        // Magnitude's prefill estimate at the recommended setting; the app scales its
        // expert part as the expert count changes.
        let prefill = choices
            .iter()
            .find(|c| c.key == "balanced")
            .or(choices.first())
            .and_then(|c| {
                let codec = c.kv_codec.parse::<KvCodec>().ok();
                let resolved = resolve_engine(&model, draft.clone(), method, codec, true, Some(c.context_tokens as usize), &cache_dir, None, None).ok()?;
                match progress::prefill_estimate(&resolved.manifest) {
                    Ok(estimate) => Some(estimate),
                    Err(err) => {
                        progress::log_line(format!("[plan] prefill estimate unavailable: {err}"));
                        None
                    }
                }
            });
        Ok::<_, String>((choices, options, prefill))
    })
    .await;
    match planned {
        Ok(Ok((choices, options, prefill))) => {
            Json(json!({ "choices": choices, "options": options, "prefill": prefill })).into_response()
        }
        Ok(Err(err)) => (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "error": progress::short_error(&err, 300) }))).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": err.to_string() }))).into_response(),
    }
}

#[derive(Deserialize)]
struct RemotePlanRequest {
    /// A direct GGUF link, e.g. https://huggingface.co/<org>/<repo>/resolve/main/<file>.gguf
    url: String,
    method: Option<String>,
}

/// Plan a GGUF that is not on the phone: fetch its header with byte-range
/// requests, place it at the start of a sparse file of the model's full size
/// (the rest reads as zeros and takes no storage), and run Magnitude's plan on
/// that file. Magnitude's planner reads only the header.
async fn api_plan_remote(State(state): State<Arc<AppState>>, Json(req): Json<RemotePlanRequest>) -> Response {
    let fail = |status: StatusCode, msg: String| (status, Json(json!({ "error": msg }))).into_response();
    let name: String = req
        .url
        .split('?')
        .next()
        .and_then(|u| u.rsplit('/').next())
        .unwrap_or("remote.gguf")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let dir = state.cache_dir.join("remote-headers");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(&name);
    let mut total: Option<u64> = None;
    let mut header: Option<Vec<u8>> = None;
    for limit in [8u64 << 20, 32 << 20, 128 << 20] {
        let response = match state
            .http_client
            .get(&req.url)
            .header(reqwest::header::RANGE, format!("bytes=0-{}", limit - 1))
            .send()
            .await
        {
            Ok(r) => r,
            Err(err) => return fail(StatusCode::BAD_GATEWAY, format!("fetching the header: {err}")),
        };
        if !response.status().is_success() {
            return fail(StatusCode::BAD_GATEWAY, format!("fetching the header: HTTP {}", response.status()));
        }
        if total.is_none() {
            total = response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.rsplit('/').next())
                .and_then(|v| v.parse::<u64>().ok());
        }
        let bytes = match response.bytes().await {
            Ok(b) => b.to_vec(),
            Err(err) => return fail(StatusCode::BAD_GATEWAY, format!("reading the header: {err}")),
        };
        let short = (bytes.len() as u64) < limit;
        if magnitude_artifacts::gguf::read_header(bytes.clone()).is_ok() {
            header = Some(bytes);
            break;
        }
        if short {
            break;
        }
    }
    let Some(header) = header else {
        return fail(StatusCode::UNPROCESSABLE_ENTITY, "could not read a complete GGUF header in the first 128 MB".into());
    };
    let total = total.unwrap_or(header.len() as u64);
    let written = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(&path)?;
        file.write_all(&header)?;
        file.set_len(total)?;
        Ok(())
    })();
    if let Err(err) = written {
        return fail(StatusCode::INTERNAL_SERVER_ERROR, format!("writing the sparse header file: {err}"));
    }
    progress::log_line(format!(
        "[plan] remote header for {name}: {:.1} MB of a {:.2} GB file",
        header.len() as f64 / 1e6,
        total as f64 / 1e9
    ));
    let method = match req.method.as_deref() {
        Some("mtp") => ModelMethod::Mtp,
        Some("auto") => ModelMethod::Auto,
        _ => ModelMethod::Plain,
    };
    let cache_dir = state.cache_dir.clone();
    let planned = tokio::task::spawn_blocking(move || progress::plan_choices(&cache_dir, &path, None, method, None)).await;
    match planned {
        Ok(Ok((choices, options))) => Json(json!({
            "choices": choices,
            "options": options,
            "file": name,
            "size_bytes": total,
            "header_bytes": header.len(),
        }))
        .into_response(),
        Ok(Err(err)) => fail(StatusCode::UNPROCESSABLE_ENTITY, progress::short_error(&err, 300)),
        Err(err) => fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

/// A model to plan: a file on the phone, or a GGUF on Hugging Face at an immutable
/// commit (its file, or its splits in order).
#[derive(Deserialize, Clone)]
struct ModelSource {
    path: Option<PathBuf>,
    repository: Option<String>,
    revision: Option<String>,
    #[serde(default)]
    files: Vec<PathBuf>,
}

#[derive(Deserialize)]
struct EstimateRequest {
    #[serde(flatten)]
    source: ModelSource,
    /// Someone waits for it: the quant on the profile page's controls.
    #[serde(default)]
    urgent: bool,
}

/// A model's headers where the planner can read them. A remote one's are sparse files of
/// the model's full size, deleted when this is dropped.
struct Planned {
    model: PathBuf,
    _preview: Option<magnitude_service_models::PreparedPreview>,
}

impl AppState {
    async fn open_source(&self, source: ModelSource) -> Result<Planned, String> {
        if let Some(path) = source.path {
            return Ok(Planned { model: path, _preview: None });
        }
        let (Some(repository), Some(revision)) = (source.repository, source.revision) else {
            return Err("a path, or a repository, revision and files, are required".into());
        };
        let store = self
            .previews
            .get_or_try_init(|| async {
                let root = self.cache_dir.join("hugging-face");
                let mut config = InventoryConfig::with_roots(root.join("store"), root.join("cache"))?;
                // A preview is a sparse file as long as its model, so eviction counts it as
                // gigabytes and deletes it while it is being planned. Nothing is evicted;
                // the folder is cleared when the app starts instead.
                config.header_cache_capacity = u64::MAX;
                // This store only reads headers; the app downloads models itself.
                ManagedModelStore::open(config, Arc::new(|_| Ok::<u64, std::convert::Infallible>(0))).await
            })
            .await
            .map_err(|err| err.to_string())?;
        let source = ModelPreviewSource { repository, revision, shards: source.files, additional_components: Vec::new() };
        let preview = store.prepare_preview(&source).await.map_err(|err| err.to_string())?;
        let model = preview.model.components.first().ok_or("the preview holds no model file")?.path.clone();
        Ok(Planned { model, _preview: Some(preview) })
    }
}

#[derive(Serialize, Default)]
struct Estimate {
    fits: bool,
    context_tokens: u32,
    decode_tokens_per_second: Option<f64>,
    /// Experts are read from the SSD as it answers, rather than all held in memory.
    streamed: bool,
    /// Why the engine cannot run this model at all.
    unsupported: Option<String>,
}

/// Read a model's header from Hugging Face ahead of its estimate, which then finds it here.
async fn api_header(State(state): State<Arc<AppState>>, Json(req): Json<ModelSource>) -> Response {
    let name = req.files.first().map(|f| f.display().to_string()).unwrap_or_default();
    let began = std::time::Instant::now();
    let opened = state.open_source(req).await;
    progress::log_line(format!("[header] {name}: {:.1}s{}", began.elapsed().as_secs_f64(), opened.as_ref().err().map_or(String::new(), |e| format!(", {e}"))));
    match opened {
        Ok(_) => Json(json!({ "ready": true })).into_response(),
        Err(err) => (StatusCode::BAD_GATEWAY, Json(json!({ "error": err }))).into_response(),
    }
}

/// The decode speed Magnitude predicts for a model on this phone at the setting an
/// `auto` load picks, from its header alone: nothing is downloaded or loaded. On a phone
/// with no measurements yet, the machine's are taken first, unless a model is in use.
async fn api_estimate(State(state): State<Arc<AppState>>, Json(req): Json<EstimateRequest>) -> Response {
    let fail = |status: StatusCode, msg: String| (status, Json(json!({ "error": msg }))).into_response();
    let EstimateRequest { source: req, urgent } = req;
    let began = std::time::Instant::now();
    let name = req.path.iter().chain(&req.files).next().map(|f| f.display().to_string()).unwrap_or_default();
    let source = match state.open_source(req).await {
        Ok(source) => source,
        Err(err) => return fail(StatusCode::BAD_GATEWAY, err),
    };
    let header_seconds = began.elapsed().as_secs_f64();
    let _permit = state.estimating.acquire().await;
    let cache_dir = state.cache_dir.clone();
    let in_use = state.status.read().is_ok_and(|s| s.state == "loading" || s.state == "ready");
    let planned = tokio::task::spawn_blocking(move || {
        // Below the interface and a reply, unless someone looks at a page that waits for it.
        let _qos = if urgent { ThreadQos::user_initiated() } else { ThreadQos::utility() };
        let behind = if urgent { plans::Behind::Work } else { plans::Behind::Everything };
        let model = &source.model;
        // The plan an automatic load of this model will use: kept for it.
        let request = plans::PlanRequest {
            model: model.clone(),
            draft: None,
            method: ModelMethod::Plain,
            projector: None,
            at: None,
            weight_cap_bytes: None,
        };
        let key = plans::PlanKey::of(&request, &cache_dir);
        let plan = || {
            // Begun here, not while waiting for a measurement: the plans that one waits for
            // stand aside for this.
            let _fg = urgent.then(plans::ForegroundPlan::begin);
            plans::stored(&cache_dir, &key).map_or_else(|| plans::plan(&cache_dir, &request, &key, behind), Ok)
        };
        let unmeasured = |plan: &progress::LoadPlan| plan.fits && plan.decode_tokens_per_second.is_none() && !in_use;
        let mut chosen = progress::beside_plans(plan)?;
        if unmeasured(&chosen) {
            let resolved = resolve_engine(model, None, ModelMethod::Plain, None, true, Some(4096), &cache_dir, None, None)?;
            progress::settle_machine(&resolved.manifest)?;
            chosen = progress::beside_plans(plan)?;
        }
        Ok::<_, String>(chosen)
    })
    .await;
    progress::log_line(format!(
        "[estimate] {name}: header {header_seconds:.1}s, plan {:.1}s",
        began.elapsed().as_secs_f64() - header_seconds
    ));
    match planned {
        Ok(Ok(plan)) => Json(Estimate {
            fits: plan.fits,
            context_tokens: plan.context_tokens,
            decode_tokens_per_second: plan.decode_tokens_per_second,
            streamed: plan.streamed,
            unsupported: None,
        })
        .into_response(),
        Ok(Err(err)) if err.contains("cannot run this model") => {
            Json(Estimate { unsupported: Some(progress::short_error(&err, 200)), ..Estimate::default() }).into_response()
        }
        Ok(Err(err)) => fail(StatusCode::UNPROCESSABLE_ENTITY, progress::short_error(&err, 300)),
        Err(err) => fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
}

/// Runs the rest of its scope at a chosen Apple QoS class on a pool thread, then returns
/// the thread to the default (`QOS_CLASS_DEFAULT`) for the pool's next job.
struct ThreadQos;

impl ThreadQos {
    /// Efficiency-core utility priority (`QOS_CLASS_UTILITY`) for background work.
    fn utility() -> Self {
        #[cfg(target_vendor = "apple")]
        unsafe {
            pthread_set_qos_class_self_np(0x11, 0);
        }
        Self
    }

    /// Performance-core priority (`QOS_CLASS_USER_INITIATED`) for interactive Profile planning.
    fn user_initiated() -> Self {
        #[cfg(target_vendor = "apple")]
        unsafe {
            pthread_set_qos_class_self_np(0x19, 0);
        }
        Self
    }
}

impl Drop for ThreadQos {
    fn drop(&mut self) {
        #[cfg(target_vendor = "apple")]
        unsafe {
            pthread_set_qos_class_self_np(0x15, 0);
        }
    }
}

/// Runs the rest of its scope at utility priority on a pool thread, then returns the
/// thread to the default for the pool's next job.
struct Quiet(#[allow(dead_code)] ThreadQos);

impl Quiet {
    fn begin() -> Self {
        Self(ThreadQos::utility())
    }
}

/// Marks the model as answering until a request's last byte is sent, so planning waits.
async fn answering(request: axum::extract::Request, next: axum::middleware::Next) -> Response {
    use futures_util::StreamExt;
    if request.method() != axum::http::Method::POST {
        return next.run(request).await;
    }
    let held = plans::Answering::begin();
    next.run(request).await.map(|body| {
        axum::body::Body::from_stream(body.into_data_stream().map(move |chunk| {
            let _ = &held;
            chunk
        }))
    })
}

/// The measurements' progress, or whether they are all there when none is running.
async fn api_hardware(State(state): State<Arc<AppState>>) -> Json<progress::Hardware> {
    let mut hardware = progress::hardware();
    if hardware.state == "idle" {
        let cache = state.cache_dir.clone();
        if tokio::task::spawn_blocking(move || progress::hardware_is_measured(&cache)).await.unwrap_or(false) {
            hardware.state = "done".into();
            hardware.progress = 1.0;
        }
    }
    Json(hardware)
}

/// Start the machine's own measurements: they need no model, only the GPU to themselves.
async fn api_measure_hardware(State(state): State<Arc<AppState>>) -> Response {
    if state.status.read().is_ok_and(|s| s.state == "loading" || s.state == "ready") {
        return (StatusCode::CONFLICT, Json(json!({ "error": "a model is in use" }))).into_response();
    }
    progress::measure_hardware(state.cache_dir.clone());
    Json(progress::hardware()).into_response()
}

/// The `general.architecture` values this engine serves, so search shows only those.
async fn api_architectures() -> Json<serde_json::Value> {
    let known = magnitude_engine::families::architectures();
    let served: Vec<&str> = known
        .targets
        .into_iter()
        .filter(|a| !known.withheld.iter().any(|(w, _)| w == a))
        .collect();
    Json(json!({ "architectures": served, "planner": plans::PLANNER }))
}

async fn api_calibration_summary(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(progress::cache_summary(&state.cache_dir))
}

async fn api_health(State(state): State<Arc<AppState>>) -> Response {
    let loaded = state.loaded.read().ok().and_then(|g| g.clone());
    match loaded {
        Some(m) => match m.client.check() {
            Ok(()) => Json(json!({
                "ready": true,
                "model": m.model_id,
                "context_tokens": m.context_tokens,
                "drafting": m.drafting,
            }))
            .into_response(),
            Err(err) => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "ready": false, "error": err.to_string() })),
            )
                .into_response(),
        },
        None => Json(json!({ "ready": false, "state": "idle" })).into_response(),
    }
}

async fn api_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let loaded = state.loaded.read().ok().and_then(|g| g.clone());
    let data = match loaded {
        Some(m) => vec![json!({
            "id": m.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "tsunami",
        })],
        None => vec![],
    };
    Json(json!({ "object": "list", "data": data }))
}

async fn api_memory(State(state): State<Arc<AppState>>) -> Response {
    let loaded = state.loaded.read().ok().and_then(|g| g.clone());
    match loaded {
        Some(m) => match m.client.observe().await {
            Ok(obs) => Json(json!({
                "observation": obs,
                "available_memory_bytes": available_memory_bytes(),
            }))
            .into_response(),
            Err(err) => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "error": err.to_string() })),
            )
                .into_response(),
        },
        None => Json(json!({ "available_memory_bytes": available_memory_bytes() })).into_response(),
    }
}

#[derive(Deserialize)]
struct WebSearchRequest {
    query: String,
    max_results: Option<usize>,
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    let mut in_script = false;
    let mut in_style = false;
    let lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let lbytes = lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !in_tag && bytes[i] == b'<' {
            if lbytes[i..].starts_with(b"<script") {
                in_script = true;
            } else if lbytes[i..].starts_with(b"</script") {
                in_script = false;
            } else if lbytes[i..].starts_with(b"<style") {
                in_style = true;
            } else if lbytes[i..].starts_with(b"</style") {
                in_style = false;
            }
            in_tag = true;
            i += 1;
            continue;
        }
        if in_tag {
            if bytes[i] == b'>' {
                in_tag = false;
                out.push(' ');
            }
            i += 1;
            continue;
        }
        if !in_script && !in_style {
            let ch = input[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        } else {
            i += 1;
        }
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn url_encode_query(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => {
                out.push_str(&format!("%{b:02X}"));
            }
        }
    }
    out
}

async fn api_web_search(
    State(state): State<Arc<AppState>>,
    Json(req): Json<WebSearchRequest>,
) -> Response {
    let limit = req.max_results.unwrap_or(5).clamp(1, 10);
    let url = format!(
        "https://html.duckduckgo.com/html/?q={}",
        url_encode_query(&req.query)
    );
    let resp = match state
        .http_client
        .get(&url)
        .header(header::USER_AGENT, "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)")
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            return (StatusCode::BAD_GATEWAY, format!("Search request failed: {err}")).into_response();
        }
    };
    let html = match resp.text().await {
        Ok(t) => t,
        Err(err) => {
            return (StatusCode::BAD_GATEWAY, format!("Failed reading search response: {err}")).into_response();
        }
    };

    // Parse DuckDuckGo HTML results (result__a + result__snippet)
    let mut results = Vec::new();
    for chunk in html.split("class=\"result__a\"").skip(1) {
        if results.len() >= limit {
            break;
        }
        let href = chunk
            .split("href=\"")
            .nth(1)
            .and_then(|s| s.split('"').next())
            .unwrap_or("")
            .to_owned();
        let title_raw = chunk
            .split('>')
            .nth(1)
            .and_then(|s| s.split("</a>").next())
            .unwrap_or("");
        let snippet_raw = chunk
            .split("class=\"result__snippet\"")
            .nth(1)
            .and_then(|s| s.split('>').nth(1))
            .and_then(|s| s.split("</").next())
            .unwrap_or("");
        let title = strip_html_tags(title_raw);
        let snippet = strip_html_tags(snippet_raw);
        if !title.is_empty() {
            results.push(format!("{}. {}\n   URL: {}\n   {}", results.len() + 1, title, href, snippet));
        }
    }

    if results.is_empty() {
        return (StatusCode::OK, "No search results found.".to_owned()).into_response();
    }
    (StatusCode::OK, results.join("\n\n")).into_response()
}

/// The port the server answers on: 18421, or another where that one is taken, and 0 while it
/// has none.
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_port() -> u16 {
    listening::port()
}

/// Listen anew, as a suspended app's listening socket is gone and nothing says so. The model
/// stays loaded. `tsunami_port` is 0 until it is done.
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_listen_again() {
    listening::again();
}

static STARTED: OnceLock<()> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn tsunami_available_memory_bytes() -> u64 {
    available_memory_bytes()
}

/// The word every request must carry, made anew at each launch and kept in memory: any app
/// on the phone can reach 127.0.0.1. Development builds take one from TSUNAMI_TOKEN.
fn token() -> &'static CStr {
    static TOKEN: OnceLock<std::ffi::CString> = OnceLock::new();
    TOKEN.get_or_init(|| {
        if cfg!(feature = "debug-api") {
            if let Some(token) = std::env::var("TSUNAMI_TOKEN").ok().filter(|t| !t.is_empty()).and_then(|t| std::ffi::CString::new(t).ok()) {
                return token;
            }
        }
        unsafe extern "C" {
            fn arc4random_buf(into: *mut std::ffi::c_void, bytes: usize);
        }
        let mut random = [0u8; 32];
        // SAFETY: it fills exactly the bytes it is given.
        unsafe { arc4random_buf(random.as_mut_ptr().cast(), random.len()) };
        std::ffi::CString::new(random.iter().map(|b| format!("{b:02x}")).collect::<String>()).unwrap_or_default()
    })
}

/// This launch's word, for the app's own requests (`X-Tsunami`).
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_token() -> *const c_char {
    token().as_ptr()
}

/// Refuses what does not come from the app: a request without this launch's word, and any
/// a web page sent.
async fn only_the_app(request: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let headers = request.headers();
    let known = headers.get("x-tsunami").is_some_and(|given| {
        let (given, word) = (given.as_bytes(), token().to_bytes());
        // As long for every wrong word of the right length.
        given.len() == word.len() && given.iter().zip(word).fold(0, |wrong, (a, b)| wrong | (a ^ b)) == 0
    });
    if !known || headers.contains_key(header::ORIGIN) {
        return StatusCode::FORBIDDEN.into_response();
    }
    next.run(request).await
}

#[unsafe(no_mangle)]
pub extern "C" fn tsunami_start_server(
    port: u16,
    cache_dir: *const c_char,
) -> i32 {
    if STARTED.set(()).is_err() {
        return 0; // Already started
    }
    let cache_dir = if cache_dir.is_null() {
        PathBuf::new()
    } else {
        unsafe { CStr::from_ptr(cache_dir) }
            .to_string_lossy()
            .into_owned()
            .into()
    };

    progress::init_tracing();
    let _ = std::fs::remove_dir_all(cache_dir.join("hugging-face"));
    // Where every model's plans were together.
    let _ = std::fs::remove_file(cache_dir.join("tsunami-plans.json"));
    eprintln!("tsunami: starting HTTP server thread (port {port})");
    let spawned = seismic::threads::spawn("tsunami-http", move || {
        let runtime = match seismic_threads_tokio::runtime() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("tsunami: failed creating tokio runtime: {err}");
                return;
            }
        };
        let state = Arc::new(AppState {
            cache_dir,
            loaded: RwLock::new(None),
            status: RwLock::new(ModelStatus {
                state: "idle".into(),
                model_id: None,
                model_name: None,
                stage: None,
                progress: None,
                calibration_records: 0,
                error: None,
                context_tokens: None,
                drafting: None,
                available_memory_bytes: available_memory_bytes(),
                phases: Vec::new(),
                log: Vec::new(),
                load_seconds: None,
                load_began: None,
                plan: None,
                plan_options: None,
                vision: false,
                kv_codec: None,
                setting_refused: false,
                untuned: None,
            }),
            http_client: reqwest::Client::new(),
            previews: tokio::sync::OnceCell::new(),
            estimating: tokio::sync::Semaphore::new(PLANS_AT_ONCE as usize),
            asked: std::sync::atomic::AtomicU64::new(0),
            turn: std::sync::Mutex::new(()),
            foreground_plan_gen: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            foreground_plan_lock: Arc::new(tokio::sync::Mutex::new(())),
        });

        let serving = Serving::new(Arc::new(DynamicServedModels {
            state: Arc::clone(&state),
            limits: SessionLimits {
                output_capacity: 512,
                max_output_bytes: 8 << 20,
            },
        }));

        // Debug: record the expert read path's timeline when launched with
        // TSUNAMI_TIMELINE=1; `/api/debug/timeline` drains it as CSV.
        if cfg!(feature = "debug-api") && std::env::var("TSUNAMI_TIMELINE").is_ok_and(|v| v == "1") {
            seismic_io::timeline::record();
            progress::log_line("[debug] recording the expert read timeline".to_owned());
        }

        let held = Arc::clone(&state);
        watch::start(move || held.loaded.read().is_ok_and(|g| g.is_some()));
        let costs_of = state.cache_dir.clone();
        let _ = seismic::threads::spawn("tsunami-costs", move || progress::warm_costs(&costs_of));

        #[cfg(feature = "debug-api")]
        let debug_routes = Router::new()
            .route("/api/debug/timeline", get(api_debug_timeline))
            .route("/api/debug/remove", post(api_debug_remove))
            .route("/api/debug/models", get(api_debug_models))
            .route("/api/debug/etag", post(api_debug_etag))
            .route("/api/debug/lose-sockets", post(api_debug_lose_sockets))
            .route("/api/debug/lose-gpu", post(api_debug_lose_gpu))
            .route("/api/debug/heap", get(|| async { tokio::task::spawn_blocking(watch::heap).await.unwrap_or_default() }))
            .route("/api/debug/fetch", get(api_debug_fetch_status).post(api_debug_fetch))
            .with_state(Arc::clone(&state));
        let app = Router::new()
            .route("/health", get(api_health))
            .route("/v1/models", get(api_models))
            .route("/v1/memory", get(api_memory))
            .route("/api/model/status", get(api_status))
            .route("/api/calibration/records", get(api_calibration_records))
            .route("/api/calibration/summary", get(api_calibration_summary))
            .route("/api/model/plan", post(api_plan))
            .route("/api/model/table", post(api_table))
            .route("/api/model/choices", post(api_plan_choices))
            .route("/api/model/remote", post(api_plan_remote))
            .route("/api/model/header", post(api_header))
            .route("/api/model/estimate", post(api_estimate))
            .route("/api/model/architectures", get(api_architectures))
            .route("/api/hardware", get(api_hardware).post(api_measure_hardware))
            .route("/api/model/load", post(api_load))
            .route("/api/model/unload", post(api_unload))
            .route("/api/chat/stop", post(api_chat_stop))
            .route("/api/chat/save", post(api_chat_save))
            .route("/api/chat/delete", post(api_chat_delete))
            .route("/api/chat/keep", post(api_chat_keep))
            .route("/api/tools/web_search", post(api_web_search))
            .with_state(state)
            .merge(
                Router::new()
                    .route(
                        "/v1/count",
                        post(magnitude_serving::chat::count_chat_tokens),
                    )
                    .with_state(serving.clone()),
            )
            .merge(magnitude_serving::router(serving).layer(axum::middleware::from_fn(answering)));
        #[cfg(feature = "debug-api")]
        let app = app.merge(debug_routes);
        // Outermost: nothing is answered without the app's word.
        let app = app.layer(axum::middleware::from_fn(only_the_app));

        let _ = runtime.block_on(async move {
            // Development builds: TSUNAMI_LAN=1 (a launch environment) also serves on the
            // local network, for testing without USB.
            let lan = cfg!(feature = "debug-api") && std::env::var("TSUNAMI_LAN").is_ok_and(|v| v == "1");
            let host = if lan { "0.0.0.0" } else { "127.0.0.1" };
            let listener = listening::Listening::open(host, port).await;
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("tsunami: HTTP server exited: {err}");
            }
        });
    });

    match spawned {
        Ok(_) => 0,
        Err(_) => -1,
    }
}


/// Bytes a refused target import lacked, from the engine's error text
/// ("target import in host-ram: X bytes are required but Y are available").
fn import_shortfall(err: &str) -> Option<u64> {
    let at = err.find("target import")?;
    let rest = &err[at..];
    let numbers: Vec<u64> = rest
        .split(|c: char| !c.is_ascii_digit())
        .filter(|w| !w.is_empty())
        .take(2)
        .filter_map(|w| w.parse().ok())
        .collect();
    match numbers.as_slice() {
        [required, available] if required > available => Some(required - available),
        _ => None,
    }
}

#[cfg(feature = "debug-api")]
use debug::*;
/// For development builds only: an App Store build has neither these routes nor the
/// launch variables behind them.
#[cfg(feature = "debug-api")]
mod debug {
use super::*;

/// Take every socket of the app away, as iOS does when it suspends it. The answer is lost too.
pub(super) async fn api_debug_lose_sockets() -> StatusCode {
    unsafe extern "C" {
        fn dlsym(handle: *mut std::ffi::c_void, name: *const std::ffi::c_char) -> *mut std::ffi::c_void;
    }
    // SAFETY: RTLD_DEFAULT (-2) and a system call of this signature, where the system has it.
    unsafe {
        let call = dlsym(-2isize as *mut _, c"pid_shutdown_sockets".as_ptr());
        if call.is_null() {
            return StatusCode::NOT_IMPLEMENTED;
        }
        let shut: extern "C" fn(i32, i32) -> i32 = std::mem::transmute(call);
        if shut(std::process::id() as i32, 2) == 0 { StatusCode::NO_CONTENT } else { StatusCode::FORBIDDEN }
    }
}

/// Debug GPU-loss injection is disabled in Tsunami's upstream-clean Metal backend.
pub(super) async fn api_debug_lose_gpu() -> StatusCode {
    StatusCode::NOT_IMPLEMENTED
}

/// The expert read path's recorded timeline since the last drain, as CSV
/// (`at_ns,kind,job,a,b,c`); empty unless launched with TSUNAMI_TIMELINE=1.
pub(super) async fn api_debug_timeline() -> Response {
    let mut out = String::from("at_ns,kind,job,a,b,c\n");
    for e in seismic_io::timeline::take() {
        out.push_str(&format!("{},{},{},{},{},{}\n", e.at, e.kind.name(), e.job, e.a, e.b, e.c));
    }
    ([(header::CONTENT_TYPE, HeaderValue::from_static("text/csv"))], out).into_response()
}


/// Debug (only with TSUNAMI_LAN=1): download progress by file name:
/// (bytes so far, total, error).
pub(super) static FETCHES: std::sync::Mutex<Option<std::collections::HashMap<String, (u64, u64, Option<String>)>>> =
    std::sync::Mutex::new(None);

#[derive(Deserialize)]
pub(super) struct FetchRequest {
    url: String,
    file: String,
    /// What the whole file must be: where given, it is checked before the file gets its name.
    bytes: Option<u64>,
    sha256: Option<String>,
}

/// Debug: stream `url` into Documents/Models/`file` (via `file.part`), for
/// putting models on a phone without USB. Off unless launched with
/// TSUNAMI_LAN=1.
pub(super) async fn api_debug_fetch(State(state): State<Arc<AppState>>, Json(req): Json<FetchRequest>) -> Response {
    let dir = match models_folder(&state, &req.file) {
        Ok(dir) => dir,
        Err(refused) => return refused,
    };
    let client = state.http_client.clone();
    tokio::spawn(async move {
        let FetchRequest { url, file, bytes, sha256 } = req;
        let set = |done: u64, total: u64, err: Option<String>| {
            FETCHES.lock().unwrap().get_or_insert_with(Default::default).insert(file.clone(), (done, total, err));
        };
        let wanted = fetching::Wanted { url, bytes, sha256 };
        fetching::fetch(&client, &wanted, &dir.join(&file), std::time::Duration::from_secs(10), &set, &progress::log_line).await;
    });
    (StatusCode::ACCEPTED, "fetching").into_response()
}

/// The folder of the app's models, for a file of a plain name; a refusal otherwise.
fn models_folder(state: &AppState, file: &str) -> Result<PathBuf, Response> {
    if !std::env::var("TSUNAMI_LAN").is_ok_and(|v| v == "1") {
        return Err((StatusCode::NOT_FOUND, "off").into_response());
    }
    if file.contains('/') || file.starts_with('.') || !file.ends_with(".gguf") {
        return Err((StatusCode::BAD_REQUEST, "file must be a model's plain name").into_response());
    }
    // cache_dir is <container>/Library/Application Support/TsunamiCache.
    state
        .cache_dir
        .ancestors()
        .nth(3)
        .map(|container| container.join("Documents/Models"))
        .ok_or_else(|| (StatusCode::INTERNAL_SERVER_ERROR, "no container").into_response())
}

#[derive(Deserialize)]
pub(super) struct EtagRequest {
    file: String,
    part: u64,
}

/// A model's checksum as a mirror that got it in parts gives it, to compare the two.
pub(super) async fn api_debug_etag(State(state): State<Arc<AppState>>, Json(req): Json<EtagRequest>) -> Response {
    let dir = match models_folder(&state, &req.file) {
        Ok(dir) => dir,
        Err(refused) => return refused,
    };
    match tokio::task::spawn_blocking(move || fetching::etag_in_parts(&dir.join(&req.file), req.part)).await {
        Ok(Ok(etag)) => Json(json!({ "etag": etag })).into_response(),
        Ok(Err(err)) => (StatusCode::NOT_FOUND, err).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
pub(super) struct RemoveRequest {
    file: String,
}

/// Remove one model's file, by its name.
pub(super) async fn api_debug_remove(State(state): State<Arc<AppState>>, Json(req): Json<RemoveRequest>) -> Response {
    match models_folder(&state, &req.file) {
        Err(refused) => refused,
        Ok(dir) => match std::fs::remove_file(dir.join(&req.file)) {
            Ok(()) => {
                progress::log_line(format!("[fetch] removed {}", req.file));
                StatusCode::NO_CONTENT.into_response()
            }
            Err(err) => (StatusCode::NOT_FOUND, err.to_string()).into_response(),
        },
    }
}

pub(super) async fn api_debug_fetch_status() -> Response {
    let map = FETCHES.lock().unwrap().clone().unwrap_or_default();
    let body: serde_json::Map<String, serde_json::Value> = map
        .into_iter()
        .map(|(k, (done, total, err))| (k, json!({ "done": done, "total": total, "error": err })))
        .collect();
    Json(serde_json::Value::Object(body)).into_response()
}

/// The models' files on the phone with their sizes, and the bytes free beside them.
pub(super) async fn api_debug_models(State(state): State<Arc<AppState>>) -> Response {
    let dir = models_folder(&state, "x.gguf").ok();
    let files: serde_json::Map<String, serde_json::Value> = dir
        .iter()
        .flat_map(std::fs::read_dir)
        .flatten()
        .flatten()
        .map(|e| (e.file_name().to_string_lossy().into_owned(), json!(e.metadata().map_or(0, |m| m.len()))))
        .collect();
    let free = dir.and_then(|dir| {
        let path = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
        // SAFETY: a path that ends in 0 and a struct the call fills.
        unsafe {
            let mut stat: libc::statfs = std::mem::zeroed();
            (libc::statfs(path.as_ptr(), &mut stat) == 0).then(|| stat.f_bavail as u64 * stat.f_bsize as u64)
        }
    });
    Json(json!({ "files": files, "free": free })).into_response()
}
}
