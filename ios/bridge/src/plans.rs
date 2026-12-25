//! Finished load plans, kept on disk: a load looks its plan up here and works one out only
//! for a model, setting, engine build or memory budget it has not seen.

use crate::progress::{self, LoadPlan};
use magnitude_engine::options::{ExecutionManifest, ModelMethod};
use magnitude_executor::ExecutionPlanDraft;
use magnitude_executor::platform::SelectedDevice;
use magnitude_state::KvCodec;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What a plan depends on.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanKey {
    file: String,
    bytes: u64,
    /// None: the engine picks the context and KV precision.
    context_tokens: Option<u32>,
    kv_codec: Option<String>,
    /// The weights it may hold; none holds the fewest experts.
    weight_cap_bytes: Option<u64>,
    method: String,
    drafter: bool,
    projector: bool,
    planner: String,
    /// The app's memory budget in steps of 256 MB.
    budget: u64,
}

/// The model's file name as it was published: the app stores a download as
/// `owner--repository--folder--file.gguf`, and a header read from Hugging Face keeps the
/// plain name, so both give one key.
fn published_name(model: &Path) -> String {
    let name = model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    name.rsplit("--").next().unwrap_or(&name).to_owned()
}

/// Every part of the model together; a header's stand-in files have the full lengths.
fn model_bytes(model: &Path) -> u64 {
    progress::shards(model).iter().filter_map(|part| std::fs::metadata(part).ok()).map(|m| m.len()).sum()
}

/// What planning stands aside for.
#[derive(Clone, Copy)]
pub enum Behind {
    /// The load it is for.
    Nothing,
    /// Loads and replies, with someone waiting for it.
    Work,
    /// Loads, replies and the pause after them.
    Everything,
}

/// What to plan: one model at one setting, or at the one the engine picks.
#[derive(Clone)]
pub struct PlanRequest {
    pub model: PathBuf,
    pub draft: Option<PathBuf>,
    pub method: ModelMethod,
    pub projector: Option<PathBuf>,
    /// The setting; none lets the engine pick.
    pub at: Option<(u32, KvCodec)>,
    pub weight_cap_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    key: PlanKey,
    plan: LoadPlan,
}

/// The planning code's hash (`engine/build-engine.sh`): plans outlive an update that does
/// not change how they are made.
pub const PLANNER: &str = match option_env!("TSUNAMI_PLANNER") {
    Some(hash) => hash,
    None => "unnamed",
};

impl PlanKey {
    pub fn of(request: &PlanRequest, cache_dir: &Path) -> Self {
        Self {
            file: published_name(&request.model),
            bytes: model_bytes(&request.model),
            context_tokens: request.at.map(|(context, _)| context),
            kv_codec: request.at.and_then(|(_, codec)| progress::codec_name(codec)).map(str::to_owned),
            weight_cap_bytes: request.weight_cap_bytes,
            method: format!("{:?}", request.method),
            drafter: request.draft.is_some(),
            projector: request.projector.is_some(),
            planner: PLANNER.to_owned(),
            budget: progress::memory_budget(cache_dir).saturating_sub(progress::margin()) >> 28,
        }
    }

    /// The same model and what is loaded with it, at any setting.
    fn same_model(&self, other: &Self) -> bool {
        self.file == other.file
            && self.bytes == other.bytes
            && self.method == other.method
            && self.drafter == other.drafter
            && self.projector == other.projector
            && self.planner == other.planner
            && self.budget == other.budget
    }
}

static FILE: Mutex<()> = Mutex::new(());

/// One file a model, so that no model's plans push out another's and none is read for another.
fn path(cache_dir: &Path, model: &str) -> PathBuf {
    let name: String = model.chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
    cache_dir.join("tsunami-plans").join(name + ".json")
}

fn read(cache_dir: &Path, model: &str) -> Vec<Stored> {
    std::fs::read(path(cache_dir, model)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn change(cache_dir: &Path, model: &str, change: impl FnOnce(&mut Vec<Stored>)) {
    let _one = FILE.lock().unwrap_or_else(|e| e.into_inner());
    let mut all = read(cache_dir, model);
    change(&mut all);
    // Plans of other planning code can never be asked for again.
    all.retain(|s| s.key.planner == PLANNER);
    let path = path(cache_dir, model);
    if let Some(folder) = path.parent() {
        let _ = std::fs::create_dir_all(folder);
    }
    let partial = path.with_extension("part");
    if let Ok(bytes) = serde_json::to_vec(&all) {
        if std::fs::write(&partial, bytes).is_ok() {
            let _ = std::fs::rename(&partial, &path);
        }
    }
}

pub fn stored(cache_dir: &Path, key: &PlanKey) -> Option<LoadPlan> {
    read(cache_dir, &key.file).into_iter().rev().find(|s| s.key == *key).map(|s| s.plan)
}

/// Keep `plan`, also one that does not fit. One without a speed is not kept: its
/// measurements were still missing.
pub fn store(cache_dir: &Path, key: &PlanKey, plan: &LoadPlan) {
    if plan.fits && plan.decode_tokens_per_second.is_none() {
        return;
    }
    change(cache_dir, &key.file, |all| {
        all.retain(|s| s.key != *key);
        all.push(Stored { key: key.clone(), plan: plan.clone() });
    });
}

pub fn forget(cache_dir: &Path, key: &PlanKey) {
    change(cache_dir, &key.file, |all| all.retain(|s| s.key != *key));
}

/// Stored plans of the same model that need less memory than `than`, the largest first.
pub fn smaller(cache_dir: &Path, key: &PlanKey, than: u64) -> Vec<LoadPlan> {
    let mut plans: Vec<LoadPlan> = read(cache_dir, &key.file)
        .into_iter()
        .filter(|s| s.key.same_model(key) && s.plan.fits && s.plan.required_bytes < than)
        .map(|s| s.plan)
        .collect();
    plans.sort_by_key(|p| std::cmp::Reverse(p.required_bytes));
    plans
}

/// Every stored plan of the request's model with the same things loaded beside it, and
/// its automatic one apart.
pub fn of_model(cache_dir: &Path, key: &PlanKey) -> (Vec<LoadPlan>, Option<LoadPlan>) {
    let mut automatic = None;
    let mut plans = Vec::new();
    for stored in read(cache_dir, &key.file).into_iter().filter(|s| s.key.same_model(key)) {
        if stored.key.context_tokens.is_none() {
            automatic = Some(stored.plan.clone());
        }
        plans.push(stored.plan);
    }
    (plans, automatic)
}

/// Returned when an interactive plan is superseded by a newer setting or its HTTP request closes.
pub const CANCELLED_ERR: &str = "plan cancelled";

pub fn is_cancelled_err(err: &str) -> bool {
    err == CANCELLED_ERR
}

/// Flips its flag when dropped, so cancelling an async HTTP handler cancels its blocking planner.
pub struct CancelOnDrop(Arc<AtomicBool>);

impl CancelOnDrop {
    pub fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Cooperative cancellation token checked between planner stages and while waiting for idle.
#[derive(Clone)]
pub struct CancelToken {
    dropped: Arc<AtomicBool>,
    generation: Option<(Arc<AtomicU64>, u64)>,
}

impl CancelToken {
    pub fn background(dropped: Arc<AtomicBool>) -> Self {
        Self { dropped, generation: None }
    }

    pub fn foreground(dropped: Arc<AtomicBool>, generation: Arc<AtomicU64>, mine: u64) -> Self {
        Self { dropped, generation: Some((generation, mine)) }
    }

    pub fn is_cancelled(&self) -> bool {
        self.dropped.load(Ordering::Relaxed)
            || self.generation.as_ref().is_some_and(|(seq, mine)| seq.load(Ordering::SeqCst) != *mine)
    }
}

std::thread_local! {
    static CANCEL: std::cell::RefCell<Option<CancelToken>> = const { std::cell::RefCell::new(None) };
}

/// Installs a [`CancelToken`] for the current blocking thread and restores the previous one on drop.
pub struct CancelScope {
    prev: Option<CancelToken>,
}

impl CancelScope {
    pub fn enter(token: CancelToken) -> Self {
        let prev = CANCEL.with(|cell| cell.borrow_mut().replace(token));
        Self { prev }
    }
}

impl Drop for CancelScope {
    fn drop(&mut self) {
        CANCEL.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

pub fn is_cancelled() -> bool {
    CANCEL.with(|cell| cell.borrow().as_ref().is_some_and(CancelToken::is_cancelled))
}

pub fn check_cancelled() -> Result<(), String> {
    if is_cancelled() {
        Err(CANCELLED_ERR.to_owned())
    } else {
        Ok(())
    }
}

/// In-memory key for caching the base assessment (`plan_point`) and resident loader plan
/// independently of `weight_cap_bytes`, so tweaking expert slots skips both completely.
#[derive(Clone, PartialEq, Eq)]
struct PointCacheKey {
    file: String,
    bytes: u64,
    draft: Option<PathBuf>,
    method: String,
    codec: Option<String>,
    context: u32,
    projector: Option<PathBuf>,
    epoch: u64,
}

impl PointCacheKey {
    fn of(request: &PlanRequest, context: u32, codec: Option<KvCodec>) -> Self {
        Self {
            file: published_name(&request.model),
            bytes: model_bytes(&request.model),
            draft: request.draft.clone(),
            method: format!("{:?}", request.method),
            codec: codec.and_then(progress::codec_name).map(str::to_owned),
            context,
            projector: request.projector.clone(),
            epoch: progress::measurements_epoch(),
        }
    }
}

#[derive(Clone)]
struct CachedResident {
    manifest: ExecutionManifest,
    selected: SelectedDevice,
    resident: ExecutionPlanDraft,
}

const POINT_CACHE_CAP: usize = 16;
const RESIDENT_CACHE_CAP: usize = 4;

static POINT_CACHE: Mutex<VecDeque<(PointCacheKey, LoadPlan)>> = Mutex::new(VecDeque::new());
static RESIDENT_CACHE: Mutex<VecDeque<(PointCacheKey, CachedResident)>> = Mutex::new(VecDeque::new());

fn point_cache_get(key: &PointCacheKey) -> Option<LoadPlan> {
    let guard = POINT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn point_cache_put(key: PointCacheKey, plan: LoadPlan) {
    let mut guard = POINT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(k, _)| k != &key);
    if guard.len() >= POINT_CACHE_CAP {
        guard.pop_front();
    }
    guard.push_back((key, plan));
}

fn resident_cache_get(key: &PointCacheKey) -> Option<CachedResident> {
    let guard = RESIDENT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn resident_cache_put(key: PointCacheKey, entry: CachedResident) {
    let mut guard = RESIDENT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(k, _)| k != &key);
    if guard.len() >= RESIDENT_CACHE_CAP {
        guard.pop_front();
    }
    guard.push_back((key, entry));
}

pub fn clear_memory_caches() {
    POINT_CACHE.lock().unwrap_or_else(|e| e.into_inner()).clear();
    RESIDENT_CACHE.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

struct BehindScope(Behind);

impl BehindScope {
    fn enter(behind: Behind) -> Self {
        let prev = BEHIND.replace(behind);
        Self(prev)
    }
}

impl Drop for BehindScope {
    fn drop(&mut self) {
        BEHIND.set(self.0);
    }
}

/// Work out exactly what `request` asks for, put it to the loader's own check, and keep
/// the answer. An automatic request gets the largest of its sizes that passes.
/// `behind`: what it stands aside for.
pub fn plan(cache_dir: &Path, request: &PlanRequest, key: &PlanKey, behind: Behind) -> Result<LoadPlan, String> {
    let at = |context: u32, codec: Option<KvCodec>| {
        check_cancelled()?;
        match behind {
            Behind::Nothing => {}
            Behind::Work => wait_for_idle()?,
            Behind::Everything => wait_for_quiet()?,
        }
        let _behind = BehindScope::enter(behind);
        point(cache_dir, request, context, codec)
    };
    let plan = match request.at {
        Some((context, codec)) => at(context, Some(codec))?,
        None => {
            let sizes = progress::auto_contexts(&request.model);
            // Begin where the answer most likely is, so most models take one or two looks:
            // at the top for a model that fits memory twice over, else at 64K.
            let small = model_bytes(&request.model) < progress::memory_budget(cache_dir) / 2;
            let mut i = sizes.iter().rposition(|&c| small || c <= 65_536).ok_or("no context to plan")?;
            let mut plan = at(sizes[i], None)?;
            while !plan.fits && i > 0 {
                i -= 1;
                plan = at(sizes[i], None)?;
                // The size above was refused: this is the answer if it fits.
                if plan.fits {
                    i = sizes.len();
                }
            }
            while plan.fits && sizes.get(i + 1).is_some_and(|&next| may_hold(&plan, next)) {
                i += 1;
                let larger = at(sizes[i], None)?;
                if !larger.fits {
                    break;
                }
                plan = larger;
            }
            plan
        }
    };
    check_cancelled()?;
    store(cache_dir, key, &plan);
    Ok(plan)
}

/// Whether `context` could pass, judging from a smaller size that did: refused only where
/// even a third of the context memory growing in step goes past the limit.
fn may_hold(plan: &LoadPlan, context: u32) -> bool {
    let grown = plan.context_bytes / 3 * u64::from(context / plan.context_tokens.max(1) - 1);
    plan.required_bytes + grown + progress::margin() <= plan.budget_bytes
}

fn point(cache_dir: &Path, request: &PlanRequest, context: u32, codec: Option<KvCodec>) -> Result<LoadPlan, String> {
    check_cancelled()?;
    let (draft, projector) = (request.draft.as_deref(), request.projector.as_deref());
    let cache_key = PointCacheKey::of(request, context, codec);
    let plan = if let Some(cached) = point_cache_get(&cache_key) {
        progress::log_line(format!(
            "[plan] {} {context} tokens: cached base assessment",
            published_name(&request.model)
        ));
        cached
    } else {
        progress::log_line(format!("[plan] {} {} bytes", published_name(&request.model), model_bytes(&request.model)));
        let base = progress::plan_point(cache_dir, &request.model, draft, request.method, codec, context, projector)?;
        check_cancelled()?;
        point_cache_put(cache_key.clone(), base.clone());
        base
    };
    let slots = plan.slots_under(request.weight_cap_bytes);
    let mut plan = plan.holding(slots);
    if !plan.fits {
        return Ok(plan);
    }
    check_cancelled()?;
    let began = std::time::Instant::now();
    // `resolve_engine` and `plan_resident` do not depend on `weight_bound`, so cache them
    // per (model, draft, method, codec, context, projector) and reuse across expert-slot
    // tweaks and `least_weights` retries.
    let cached_resident = if let Some(hit) = resident_cache_get(&cache_key) {
        hit
    } else {
        let resolved = crate::resolve_engine(
            &request.model,
            request.draft.clone(),
            request.method,
            codec,
            true,
            Some(context as usize),
            cache_dir,
            None,
            projector,
        )?;
        progress::log_line(format!("[plan] read the model again in {:.1}s", began.elapsed().as_secs_f64()));
        check_cancelled()?;
        let (selected, resident) = progress::prepare_loader_resident(&resolved.manifest, cache_dir)?;
        check_cancelled()?;
        let entry = CachedResident { manifest: resolved.manifest, selected, resident };
        resident_cache_put(cache_key, entry.clone());
        entry
    };
    let check = |cap: u64| -> Result<(u64, bool), String> {
        check_cancelled()?;
        let mut manifest = cached_resident.manifest.clone();
        manifest.model.weight_bound = Some(cap).filter(|&b| b > 0).map(magnitude_executor::WeightBound::Cap);
        progress::loader_need_banked(&manifest, &cached_resident.selected, cached_resident.resident.clone())
    };
    // The assessment can put a model's least weights under what its loader needs for them
    // (Inkling 2 Mini: 0.15 GB), which the loader names: it gets that.
    let (need, accepted) = match check(plan.weights_bytes) {
        Err(err) => {
            if is_cancelled_err(&err) {
                return Err(err);
            }
            match least_weights(&err).filter(|&least| least > plan.weights_bytes) {
                Some(least) => {
                    plan.weights_bytes = least;
                    check(least)?
                }
                None => return Err(err),
            }
        }
        checked => checked?,
    };
    progress::log_line(format!("[plan] the loader's check took {:.1}s", began.elapsed().as_secs_f64()));
    let mut plan = plan.checked(need, accepted);
    if let Some(codec) = progress::codec_name(cached_resident.manifest.model.kv_codec) {
        plan.kv_codec = codec.into();
    }
    Ok(plan)
}

/// "a weight cap of X bytes is below the Y bytes the load's weights need ...": Y.
fn least_weights(err: &str) -> Option<u64> {
    err.split("is below the ").nth(1)?.split(' ').next()?.parse().ok()
}

/// Half of `plan`'s context at its precision, stored for a load that finds less memory
/// than its plan needs. Runs while nothing loads or answers.
pub fn prepare_smaller(cache_dir: &Path, request: &PlanRequest, key: &PlanKey, plan: &LoadPlan) {
    let half = plan.context_tokens / 2;
    let Some(codec) = plan.codec() else { return };
    if half < 4096 || !smaller(cache_dir, key, plan.least_bytes()).is_empty() {
        return;
    }
    if wait_for_quiet().is_err() {
        return;
    }
    let request = PlanRequest { at: Some((half, codec)), weight_cap_bytes: None, ..request.clone() };
    if let Err(err) = self::plan(cache_dir, &request, &PlanKey::of(&request, cache_dir), Behind::Everything) {
        progress::log_line(format!("[plan] no smaller plan stored: {err}"));
    }
}

// MARK: planning stands aside

static LOADING: AtomicBool = AtomicBool::new(false);
static ANSWERING: AtomicUsize = AtomicUsize::new(0);
static FOREGROUND_PLANNING: AtomicUsize = AtomicUsize::new(0);

/// Held while an interactive (Profile screen) plan is active so background plans yield.
pub struct ForegroundPlan;
impl ForegroundPlan {
    pub fn begin() -> Self {
        FOREGROUND_PLANNING.fetch_add(1, Ordering::Relaxed);
        Self
    }
}
impl Drop for ForegroundPlan {
    fn drop(&mut self) {
        FOREGROUND_PLANNING.fetch_sub(1, Ordering::Relaxed);
    }
}

/// When a load or a reply last ended, in milliseconds since the first look.
static LAST: AtomicU64 = AtomicU64::new(0);
/// How long nothing must have loaded or answered before planning nobody waits on begins: a
/// load is followed by its first passes, and a reply often by the next message.
const QUIET: Duration = Duration::from_secs(20);

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Held while a model loads.
pub struct Loading;
impl Loading {
    pub fn begin() -> Self {
        LOADING.store(true, Ordering::Relaxed);
        Self
    }
}
impl Drop for Loading {
    fn drop(&mut self) {
        LAST.store(now_ms(), Ordering::Relaxed);
        LOADING.store(false, Ordering::Relaxed);
    }
}

/// Held while the model answers a request.
pub struct Answering;
impl Answering {
    pub fn begin() -> Self {
        ANSWERING.fetch_add(1, Ordering::Relaxed);
        Self
    }
}
impl Drop for Answering {
    fn drop(&mut self) {
        LAST.store(now_ms(), Ordering::Relaxed);
        ANSWERING.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Planning nobody waits on runs beside neither a load, a reply, nor a foreground plan: it slows them.
pub fn wait_for_quiet() -> Result<(), String> {
    // Debug: TSUNAMI_PLANNING=held never plans in the background, =launch plans beside
    // everything, as builds before this one did.
    match std::env::var("TSUNAMI_PLANNING").as_deref() {
        Ok("held") => {
            loop {
                check_cancelled()?;
                std::thread::sleep(Duration::from_millis(250));
            }
        }
        Ok("launch") => check_cancelled(),
        _ => wait(QUIET, true),
    }
}

std::thread_local! {
    /// What the plan being made on this thread stands aside for.
    static BEHIND: std::cell::Cell<Behind> = const { std::cell::Cell::new(Behind::Nothing) };
}

/// Between two stages of a plan: wait out a load or a reply that began since. Says how long.
pub fn stand_aside() -> Result<Duration, String> {
    check_cancelled()?;
    let began = std::time::Instant::now();
    match BEHIND.get() {
        Behind::Nothing => return Ok(Duration::ZERO),
        Behind::Work => {
            if !busy_for(Duration::ZERO) {
                return Ok(Duration::ZERO);
            }
            wait_for_idle()?;
        }
        Behind::Everything => {
            if !busy_for(Duration::ZERO) && FOREGROUND_PLANNING.load(Ordering::Relaxed) == 0 {
                return Ok(Duration::ZERO);
            }
            wait_for_quiet()?;
        }
    }
    Ok(began.elapsed())
}

/// For planning someone waits for: beside no load and no reply, without the pause after.
pub fn wait_for_idle() -> Result<(), String> {
    wait(Duration::ZERO, false)
}

fn wait(pause: Duration, yield_to_foreground: bool) -> Result<(), String> {
    while busy_for(pause) || (yield_to_foreground && FOREGROUND_PLANNING.load(Ordering::Relaxed) > 0) {
        check_cancelled()?;
        std::thread::sleep(Duration::from_millis(100));
    }
    check_cancelled()
}

/// Whether something loads or answers, or did within `pause`.
pub fn busy_for(pause: Duration) -> bool {
    let last = LAST.load(Ordering::Relaxed);
    LOADING.load(Ordering::Relaxed)
        || ANSWERING.load(Ordering::Relaxed) > 0
        || (last > 0 && now_ms().saturating_sub(last) < pause.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_plan_of_every_model_is_kept() {
        let folder = std::env::temp_dir().join(format!("tsunami-plans-{}", std::process::id()));
        let key = |model: usize, context: u32| PlanKey {
            file: format!("model {model}/Q4.gguf"),
            bytes: 1,
            context_tokens: Some(context),
            kv_codec: None,
            weight_cap_bytes: None,
            method: "Plain".into(),
            drafter: false,
            projector: false,
            planner: PLANNER.into(),
            budget: 1,
        };
        for model in 0..12 {
            for context in 1..=25 {
                store(&folder, &key(model, context), &LoadPlan { context_tokens: context, ..LoadPlan::default() });
            }
        }
        for model in 0..12 {
            assert_eq!(of_model(&folder, &key(model, 1)).0.len(), 25);
            assert_eq!(stored(&folder, &key(model, 7)).map(|p| p.context_tokens), Some(7));
        }
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn cancel_on_drop_cancels_scope() {
        let guard = CancelOnDrop::new();
        let token = CancelToken::background(guard.flag());
        let _scope = CancelScope::enter(token);
        assert!(check_cancelled().is_ok());
        drop(guard);
        assert_eq!(check_cancelled().unwrap_err(), CANCELLED_ERR);
    }

    #[test]
    fn foreground_generation_supersedes_older_plan() {
        let seq = Arc::new(AtomicU64::new(1));
        let guard = CancelOnDrop::new();
        let token = CancelToken::foreground(guard.flag(), Arc::clone(&seq), 1);
        let _scope = CancelScope::enter(token);
        assert!(check_cancelled().is_ok());
        seq.fetch_add(1, Ordering::SeqCst);
        assert!(is_cancelled());
        assert!(is_cancelled_err(&check_cancelled().unwrap_err()));
    }
}
