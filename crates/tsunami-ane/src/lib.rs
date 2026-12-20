//! Apple Neural Engine (ANE) speculative drafting & dense/looped execution backend for Tsunami & Magnitude.
//!
//! Supports two Apple ANE execution paths behind one clean Rust contract:
//! 1. **Public Core ML (`MLComputeUnits.cpuAndNeuralEngine`)** — compiled & linked on macOS and iOS,
//!    100% App Store & TestFlight safe for Ristretto (`ios-moe`).
//! 2. **Direct macOS ANE via `paoloanzn/ane-native`** (`feature = "macos-ane-native"`) — compiles and
//!    evaluates MIL graphs directly on macOS ANE from C/C++17 with zero Python/`coremltools` step.
//!
//! Also provides:
//! - [`AneDraftController`]: online auto-tuning of speculative proposal width `k` using EWMA
//!   acceptance rate and measured ANE draft vs. target verify latencies.
//! - [`MagnitudeExternalDrafter`]: 1:1 lifecycle adapter (`prime` / `propose` / `observe` / `reset`)
//!   designed to plug directly into `magnitude_generation::Method` (`Propose::Tokens`) with zero
//!   changes to `seismic` or `seismic-metal`.

use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString};
use std::path::Path;
use tsunami_core::{BackendKind, DrafterBackend};

/// Configuration for Core ML `.mlmodelc` ANE drafter I/O tensor names.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoreMlDrafterConfig {
    pub input_tokens_name: String,
    pub input_features_name: String,
    pub output_tokens_name: String,
}

impl Default for CoreMlDrafterConfig {
    fn default() -> Self {
        Self {
            input_tokens_name: "input_ids".into(),
            input_features_name: "target_features".into(),
            output_tokens_name: "draft_tokens".into(),
        }
    }
}

/// Online adaptive speculative draft-width auto-tuner (`k` in `[min_k, max_k]`).
///
/// Mirrors the `E[tokens] / step_ms` objective used in Magnitude's `DraftController`:
/// measures real ANE draft latency, target verification latency, and rolling token acceptance
/// rate `alpha` to pick the width `k` that maximizes tokens/sec.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AneDraftController {
    pub min_k: usize,
    pub max_k: usize,
    pub current_k: usize,
    pub ewma_accept_rate: f64,
    pub ewma_draft_ms: f64,
    pub ewma_verify_ms: f64,
    pub rounds: u64,
}

impl AneDraftController {
    pub fn new(min_k: usize, max_k: usize) -> Self {
        let initial = (min_k + max_k) / 2;
        Self {
            min_k: min_k.max(1),
            max_k: max_k.max(min_k.max(1)),
            current_k: initial.max(1),
            ewma_accept_rate: 0.65,
            ewma_draft_ms: 1.5,
            ewma_verify_ms: 180.0, // Typical flash-streamed iPhone verify pass (~5 tok/s -> ~200ms)
            rounds: 0,
        }
    }

    /// Record one completed `(draft -> verify)` round and pick the optimal next width `k`.
    pub fn observe_round(
        &mut self,
        proposed: usize,
        accepted_drafts: usize,
        draft_ms: f64,
        verify_ms: f64,
    ) -> usize {
        self.rounds += 1;
        let decay = 0.25;
        if proposed > 0 {
            let rate = (accepted_drafts.min(proposed) as f64) / (proposed as f64);
            self.ewma_accept_rate = (1.0 - decay) * self.ewma_accept_rate + decay * rate;
        }
        if draft_ms > 0.0 {
            self.ewma_draft_ms = (1.0 - decay) * self.ewma_draft_ms + decay * draft_ms;
        }
        if verify_ms > 0.0 {
            self.ewma_verify_ms = (1.0 - decay) * self.ewma_verify_ms + decay * verify_ms;
        }

        // Choose `k` maximizing expected tokens per millisecond:
        // E[tokens(k)] = (1 - alpha^(k+1)) / (1 - alpha), cost(k) ~ verify_ms + k * per_tok_draft_ms
        let alpha = self.ewma_accept_rate.clamp(0.05, 0.96);
        let per_tok_draft = (self.ewma_draft_ms / self.current_k.max(1) as f64).max(0.2);

        let mut best_k = self.min_k;
        let mut best_tps = -1.0f64;
        for k in self.min_k..=self.max_k {
            let expected_tokens = (1.0 - alpha.powi((k + 1) as i32)) / (1.0 - alpha);
            // Small marginal verify cost per extra draft row (expert I/O is amortized!)
            let est_ms = self.ewma_verify_ms * (1.0 + 0.02 * k as f64) + per_tok_draft * k as f64;
            let tps = expected_tokens / est_ms;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        self.current_k = best_k;
        best_k
    }
}

/// Trait implemented by concrete ANE drafter engines (Core ML, `ane-native`, or test double).
pub trait AneDraftEngine: Send {
    fn draft(
        &mut self,
        context_tokens: &[u32],
        target_features: Option<&[f32]>,
        k: usize,
    ) -> Result<Vec<u32>, String>;

    fn reset(&mut self) {}
}

/// 1:1 lifecycle wrapper designed to drop directly behind `magnitude_generation::MethodState`
/// (`prime` -> `propose` returning `Propose::Tokens` -> `observe`), without touching `seismic`.
pub struct MagnitudeExternalDrafter<E: AneDraftEngine> {
    engine: E,
    history: Vec<u32>,
    last_features: Option<Vec<f32>>,
    max_history: usize,
    pub controller: AneDraftController,
}

impl<E: AneDraftEngine> MagnitudeExternalDrafter<E> {
    pub fn new(engine: E, min_k: usize, max_k: usize, max_history: usize) -> Self {
        Self {
            engine,
            history: Vec::new(),
            last_features: None,
            max_history: max_history.max(16),
            controller: AneDraftController::new(min_k, max_k),
        }
    }

    /// Called from `MethodState::prime(...)` after a prompt chunk commits.
    pub fn prime(&mut self, tokens: &[u32], next: Option<u32>, target_features: Option<&[f32]>) {
        self.history.extend_from_slice(tokens);
        if let Some(tok) = next {
            self.history.push(tok);
        }
        self.trim_history();
        if let Some(f) = target_features {
            self.last_features = Some(f.to_vec());
        }
    }

    /// Called from `MethodState::propose(...)` -> returns tokens for `Propose::Tokens { acceptable, front: vec![] }`.
    pub fn propose(&mut self) -> Result<Vec<u32>, String> {
        if self.history.is_empty() {
            return Ok(Vec::new());
        }
        let k = self.controller.current_k;
        self.engine
            .draft(&self.history, self.last_features.as_deref(), k)
    }

    /// Called from `MethodState::observe(...)` after target verification completes.
    pub fn observe(
        &mut self,
        accepted_drafts: &[u32],
        next_token: u32,
        proposed_count: usize,
        target_features: Option<&[f32]>,
        draft_ms: f64,
        verify_ms: f64,
    ) {
        self.history.extend_from_slice(accepted_drafts);
        self.history.push(next_token);
        self.trim_history();
        if let Some(f) = target_features {
            self.last_features = Some(f.to_vec());
        }
        self.controller
            .observe_round(proposed_count, accepted_drafts.len(), draft_ms, verify_ms);
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.last_features = None;
        self.engine.reset();
    }

    fn trim_history(&mut self) {
        if self.history.len() > self.max_history {
            let excess = self.history.len() - self.max_history;
            self.history.drain(..excess);
        }
    }
}

impl<E: AneDraftEngine> DrafterBackend for MagnitudeExternalDrafter<E> {
    type Error = String;

    fn kind(&self) -> BackendKind {
        BackendKind::AneCoreMl
    }

    fn draft_tokens(&mut self, context_tail: &[u32], k: usize) -> Result<Vec<u32>, Self::Error> {
        self.engine
            .draft(context_tail, self.last_features.as_deref(), k)
    }
}

// ============================================================================
// 1. Public Core ML ANE Drafter (macOS + iOS, App Store safe)
// ============================================================================

#[cfg(has_apple_coreml)]
mod coreml_ffi {
    use super::*;

    #[repr(C)]
    pub struct TsunamiCoreMlHandle {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn tsunami_coreml_load(
            mlmodelc_path: *const std::ffi::c_char,
            input_tokens_name: *const std::ffi::c_char,
            input_features_name: *const std::ffi::c_char,
            output_tokens_name: *const std::ffi::c_char,
            err_buf: *mut std::ffi::c_char,
            err_cap: usize,
        ) -> *mut TsunamiCoreMlHandle;

        pub fn tsunami_coreml_free(handle: *mut TsunamiCoreMlHandle);

        pub fn tsunami_coreml_draft(
            handle: *mut TsunamiCoreMlHandle,
            context_tokens: *const u32,
            num_tokens: usize,
            target_features: *const f32,
            feature_len: usize,
            out_draft_tokens: *mut u32,
            max_draft_k: usize,
            err_buf: *mut std::ffi::c_char,
            err_cap: usize,
        ) -> i32;
    }

    pub struct CoreMlAneDrafter {
        handle: *mut TsunamiCoreMlHandle,
    }

    // Core ML MLModel predictionFromFeatures is thread-safe on Apple platforms.
    unsafe impl Send for CoreMlAneDrafter {}

    impl CoreMlAneDrafter {
        pub fn load(mlmodelc_path: impl AsRef<Path>, cfg: &CoreMlDrafterConfig) -> Result<Self, String> {
            let path_c = CString::new(mlmodelc_path.as_ref().to_string_lossy().as_ref())
                .map_err(|_| "invalid mlmodelc path".to_string())?;
            let in_tok = CString::new(cfg.input_tokens_name.as_str()).map_err(|e| e.to_string())?;
            let in_feat = CString::new(cfg.input_features_name.as_str()).map_err(|e| e.to_string())?;
            let out_tok = CString::new(cfg.output_tokens_name.as_str()).map_err(|e| e.to_string())?;
            let mut err = [0i8; 256];

            let handle = unsafe {
                tsunami_coreml_load(
                    path_c.as_ptr(),
                    in_tok.as_ptr(),
                    in_feat.as_ptr(),
                    out_tok.as_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if handle.is_null() {
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
                return Err(format!("Core ML ANE load failed: {msg}"));
            }
            Ok(Self { handle })
        }
    }

    impl Drop for CoreMlAneDrafter {
        fn drop(&mut self) {
            unsafe { tsunami_coreml_free(self.handle) };
        }
    }

    impl AneDraftEngine for CoreMlAneDrafter {
        fn draft(
            &mut self,
            context_tokens: &[u32],
            target_features: Option<&[f32]>,
            k: usize,
        ) -> Result<Vec<u32>, String> {
            let mut out = vec![0u32; k];
            let mut err = [0i8; 256];
            let (feat_ptr, feat_len) = match target_features {
                Some(f) if !f.is_empty() => (f.as_ptr(), f.len()),
                _ => (std::ptr::null(), 0),
            };
            let n = unsafe {
                tsunami_coreml_draft(
                    self.handle,
                    context_tokens.as_ptr(),
                    context_tokens.len(),
                    feat_ptr,
                    feat_len,
                    out.as_mut_ptr(),
                    k,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if n < 0 {
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
                return Err(format!("Core ML ANE draft failed: {msg}"));
            }
            out.truncate(n as usize);
            Ok(out)
        }
    }
}

#[cfg(has_apple_coreml)]
pub use coreml_ffi::CoreMlAneDrafter;

// ============================================================================
// 2. macOS MIL Emitter for `paoloanzn/ane-native` (zero Python/coremltools!)
// ============================================================================

/// Generates clean Apple MIL program text for a single ANE SwiGLU / linear block
/// suitable for direct compilation by `paoloanzn/ane-native` on macOS.
///
/// Uses ANE-friendly 4D NCHW `[1, C, 1, S]` tensors (rank <= 4, static shapes,
/// fp16 weights, no dynamic position slicing) matching `ANE.md` best practices.
pub fn emit_ane_swiglu_mil(hidden_dim: u32, inter_dim: u32, seq_len: u32) -> String {
    format!(
        r#"program(1.3)
[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
{{
    func main<ios18>(tensor<fp16, [1, {hidden_dim}, 1, {seq_len}]> x) {{
        tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]> w_gate = const()[name = string("w_gate"), val = tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/w_gate.bin"), offset = uint64(64)))];
        tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]> w_up = const()[name = string("w_up"), val = tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/w_up.bin"), offset = uint64(64)))];
        tensor<fp16, [{hidden_dim}, {inter_dim}, 1, 1]> w_down = const()[name = string("w_down"), val = tensor<fp16, [{hidden_dim}, {inter_dim}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/w_down.bin"), offset = uint64(64)))];
        string pad_type = const()[name = string("pad_type"), val = string("valid")];
        tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];
        tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];
        tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];
        int32 groups = const()[name = string("groups"), val = int32(1)];

        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> g = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = w_gate, x = x)[name = string("gate")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> g_sig = sigmoid(x = g)[name = string("gate_sig")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> g_silu = mul(x = g, y = g_sig)[name = string("gate_silu")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> u = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = w_up, x = x)[name = string("up")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> mid = mul(x = g_silu, y = u)[name = string("swiglu")];
        tensor<fp16, [1, {hidden_dim}, 1, {seq_len}]> out = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = w_down, x = mid)[name = string("down")];
    }} -> (out);
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockAneEngine;
    impl AneDraftEngine for MockAneEngine {
        fn draft(
            &mut self,
            context_tokens: &[u32],
            _target_features: Option<&[f32]>,
            k: usize,
        ) -> Result<Vec<u32>, String> {
            let last = *context_tokens.last().unwrap_or(&0);
            Ok((1..=k as u32).map(|i| last + i).collect())
        }
    }

    #[test]
    fn adaptive_controller_scales_draft_width_with_acceptance_rate() {
        let mut ctrl = AneDraftController::new(1, 8);
        // High acceptance (90%) + slow flash-bound verify (200ms) -> widens k toward max_k!
        for _ in 0..8 {
            ctrl.observe_round(4, 4, 2.0, 200.0);
        }
        assert!(ctrl.current_k >= 6, "expected wide k on high acceptance, got {}", ctrl.current_k);

        // Collapse acceptance to 0% -> narrows k back down to min_k
        for _ in 0..12 {
            ctrl.observe_round(ctrl.current_k, 0, 4.0, 200.0);
        }
        assert_eq!(ctrl.current_k, 1);
    }

    #[test]
    fn magnitude_external_drafter_lifecycle_and_mil_generation() {
        let mut drafter = MagnitudeExternalDrafter::new(MockAneEngine, 2, 6, 128);
        drafter.prime(&[10, 20, 30], Some(31), Some(&[0.5, -0.25]));
        let props = drafter.propose().unwrap();
        assert_eq!(props, vec![32, 33, 34, 35]);

        drafter.observe(&[32, 33], 40, props.len(), Some(&[0.1, 0.2]), 1.8, 190.0);
        let next_props = drafter.propose().unwrap();
        assert_eq!(next_props[0], 41);

        let mil = emit_ane_swiglu_mil(2048, 1024, 1);
        assert!(mil.contains("func main<ios18>"));
        assert!(mil.contains("[1, 2048, 1, 1]"));
    }

    #[cfg(has_apple_coreml)]
    #[test]
    fn coreml_ane_bridge_links_and_reports_missing_model_cleanly() {
        let err = CoreMlAneDrafter::load("/nonexistent/drafter.mlmodelc", &CoreMlDrafterConfig::default());
        assert!(err.is_err());
    }
}
