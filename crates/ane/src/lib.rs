//! Unified Apple Neural Engine (ANE) drafting contracts, adaptive width controller,
//! public Core ML (`MLComputeUnits.cpuAndNeuralEngine`) driver, and Apple MIL emitter.
//!
//! - Default feature `coreml`: links only public `CoreML.framework` + `Foundation.framework`
//!   on Apple targets (`macOS` + `iOS`, 100% App Store & TestFlight safe).
//! - With `default-features = false`: zero Apple FFI or native build scripts (compiles
//!   cleanly on Linux, Windows, and `wasm32`, used by pure-Rust `backends`).
//! - Optional feature `ane-native`: macOS-only direct MIL link (`ANE_NATIVE_DIR`).

pub mod coreml;
#[cfg(has_apple_coreml)]
pub mod dflash2;
pub mod mil;

#[cfg(has_apple_coreml)]
pub use coreml::CoreMlAneDrafter;
pub use mil::{emit_ane_swiglu_mil, is_native_ane_linked, AneNativeConfig};

use serde::{Deserialize, Serialize};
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
            ewma_verify_ms: 180.0,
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

        let alpha = self.ewma_accept_rate.clamp(0.05, 0.96);
        let per_tok_draft = (self.ewma_draft_ms / self.current_k.max(1) as f64).max(0.2);

        let mut best_k = self.min_k;
        let mut best_tps = -1.0f64;
        for k in self.min_k..=self.max_k {
            let expected_tokens = (1.0 - alpha.powi((k + 1) as i32)) / (1.0 - alpha);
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

/// Trait implemented by mutable single-stream ANE drafter engines (Core ML, MIL/ANE, or mocks).
pub trait AneDraftEngine: Send {
    /// Whether this ANE drafter consumes fused target hidden-state features (e.g. DFlash2).
    fn wants_target_features(&self) -> bool {
        false
    }

    fn draft(
        &mut self,
        context_tokens: &[u32],
        target_features: Option<&[f32]>,
        k: usize,
    ) -> Result<Vec<u32>, String>;

    fn reset(&mut self) {}
}

/// Thread-safe shared ANE drafting backend for multi-request serving (e.g. `tsunami-magnitude`).
pub trait SharedAneEngine: Send + Sync {
    fn wants_target_features(&self) -> bool {
        false
    }

    fn draft(
        &self,
        context_tokens: &[u32],
        target_features: Option<&[f32]>,
        k: usize,
    ) -> Result<Vec<u32>, String>;
}

/// 1:1 lifecycle wrapper designed to sit behind `magnitude_generation::MethodState`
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

    pub fn propose(&mut self) -> Result<Vec<u32>, String> {
        if self.history.is_empty() {
            return Ok(Vec::new());
        }
        let k = self.controller.current_k;
        self.engine
            .draft(&self.history, self.last_features.as_deref(), k)
    }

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
        for _ in 0..8 {
            ctrl.observe_round(4, 4, 2.0, 200.0);
        }
        assert!(ctrl.current_k >= 6, "expected wide k on high acceptance, got {}", ctrl.current_k);

        for _ in 0..12 {
            ctrl.observe_round(ctrl.current_k, 0, 4.0, 200.0);
        }
        assert_eq!(ctrl.current_k, 1);
    }

    #[test]
    fn magnitude_external_drafter_lifecycle() {
        let mut drafter = MagnitudeExternalDrafter::new(MockAneEngine, 2, 6, 128);
        drafter.prime(&[10, 20, 30], Some(31), Some(&[0.5, -0.25]));
        let props = drafter.propose().unwrap();
        assert_eq!(props, vec![32, 33, 34, 35]);

        drafter.observe(&[32, 33], 40, props.len(), Some(&[0.1, 0.2]), 1.8, 190.0);
        let next_props = drafter.propose().unwrap();
        assert_eq!(next_props[0], 41);
    }

    #[test]
    fn external_drafter_trims_history_resets_cleanly_and_handles_empty_state() {
        let mut drafter = MagnitudeExternalDrafter::new(MockAneEngine, 1, 8, 16);
        // Empty history proposes nothing without invoking the engine.
        assert!(drafter.propose().unwrap().is_empty());

        let long_prompt: Vec<u32> = (0..64).collect();
        drafter.prime(&long_prompt, Some(64), Some(&[1.0, 2.0]));
        assert_eq!(drafter.history.len(), 16);
        assert_eq!(drafter.history[0], 49);
        assert_eq!(*drafter.history.last().unwrap(), 64);

        let p = drafter.propose().unwrap();
        assert_eq!(p[0], 65);

        drafter.reset();
        assert!(drafter.history.is_empty());
        assert!(drafter.last_features.is_none());
        assert!(drafter.propose().unwrap().is_empty());
    }

    #[test]
    fn adaptive_controller_clamps_bounds_and_handles_expensive_draft_cost() {
        let mut ctrl = AneDraftController::new(0, 0);
        assert_eq!(ctrl.min_k, 1);
        assert_eq!(ctrl.max_k, 1);
        assert_eq!(ctrl.observe_round(0, 0, 0.0, 0.0), 1);

        // When draft latency dwarfs target verify latency, controller must shrink k down to min_k.
        let mut slow_draft = AneDraftController::new(1, 12);
        for _ in 0..10 {
            slow_draft.observe_round(6, 5, 500.0, 10.0);
        }
        assert_eq!(slow_draft.current_k, 1);
    }
}
