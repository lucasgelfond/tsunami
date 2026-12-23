//! Tsunami <-> Magnitude modular integration crate.
//!
//! Lives 100% inside the Tsunami repository and consumes upstream Magnitude crates
//! (`magnitude-generation`, `magnitude-family-contracts`, `magnitude-artifacts`) via
//! Cargo dependencies — zero vendoring and zero ANE/WebNN/WebGPU code inside Magnitude.
//!
//! Provides:
//! 1. [`TsunamiAneExternalDrafter`]: implements `magnitude_generation::ExternalDrafter`
//!    so a Core ML Apple Neural Engine drafter (`tsunami_ane::CoreMlAneDrafter`) runs
//!    on separate silicon while Magnitude's `magnitude-executor` + MoE `experts/` bank
//!    + Metal GPU runs the target model with 100% of GPU VRAM intact.
//! 2. [`TsunamiDraftPlan`]: extracts a backend-neutral JSON execution plan directly
//!    from upstream `magnitude_family_contracts::DraftDefinition` so Tsunami's
//!    WebNN / WebGPU / ANE executors never have to re-define upstream model families.

pub use magnitude_generation::{ExternalDraftMethod, ExternalDraftSession, ExternalDrafter};

use magnitude_executor::FeatureRows;
use magnitude_family_contracts::{
    BlockAttention, BlockLayout, DraftDefinition, DraftMask, TapPoint,
};
use magnitude_generation::TokenId;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;
use tsunami_ane::{AneDraftController, SharedAneEngine};

/// Bridges any [`SharedAneEngine`] (e.g. `tsunami_ane::CoreMlAneDrafter`) directly into
/// Magnitude's `magnitude_generation::ExternalDrafter` seam (`head: false`, `Propose::Tokens`).
pub struct TsunamiAneExternalDrafter<E: SharedAneEngine> {
    identity: String,
    engine: Arc<E>,
    min_k: usize,
    max_k: usize,
    max_context_tokens: usize,
}

impl<E: SharedAneEngine + 'static> TsunamiAneExternalDrafter<E> {
    pub fn new(
        identity: impl Into<String>,
        engine: Arc<E>,
        min_k: usize,
        max_k: usize,
        max_context_tokens: usize,
    ) -> Self {
        let min_k = min_k.max(1);
        let max_k = max_k.max(min_k);
        Self {
            identity: identity.into(),
            engine,
            min_k,
            max_k,
            max_context_tokens: max_context_tokens.max(16),
        }
    }

    /// Build a `magnitude_generation::ExternalDraftMethod` ready to attach to `Generation`.
    pub fn into_method(self) -> Result<ExternalDraftMethod, String> {
        let proposals = self.max_k;
        ExternalDraftMethod::new(Arc::new(self), proposals)
    }
}

impl<E: SharedAneEngine + 'static> ExternalDrafter for TsunamiAneExternalDrafter<E> {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn wants_target_features(&self) -> bool {
        self.engine.wants_target_features()
    }

    fn create_session(&self) -> Result<Box<dyn ExternalDraftSession>, String> {
        Ok(Box::new(TsunamiAneSession {
            engine: Arc::clone(&self.engine),
            controller: AneDraftController::new(self.min_k, self.max_k),
            context: Vec::with_capacity(self.max_context_tokens.min(512)),
            last_feature_f32: Vec::new(),
            max_context_tokens: self.max_context_tokens,
            last_proposed: 0,
            last_draft_ms: 0.0,
            verify_start: None,
        }))
    }
}

struct TsunamiAneSession<E: SharedAneEngine> {
    engine: Arc<E>,
    controller: AneDraftController,
    context: Vec<u32>,
    last_feature_f32: Vec<f32>,
    max_context_tokens: usize,
    last_proposed: usize,
    last_draft_ms: f64,
    verify_start: Option<Instant>,
}

impl<E: SharedAneEngine> Clone for TsunamiAneSession<E> {
    fn clone(&self) -> Self {
        Self {
            engine: Arc::clone(&self.engine),
            controller: self.controller.clone(),
            context: self.context.clone(),
            last_feature_f32: self.last_feature_f32.clone(),
            max_context_tokens: self.max_context_tokens,
            last_proposed: self.last_proposed,
            last_draft_ms: self.last_draft_ms,
            verify_start: self.verify_start,
        }
    }
}

impl<E: SharedAneEngine> TsunamiAneSession<E> {
    fn trim_context(&mut self) {
        if self.context.len() > self.max_context_tokens {
            let drop_n = self.context.len() - self.max_context_tokens;
            self.context.drain(0..drop_n);
        }
    }

    fn capture_last_feature(&mut self, features: Option<&FeatureRows>) {
        let Some(rows) = features else {
            return;
        };
        let row_bytes = rows.row_bytes();
        let all = rows.bytes();
        let last_start = (rows.rows() - 1) * row_bytes;
        let last_row = &all[last_start..last_start + row_bytes];
        self.last_feature_f32.clear();
        if row_bytes % 4 == 0 {
            self.last_feature_f32.reserve(row_bytes / 4);
            for chunk in last_row.chunks_exact(4) {
                self.last_feature_f32
                    .push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
    }
}

impl<E: SharedAneEngine + 'static> ExternalDraftSession for TsunamiAneSession<E> {
    fn fork(&self) -> Box<dyn ExternalDraftSession> {
        Box::new(self.clone())
    }

    fn prime(
        &mut self,
        tokens: &[TokenId],
        next: Option<TokenId>,
        features: Option<&FeatureRows>,
    ) -> Result<(), String> {
        self.context.extend(tokens.iter().map(|t| t.0));
        if let Some(tok) = next {
            self.context.push(tok.0);
        }
        self.trim_context();
        self.capture_last_feature(features);
        Ok(())
    }

    fn propose(&mut self, max_proposals: usize) -> Result<Vec<TokenId>, String> {
        if self.context.is_empty() || max_proposals == 0 {
            self.last_proposed = 0;
            return Ok(Vec::new());
        }
        let k = self.controller.current_k.min(max_proposals);
        let feat = if self.engine.wants_target_features() && !self.last_feature_f32.is_empty() {
            Some(self.last_feature_f32.as_slice())
        } else {
            None
        };
        let t0 = Instant::now();
        let ids = self.engine.draft(&self.context, feat, k)?;
        self.last_draft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_proposed = ids.len();
        self.verify_start = Some(Instant::now());
        Ok(ids.into_iter().map(TokenId).collect())
    }

    fn observe(
        &mut self,
        accepted_drafts: &[TokenId],
        bonus: TokenId,
        features: Option<&FeatureRows>,
    ) -> Result<(), String> {
        let verify_ms = self
            .verify_start
            .take()
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(self.controller.ewma_verify_ms);
        if self.last_proposed > 0 {
            self.controller.observe_round(
                self.last_proposed,
                accepted_drafts.len(),
                self.last_draft_ms,
                verify_ms,
            );
            self.last_proposed = 0;
        }
        self.context.extend(accepted_drafts.iter().map(|t| t.0));
        self.context.push(bonus.0);
        self.trim_context();
        self.capture_last_feature(features);
        Ok(())
    }

    fn evict(&mut self) {
        self.context.clear();
        self.last_feature_f32.clear();
        self.last_proposed = 0;
        self.verify_start = None;
    }

    fn reclaimable(&self) -> u64 {
        (self.context.capacity() * std::mem::size_of::<u32>()
            + self.last_feature_f32.capacity() * std::mem::size_of::<f32>()) as u64
    }
}

// ============================================================================
// Upstream `magnitude-family-contracts` -> Tsunami execution plan bridge
// ============================================================================

/// Backend-neutral draft execution plan derived directly from upstream
/// `magnitude_family_contracts::DraftDefinition` (zero duplicated model definitions).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TsunamiDraftPlan {
    pub variant: String,
    pub block_size: usize,
    pub max_proposals: usize,
    pub mask_token_id: Option<u32>,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub target_tap_blocks: Vec<Option<(usize, usize)>>,
    pub anchor_first: bool,
    pub causal_block: bool,
    pub has_block_convolutions: bool,
}

impl TsunamiDraftPlan {
    /// Extract a Tsunami draft plan directly from an upstream Magnitude `DraftDefinition`.
    pub fn from_magnitude_draft(def: &DraftDefinition) -> Self {
        let anchor_first = matches!(def.layout, BlockLayout::AnchorFirst);
        let block_size = usize::try_from(def.block_size).unwrap_or(16);
        let max_proposals = usize::try_from(def.max_proposals()).unwrap_or(15);
        let mask_token_id = match &def.mask {
            DraftMask::Token(tok) => Some(tok.0),
            DraftMask::Learned(_) => None,
        };
        let hidden_size = def
            .output_norm
            .weight
            .shape
            .first()
            .copied()
            .and_then(|d| usize::try_from(d).ok())
            .unwrap_or(0);
        let target_tap_blocks = def
            .taps
            .iter()
            .map(|t| match t {
                TapPoint::Sublayer(idx) => {
                    Some((idx.block as usize, idx.sublayer as usize))
                }
                TapPoint::Exit => None,
            })
            .collect();
        let causal_block = def
            .block_attention
            .first()
            .is_some_and(|a| matches!(a, BlockAttention::Causal));
        Self {
            variant: def.method.variant().to_string(),
            block_size,
            max_proposals,
            mask_token_id,
            hidden_size,
            num_layers: def.blocks.len(),
            target_tap_blocks,
            anchor_first,
            causal_block,
            has_block_convolutions: def.convolutions.is_some(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_executor::FeatureSpan;
    use magnitude_generation::{
        Demand, FeatureReader, Method, MethodChoice, MethodRequirements, Propose, RequestId,
        SelectSpec, Verification,
    };

    struct MockAneEngine {
        wants_features: bool,
    }

    impl SharedAneEngine for MockAneEngine {
        fn wants_target_features(&self) -> bool {
            self.wants_features
        }

        fn draft(
            &self,
            context_tokens: &[u32],
            _target_features: Option<&[f32]>,
            k: usize,
        ) -> Result<Vec<u32>, String> {
            let last = *context_tokens.last().unwrap_or(&0);
            Ok((1..=k as u32).map(|i| last + i).collect())
        }
    }

    struct DummyReader;
    impl FeatureReader for DummyReader {
        fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
            FeatureRows::new(vec![0u8; span.count * 16].into(), span.count)
                .map_err(|e| e.to_string())
        }
    }

    #[test]
    fn tsunami_ane_drafter_plugs_into_magnitude_generation_with_zero_executor_head() {
        let method = TsunamiAneExternalDrafter::new(
            "tsunami-coreml-ane",
            Arc::new(MockAneEngine {
                wants_features: true,
            }),
            2,
            6,
            256,
        )
        .into_method()
        .unwrap();

        assert_eq!(method.identity(), "external:tsunami-coreml-ane:6");
        assert_eq!(method.capability(), MethodChoice::External { proposals: 6 });
        assert_eq!(
            method.requires(),
            MethodRequirements {
                prefill_demand: Demand::FEATURES,
                closing_demand: Demand::NONE,
                verify_demand: Demand::FEATURES,
                head: false,
            }
        );

        let mut state = method.create(None).unwrap();
        let mut reader = DummyReader;
        state
            .prime(
                RequestId(7),
                &[TokenId(10), TokenId(20)],
                Some(TokenId(30)),
                None,
                2,
                None,
                &mut reader,
            )
            .unwrap();

        let selects: Vec<_> = (1..=6)
            .map(|position| SelectSpec {
                sampling: magnitude_generation::Sampling::Greedy,
                seed: 0,
                position,
                domain: 0,
                mask: None,
                shaping: magnitude_generation::Shaping::default(),
                history: None,
            })
            .collect();
        match state.propose(RequestId(7), &selects) {
            Propose::Tokens { acceptable, front } => {
                assert_eq!(
                    acceptable,
                    vec![TokenId(31), TokenId(32), TokenId(33), TokenId(34)]
                );
                assert!(front.is_empty());
            }
            other => panic!("expected Propose::Tokens, got {other:?}"),
        }

        state
            .observe(
                RequestId(7),
                Verification {
                    inputs: &[
                        TokenId(30),
                        TokenId(31),
                        TokenId(32),
                        TokenId(33),
                        TokenId(34),
                    ],
                    accepted: 3,
                    next: TokenId(100),
                    features: None,
                },
                &mut reader,
            )
            .unwrap();

        match state.propose(RequestId(7), &selects) {
            Propose::Tokens { acceptable, .. } => assert_eq!(acceptable[0], TokenId(101)),
            other => panic!("expected Propose::Tokens, got {other:?}"),
        }
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn coreml_ane_drafter_satisfies_shared_engine_and_links_cleanly() {
        let err = tsunami_coreml::CoreMlAneDrafter::load(
            "/nonexistent/drafter.mlmodelc",
            &tsunami_coreml::CoreMlDrafterConfig::default(),
        );
        assert!(err.is_err());
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn real_coreml_ane_drafter_runs_through_magnitude_generation_method() {
        let model_path = "/Users/lucasgelfond/Projects/ios-moe/.build/ane-models/Qwen4-35B-A3B-DFlash2-Fused.mlmodelc";
        if !std::path::Path::new(model_path).exists() {
            return;
        }
        let ane = Arc::new(
            tsunami_coreml::CoreMlAneDrafter::load(
                model_path,
                &tsunami_coreml::CoreMlDrafterConfig::default(),
            )
            .expect("load real Core ML ANE drafter"),
        );
        let method = TsunamiAneExternalDrafter::new("qwen4-dflash2-ane", ane, 4, 8, 64)
            .into_method()
            .expect("build ExternalDraftMethod");
        assert!(!method.requires().head);
        assert_eq!(method.requires().verify_demand, Demand::FEATURES);

        let mut state = method.create(None).expect("create MethodState");
        struct RealFeatureReader;
        impl FeatureReader for RealFeatureReader {
            fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
                // 512 f32 target features per row
                let bytes = vec![0u8; span.count * 512 * 4];
                FeatureRows::new(bytes.into(), span.count).map_err(|e| e.to_string())
            }
        }
        let mut reader = RealFeatureReader;
        let prompt = [TokenId(101), TokenId(202), TokenId(303), TokenId(404)];
        state
            .prime(
                RequestId(1),
                &prompt,
                Some(TokenId(505)),
                None,
                4,
                None,
                &mut reader,
            )
            .expect("prime real ANE drafter");

        let selects: Vec<_> = (1..=8)
            .map(|position| SelectSpec {
                sampling: magnitude_generation::Sampling::Greedy,
                seed: 0,
                position,
                domain: 0,
                mask: None,
                shaping: magnitude_generation::Shaping::default(),
                history: None,
            })
            .collect();

        // Warmup
        for _ in 0..5 {
            let prop = state.propose(RequestId(1), &selects);
            assert!(matches!(prop, Propose::Tokens { .. }));
        }

        // Benchmark 50 real Core ML ANE proposals through Magnitude's MethodState trait!
        let iters = 50usize;
        let t0 = Instant::now();
        let mut last_len = 0usize;
        for _ in 0..iters {
            match state.propose(RequestId(1), &selects) {
                Propose::Tokens { acceptable, front } => {
                    assert!(front.is_empty());
                    assert!(!acceptable.is_empty());
                    last_len = acceptable.len();
                }
                other => panic!("expected Propose::Tokens, got {other:?}"),
            }
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
        println!(
            "[LIVE ANE -> MAGNITUDE] CoreMlAneDrafter via magnitude_generation::ExternalDraftMethod: avg_propose_ms={avg_ms:.3} ms (k={last_len}, iters={iters})"
        );
    }
}
