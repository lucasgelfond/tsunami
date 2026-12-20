//! Tsunami WebGPU WGSL shaders + Wasm/JS engine orchestration bindings.

use serde::{Deserialize, Serialize};
use tsunami_cache::{CacheStats, ExpertCache, StepResidency};
use tsunami_core::{ExpertId, HardwareProfile, ModelSpec};
use tsunami_gguf::{GgufHeader, RepackPlan};
use tsunami_scheduler::{ContinuousBatchScheduler, SeqId, StepBatch};

pub const SHADER_RMSNORM: &str = include_str!("../shaders/rmsnorm.wgsl");
pub const SHADER_ROPE: &str = include_str!("../shaders/rope.wgsl");
pub const SHADER_MATMUL_Q4_0: &str = include_str!("../shaders/matmul_q4_0.wgsl");
pub const SHADER_MOE_SLOT_MATMUL_Q4_0: &str = include_str!("../shaders/moe_slot_matmul_q4_0.wgsl");
pub const SHADER_ROUTER_TOPK: &str = include_str!("../shaders/router_topk.wgsl");
pub const SHADER_GQA_ATTENTION: &str = include_str!("../shaders/gqa_attention.wgsl");

/// Recommended slot budgets computed from the browser's `HardwareProfile` and `RepackPlan`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BudgetPlan {
    pub vram_expert_slots: usize,
    pub ram_expert_slots: usize,
    pub expert_slot_bytes: u64,
    pub kv_blocks: usize,
    pub fits_fully_resident: bool,
    pub estimated_cold_miss_ms: f64,
}

/// Compute VRAM/RAM expert slot counts from measured browser hardware & model size.
pub fn compute_budget(hw: &HardwareProfile, plan: &RepackPlan) -> BudgetPlan {
    let expert_slot_bytes = plan
        .experts
        .first()
        .map(|e| e.aligned_byte_len)
        .unwrap_or(0);

    let kv_reserve = (hw.vram_budget_bytes / 5).min(512 * 1024 * 1024);
    let usable_vram_for_experts = hw
        .vram_budget_bytes
        .saturating_sub(plan.resident_total_bytes)
        .saturating_sub(kv_reserve);

    let (vram_expert_slots, ram_expert_slots, fits_fully_resident) = if expert_slot_bytes == 0 {
        (0, 0, true)
    } else {
        let max_vram_slots = (usable_vram_for_experts / expert_slot_bytes) as usize;
        let total_experts = plan.experts.len();
        let fits = max_vram_slots >= total_experts;
        let vram_slots = max_vram_slots.clamp(8, total_experts.max(8));
        let ram_slots = if fits {
            0
        } else {
            ((hw.ram_budget_bytes / expert_slot_bytes) as usize).min(total_experts)
        };
        (vram_slots, ram_slots, fits)
    };

    let estimated_cold_miss_ms = if expert_slot_bytes == 0 || hw.measured_opfs_read_mb_s <= 0.0 {
        0.0
    } else {
        let mb = expert_slot_bytes as f64 / (1024.0 * 1024.0);
        (mb / hw.measured_opfs_read_mb_s) * 1000.0
    };

    BudgetPlan {
        vram_expert_slots,
        ram_expert_slots,
        expert_slot_bytes,
        kv_blocks: 256,
        fits_fully_resident,
        estimated_cold_miss_ms,
    }
}

/// Core stateful orchestrator shared between native tests and the `wasm32` browser runtime.
pub struct TsunamiRuntime {
    pub spec: ModelSpec,
    pub budget: BudgetPlan,
    pub cache: Option<ExpertCache>,
    pub scheduler: ContinuousBatchScheduler,
}

impl TsunamiRuntime {
    pub fn new(spec: ModelSpec, budget: BudgetPlan, max_batch_tokens: usize, max_active_seqs: usize) -> Self {
        let cache = if budget.vram_expert_slots > 0 {
            Some(ExpertCache::new(budget.vram_expert_slots, budget.ram_expert_slots))
        } else {
            None
        };
        let scheduler = ContinuousBatchScheduler::new(
            budget.kv_blocks,
            16,
            0,
            max_batch_tokens,
            max_active_seqs,
        );
        Self {
            spec,
            budget,
            cache,
            scheduler,
        }
    }

    pub fn add_request(&mut self, prompt_tokens: Vec<u32>, max_new_tokens: usize) -> SeqId {
        self.scheduler.add_request(prompt_tokens, max_new_tokens)
    }

    pub fn schedule_step(&mut self) -> StepBatch {
        self.scheduler.schedule_step()
    }

    pub fn resolve_experts(
        &mut self,
        active: &[ExpertId],
        prev: Option<&[ExpertId]>,
        next_block: Option<u16>,
        prefetch_budget: usize,
    ) -> Result<StepResidency, String> {
        let cache = self
            .cache
            .as_mut()
            .ok_or_else(|| "model has no routed MoE experts".to_string())?;
        cache.resolve_step(active, prev, next_block, prefetch_budget)
    }

    pub fn unpin_experts(&mut self) {
        if let Some(c) = &mut self.cache {
            c.unpin_all();
        }
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.as_ref().map(|c| c.stats.clone()).unwrap_or_default()
    }
}

pub fn shader_source(name: &str) -> Option<&'static str> {
    match name {
        "rmsnorm" => Some(SHADER_RMSNORM),
        "rope" => Some(SHADER_ROPE),
        "matmul_q4_0" => Some(SHADER_MATMUL_Q4_0),
        "moe_slot_matmul_q4_0" => Some(SHADER_MOE_SLOT_MATMUL_Q4_0),
        "router_topk" => Some(SHADER_ROUTER_TOPK),
        "gqa_attention" => Some(SHADER_GQA_ATTENTION),
        _ => None,
    }
}

/// Parse a GGUF header and return its JSON `RepackPlan` + `BudgetPlan`.
pub fn plan_from_gguf_header(header_bytes: &[u8], hw: &HardwareProfile) -> Result<(RepackPlan, BudgetPlan), String> {
    let header = GgufHeader::parse(header_bytes).map_err(|e| e.to_string())?;
    let plan = RepackPlan::from_gguf(&header);
    let budget = compute_budget(hw, &plan);
    Ok((plan, budget))
}

#[cfg(target_arch = "wasm32")]
pub mod wasm_api {
    use super::*;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub fn get_wgsl_shader(name: &str) -> Result<String, JsValue> {
        shader_source(name)
            .map(str::to_owned)
            .ok_or_else(|| JsValue::from_str(&format!("unknown shader: {name}")))
    }

    #[wasm_bindgen]
    pub fn plan_gguf_repack_json(header_bytes: &[u8], hw_json: &str) -> Result<String, JsValue> {
        let hw: HardwareProfile =
            serde_json::from_str(hw_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let (plan, budget) =
            plan_from_gguf_header(header_bytes, &hw).map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&serde_json::json!({ "plan": plan, "budget": budget }))
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen]
    pub struct WasmTsunamiEngine {
        inner: TsunamiRuntime,
    }

    #[wasm_bindgen]
    impl WasmTsunamiEngine {
        #[wasm_bindgen(constructor)]
        pub fn new(
            spec_json: &str,
            budget_json: &str,
            max_batch_tokens: usize,
            max_active_seqs: usize,
        ) -> Result<WasmTsunamiEngine, JsValue> {
            let spec: ModelSpec =
                serde_json::from_str(spec_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
            let budget: BudgetPlan =
                serde_json::from_str(budget_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
            Ok(Self {
                inner: TsunamiRuntime::new(spec, budget, max_batch_tokens, max_active_seqs),
            })
        }

        pub fn add_request(&mut self, prompt_tokens: &[u32], max_new_tokens: usize) -> u64 {
            self.inner.add_request(prompt_tokens.to_vec(), max_new_tokens)
        }

        pub fn schedule_step_json(&mut self) -> Result<String, JsValue> {
            serde_json::to_string(&self.inner.schedule_step())
                .map_err(|e| JsValue::from_str(&e.to_string()))
        }

        pub fn resolve_experts_json(
            &mut self,
            active_json: &str,
            prev_json: Option<String>,
            next_block: Option<u16>,
            prefetch_budget: usize,
        ) -> Result<String, JsValue> {
            let active: Vec<ExpertId> =
                serde_json::from_str(active_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
            let prev: Option<Vec<ExpertId>> = match prev_json {
                Some(s) => Some(serde_json::from_str(&s).map_err(|e| JsValue::from_str(&e.to_string()))?),
                None => None,
            };
            let res = self
                .inner
                .resolve_experts(&active, prev.as_deref(), next_block, prefetch_budget)
                .map_err(|e| JsValue::from_str(&e))?;
            serde_json::to_string(&res).map_err(|e| JsValue::from_str(&e.to_string()))
        }

        pub fn unpin_experts(&mut self) {
            self.inner.unpin_experts();
        }

        pub fn cache_stats_json(&self) -> Result<String, JsValue> {
            serde_json::to_string(&self.inner.cache_stats())
                .map_err(|e| JsValue::from_str(&e.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tsunami_core::{DType, quantize_q4_0};
    use tsunami_gguf::{MetadataValue, build_synthetic_gguf};

    #[test]
    fn end_to_end_gguf_budget_cache_and_scheduler_pipeline() {
        // Synthetic 2-layer, 8-expert MoE (Q4_0) -> RepackPlan -> BudgetPlan -> Runtime step
        let per_mat = 576usize; // 32x32 Q4_0
        let block_q = quantize_q4_0(&vec![0.1f32; 32 * 32]);
        assert_eq!(block_q.len(), per_mat);
        let stacked: Vec<u8> = (0..8).flat_map(|_| block_q.iter().copied()).collect();
        let router = vec![0u8; 32 * 8 * 4];

        let gguf = build_synthetic_gguf(
            &[
                ("general.architecture", MetadataValue::String("olmoe".into())),
                ("general.name", MetadataValue::String("olmoe-test".into())),
                ("olmoe.block_count", MetadataValue::U32(2)),
                ("olmoe.embedding_length", MetadataValue::U32(32)),
                ("olmoe.attention.head_count", MetadataValue::U32(4)),
                ("olmoe.expert_count", MetadataValue::U32(8)),
                ("olmoe.expert_used_count", MetadataValue::U32(2)),
                ("olmoe.expert_feed_forward_length", MetadataValue::U32(32)),
            ],
            &[
                ("blk.0.ffn_gate_inp.weight", &[32, 8], DType::F32, &router),
                ("blk.0.ffn_gate_exps.weight", &[32, 32, 8], DType::Q4_0, &stacked),
                ("blk.0.ffn_up_exps.weight", &[32, 32, 8], DType::Q4_0, &stacked),
                ("blk.0.ffn_down_exps.weight", &[32, 32, 8], DType::Q4_0, &stacked),
                ("blk.1.ffn_gate_inp.weight", &[32, 8], DType::F32, &router),
                ("blk.1.ffn_gate_exps.weight", &[32, 32, 8], DType::Q4_0, &stacked),
                ("blk.1.ffn_up_exps.weight", &[32, 32, 8], DType::Q4_0, &stacked),
                ("blk.1.ffn_down_exps.weight", &[32, 32, 8], DType::Q4_0, &stacked),
            ],
        );

        let hw = HardwareProfile {
            vram_budget_bytes: 64 * 1024, // force streaming: < 16 experts
            ram_budget_bytes: 64 * 1024,
            ..Default::default()
        };
        let (plan, budget) = plan_from_gguf_header(&gguf, &hw).unwrap();
        assert_eq!(plan.experts.len(), 16);
        assert!(budget.vram_expert_slots >= 8);

        let mut rt = TsunamiRuntime::new(plan.spec.clone(), budget, 32, 4);
        let s1 = rt.add_request(vec![1, 2, 3, 4, 5], 4);
        let s2 = rt.add_request(vec![1, 2, 3, 4, 9], 4);
        let batch = rt.schedule_step();
        assert_eq!(batch.steps.len(), 2);
        assert_eq!(batch.steps[0].seq_id, s1);
        assert_eq!(batch.steps[1].seq_id, s2);

        let res = rt
            .resolve_experts(&[ExpertId::new(0, 1), ExpertId::new(0, 3)], None, Some(1), 2)
            .unwrap();
        assert_eq!(res.slot_assignments.len(), 2);
        rt.unpin_experts();

        assert!(shader_source("moe_slot_matmul_q4_0").unwrap().contains("moe_gate_up_swiglu"));
    }
}
