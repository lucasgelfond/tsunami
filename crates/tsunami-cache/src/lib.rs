//! 3-tier Expert Residency Manager (`VRAM slots -> Worker RAM ring -> OPFS`)
//! and lookahead expert route prefetcher.
//!
//! Key invariants:
//! - Every active step's experts are **pinned** in VRAM until the WebGPU pass finishes,
//!   so an eviction can never overwrite an in-flight slot.
//! - Eviction uses a frequency-weighted recency score (capturing the heavy power-law
//!   distribution of MoE routing) and demotes evicted hot experts into the RAM tier
//!   before dropping them back to OPFS.
//! - Lookahead prefetching learns `(layer, expert) -> (layer+1, expert)` co-activation
//!   transitions online and emits speculative `StorageToRam` / `StorageToVram` transfers
//!   to overlap OPFS worker I/O with GPU compute.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use tsunami_core::ExpertId;

pub type VramSlot = u32;
pub type RamSlot = u32;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferOp {
    /// Evict `evicted` from VRAM slot into warm RAM slot before overwriting VRAM.
    DemoteVramToRam {
        expert: ExpertId,
        from_vram: VramSlot,
        to_ram: RamSlot,
    },
    /// Promote an expert already cached in Worker RAM into a VRAM slot (fast, no OPFS read!).
    PromoteRamToVram {
        expert: ExpertId,
        from_ram: RamSlot,
        to_vram: VramSlot,
    },
    /// Cold miss: read contiguous expert bundle from OPFS into a VRAM slot via staging ring.
    LoadOpfsToVram {
        expert: ExpertId,
        to_vram: VramSlot,
    },
    /// Speculative prefetch: read upcoming layer's likely expert from OPFS into RAM tier.
    PrefetchOpfsToRam {
        expert: ExpertId,
        to_ram: RamSlot,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CacheStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub opfs_misses: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub evictions: u64,
}

impl CacheStats {
    pub fn total_lookups(&self) -> u64 {
        self.vram_hits + self.ram_hits + self.opfs_misses
    }

    pub fn vram_hit_rate(&self) -> f64 {
        let total = self.total_lookups();
        if total == 0 {
            0.0
        } else {
            self.vram_hits as f64 / total as f64
        }
    }
}

#[derive(Clone, Debug)]
struct SlotMeta {
    expert: ExpertId,
    last_tick: u64,
    freq: u32,
    pinned: bool,
    was_prefetched: bool,
}

/// Output of `resolve_step`: exact slot assignments for every requested expert + ordered transfers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepResidency {
    /// Map `(expert_id -> vram_slot)` to upload into the WGSL `slot_table` indirection buffer.
    pub slot_assignments: Vec<(ExpertId, VramSlot)>,
    /// Ordered transfers that must complete before dispatching the MoE compute pass.
    pub required_transfers: Vec<TransferOp>,
    /// Asynchronous prefetch ops for the *next* layer to overlap with current GPU compute.
    pub prefetch_transfers: Vec<TransferOp>,
}

/// 3-tier VRAM / RAM / OPFS expert residency directory.
pub struct ExpertCache {
    vram_capacity: usize,
    ram_capacity: usize,
    tick: u64,
    vram_slots: Vec<Option<SlotMeta>>,
    ram_slots: Vec<Option<SlotMeta>>,
    vram_index: HashMap<ExpertId, VramSlot>,
    ram_index: HashMap<ExpertId, RamSlot>,
    predictor: RoutePredictor,
    pub stats: CacheStats,
}

impl ExpertCache {
    pub fn new(vram_capacity: usize, ram_capacity: usize) -> Self {
        assert!(vram_capacity > 0, "VRAM slot pool must hold at least 1 expert");
        Self {
            vram_capacity,
            ram_capacity,
            tick: 0,
            vram_slots: vec![None; vram_capacity],
            ram_slots: vec![None; ram_capacity],
            vram_index: HashMap::new(),
            ram_index: HashMap::new(),
            predictor: RoutePredictor::default(),
            stats: CacheStats::default(),
        }
    }

    pub fn vram_capacity(&self) -> usize {
        self.vram_capacity
    }

    pub fn ram_capacity(&self) -> usize {
        self.ram_capacity
    }

    /// Release all VRAM pins after a layer's WebGPU compute pass has been submitted/completed.
    pub fn unpin_all(&mut self) {
        for slot in &mut self.vram_slots {
            if let Some(meta) = slot {
                meta.pinned = false;
            }
        }
    }

    /// Look up where an expert currently resides (if anywhere).
    pub fn vram_slot_of(&self, id: ExpertId) -> Option<VramSlot> {
        self.vram_index.get(&id).copied()
    }

    /// Resolve all experts needed for the current MoE block step, pinning them in VRAM,
    /// planning RAM/OPFS transfers for misses, and emitting lookahead prefetches for `next_block`.
    pub fn resolve_step(
        &mut self,
        active_experts: &[ExpertId],
        prev_block_experts: Option<&[ExpertId]>,
        next_block: Option<u16>,
        prefetch_budget: usize,
    ) -> Result<StepResidency, String> {
        self.tick += 1;

        // Deduplicate while preserving order.
        let mut unique = Vec::with_capacity(active_experts.len());
        let mut seen = HashSet::new();
        for &e in active_experts {
            if seen.insert(e) {
                unique.push(e);
            }
        }
        if unique.len() > self.vram_capacity {
            return Err(format!(
                "step requires {} distinct experts, exceeding VRAM slot pool ({})",
                unique.len(),
                self.vram_capacity
            ));
        }

        // Train online co-activation predictor from previous block -> current block.
        if let Some(prev) = prev_block_experts {
            self.predictor.observe(prev, &unique);
        }

        // First pin every requested expert that is already in VRAM so we never evict them.
        for &e in &unique {
            if let Some(&slot) = self.vram_index.get(&e) {
                if let Some(meta) = &mut self.vram_slots[slot as usize] {
                    meta.pinned = true;
                    meta.last_tick = self.tick;
                    meta.freq = meta.freq.saturating_add(1);
                }
            }
        }

        let mut required_transfers = Vec::new();
        let mut slot_assignments = Vec::with_capacity(unique.len());

        for &e in &unique {
            if let Some(&slot) = self.vram_index.get(&e) {
                self.stats.vram_hits += 1;
                slot_assignments.push((e, slot));
                continue;
            }

            let target_vram = self.allocate_vram_slot(&mut required_transfers)?;

            if let Some(ram_slot) = self.ram_index.remove(&e) {
                let ram_meta = self.ram_slots[ram_slot as usize].take();
                self.stats.ram_hits += 1;
                if ram_meta.as_ref().is_some_and(|m| m.was_prefetched) {
                    self.stats.prefetch_hits += 1;
                }
                required_transfers.push(TransferOp::PromoteRamToVram {
                    expert: e,
                    from_ram: ram_slot,
                    to_vram: target_vram,
                });
                self.vram_slots[target_vram as usize] = Some(SlotMeta {
                    expert: e,
                    last_tick: self.tick,
                    freq: ram_meta.map_or(2, |m| m.freq.saturating_add(1)),
                    pinned: true,
                    was_prefetched: false,
                });
            } else {
                self.stats.opfs_misses += 1;
                required_transfers.push(TransferOp::LoadOpfsToVram {
                    expert: e,
                    to_vram: target_vram,
                });
                self.vram_slots[target_vram as usize] = Some(SlotMeta {
                    expert: e,
                    last_tick: self.tick,
                    freq: 1,
                    pinned: true,
                    was_prefetched: false,
                });
            }

            self.vram_index.insert(e, target_vram);
            slot_assignments.push((e, target_vram));
        }

        // Lookahead prefetch into RAM tier for the upcoming MoE block.
        let mut prefetch_transfers = Vec::new();
        if let Some(next_blk) = next_block {
            if prefetch_budget > 0 && self.ram_capacity > 0 {
                let predicted = self.predictor.predict(&unique, next_blk, prefetch_budget);
                for cand in predicted {
                    if self.vram_index.contains_key(&cand) || self.ram_index.contains_key(&cand) {
                        continue;
                    }
                    if let Some(ram_slot) = self.allocate_ram_slot() {
                        self.ram_slots[ram_slot as usize] = Some(SlotMeta {
                            expert: cand,
                            last_tick: self.tick,
                            freq: 1,
                            pinned: false,
                            was_prefetched: true,
                        });
                        self.ram_index.insert(cand, ram_slot);
                        self.stats.prefetch_issued += 1;
                        prefetch_transfers.push(TransferOp::PrefetchOpfsToRam {
                            expert: cand,
                            to_ram: ram_slot,
                        });
                    }
                }
            }
        }

        Ok(StepResidency {
            slot_assignments,
            required_transfers,
            prefetch_transfers,
        })
    }

    fn allocate_vram_slot(&mut self, ops: &mut Vec<TransferOp>) -> Result<VramSlot, String> {
        if let Some(idx) = self.vram_slots.iter().position(Option::is_none) {
            return Ok(idx as VramSlot);
        }

        // Pick unpinned victim with lowest frequency-weighted recency score.
        let mut best_idx = None;
        let mut best_score = u64::MAX;
        for (idx, slot) in self.vram_slots.iter().enumerate() {
            if let Some(meta) = slot {
                if meta.pinned {
                    continue;
                }
                let age = self.tick.saturating_sub(meta.last_tick);
                // Higher freq resists eviction; older age accelerates eviction.
                let score = (meta.freq as u64).saturating_mul(16).saturating_sub(age.min(meta.freq as u64 * 16))
                    + meta.last_tick;
                if score < best_score {
                    best_score = score;
                    best_idx = Some(idx);
                }
            }
        }

        let victim_idx = best_idx.ok_or_else(|| "all VRAM expert slots are pinned".to_string())?;
        let victim = self.vram_slots[victim_idx].take().unwrap();
        self.vram_index.remove(&victim.expert);
        self.stats.evictions += 1;

        // Demote hot victim to RAM tier if RAM is configured and victim has been reused.
        if self.ram_capacity > 0 && victim.freq >= 2 {
            if let Some(ram_slot) = self.allocate_ram_slot() {
                ops.push(TransferOp::DemoteVramToRam {
                    expert: victim.expert,
                    from_vram: victim_idx as VramSlot,
                    to_ram: ram_slot,
                });
                self.ram_slots[ram_slot as usize] = Some(SlotMeta {
                    expert: victim.expert,
                    last_tick: victim.last_tick,
                    freq: victim.freq,
                    pinned: false,
                    was_prefetched: false,
                });
                self.ram_index.insert(victim.expert, ram_slot);
            }
        }

        Ok(victim_idx as VramSlot)
    }

    fn allocate_ram_slot(&mut self) -> Option<RamSlot> {
        if self.ram_capacity == 0 {
            return None;
        }
        if let Some(idx) = self.ram_slots.iter().position(Option::is_none) {
            return Some(idx as RamSlot);
        }
        let mut victim_idx = 0usize;
        let mut oldest = u64::MAX;
        for (idx, slot) in self.ram_slots.iter().enumerate() {
            if let Some(meta) = slot {
                if meta.last_tick < oldest {
                    oldest = meta.last_tick;
                    victim_idx = idx;
                }
            }
        }
        if let Some(old) = self.ram_slots[victim_idx].take() {
            self.ram_index.remove(&old.expert);
        }
        Some(victim_idx as RamSlot)
    }
}

/// Online Markov / co-activation predictor mapping layer-L experts -> likely layer-(L+1) experts.
#[derive(Default)]
struct RoutePredictor {
    counts: HashMap<(ExpertId, ExpertId), u32>,
}

impl RoutePredictor {
    fn observe(&mut self, prev: &[ExpertId], curr: &[ExpertId]) {
        for &p in prev {
            for &c in curr {
                *self.counts.entry((p, c)).or_insert(0) += 1;
            }
        }
    }

    fn predict(&self, curr: &[ExpertId], next_block: u16, limit: usize) -> Vec<ExpertId> {
        let mut scores: HashMap<ExpertId, u32> = HashMap::new();
        for &(p, c) in self.counts.keys() {
            if c.block == next_block && curr.contains(&p) {
                *scores.entry(c).or_insert(0) += self.counts[&(p, c)];
            }
        }
        let mut ranked: Vec<(ExpertId, u32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.into_iter().take(limit).map(|(e, _)| e).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_tier_cache_promotes_prefetches_and_respects_pins() {
        let mut cache = ExpertCache::new(4, 4);
        let l0 = [ExpertId::new(0, 1), ExpertId::new(0, 2)];
        let l1 = [ExpertId::new(1, 5), ExpertId::new(1, 6)];

        // Token 1: cold misses at layer 0 and layer 1
        let r0 = cache.resolve_step(&l0, None, Some(1), 2).unwrap();
        assert_eq!(r0.required_transfers.len(), 2);
        cache.unpin_all();

        let r1 = cache.resolve_step(&l1, Some(&l0), None, 0).unwrap();
        assert_eq!(r1.required_transfers.len(), 2);
        cache.unpin_all();

        // Force eviction of layer 1 experts by loading 4 other experts
        let other = [
            ExpertId::new(2, 0),
            ExpertId::new(2, 1),
            ExpertId::new(2, 2),
            ExpertId::new(2, 3),
        ];
        cache.resolve_step(&other, None, None, 0).unwrap();
        cache.unpin_all();

        // Token 2: layer 0 now predicts layer 1 experts (1,5) and (1,6) into RAM!
        let r0_again = cache.resolve_step(&l0, None, Some(1), 2).unwrap();
        assert_eq!(r0_again.prefetch_transfers.len(), 2);
        cache.unpin_all();

        // Layer 1 should now hit RAM (prefetch hits!) instead of OPFS!
        let r1_again = cache.resolve_step(&l1, Some(&l0), None, 0).unwrap();
        assert!(r1_again
            .required_transfers
            .iter()
            .all(|op| matches!(op, TransferOp::PromoteRamToVram { .. })));
        assert_eq!(cache.stats.prefetch_hits, 2);
    }

    #[test]
    fn rejects_step_exceeding_vram_capacity_and_all_pinned_pressure() {
        let mut cache = ExpertCache::new(2, 2);

        // Exceeding total VRAM capacity in one step must fail cleanly without mutating slots.
        let too_many = [ExpertId::new(0, 0), ExpertId::new(0, 1), ExpertId::new(0, 2)];
        let err = cache.resolve_step(&too_many, None, None, 0).unwrap_err();
        assert!(err.contains("exceeding VRAM slot pool"));
        assert_eq!(cache.stats.total_lookups(), 0);

        // Pin all 2 VRAM slots, then request a 3rd without calling `unpin_all()`.
        cache
            .resolve_step(&[ExpertId::new(0, 0), ExpertId::new(0, 1)], None, None, 0)
            .unwrap();
        let pin_err = cache
            .resolve_step(&[ExpertId::new(0, 2)], None, None, 0)
            .unwrap_err();
        assert!(pin_err.contains("pinned"));
        // Existing pinned experts must remain intact in VRAM.
        assert!(cache.vram_slot_of(ExpertId::new(0, 0)).is_some());
        assert!(cache.vram_slot_of(ExpertId::new(0, 1)).is_some());
    }

    #[test]
    fn deduplicates_step_experts_and_supports_zero_ram_tier() {
        let mut cache = ExpertCache::new(2, 0);
        let dup = [
            ExpertId::new(0, 3),
            ExpertId::new(0, 3),
            ExpertId::new(0, 7),
            ExpertId::new(0, 3),
        ];
        let res = cache.resolve_step(&dup, None, Some(1), 4).unwrap();
        assert_eq!(res.slot_assignments.len(), 2);
        assert_eq!(res.required_transfers.len(), 2);
        assert!(res.prefetch_transfers.is_empty());
        cache.unpin_all();

        // Re-touch expert (0,3) so freq >= 2, then evict; with ram_capacity=0, no DemoteVramToRam is emitted.
        cache.resolve_step(&[ExpertId::new(0, 3)], None, None, 0).unwrap();
        cache.unpin_all();
        let evict_res = cache
            .resolve_step(&[ExpertId::new(1, 0), ExpertId::new(1, 1)], None, None, 0)
            .unwrap();
        assert!(!evict_res
            .required_transfers
            .iter()
            .any(|op| matches!(op, TransferOp::DemoteVramToRam { .. })));
        assert_eq!(cache.stats.evictions, 2);
    }

    #[test]
    fn zipf_pressure_thrash_preserves_invariants_and_demotes_hot_experts() {
        let mut cache = ExpertCache::new(5, 4);
        let hot = [ExpertId::new(0, 0), ExpertId::new(0, 1)];
        let mut demotions = 0usize;

        for step in 0u16..200 {
            let phase = (step / 25) % 2;
            let warm_a = ExpertId::new(0, 2 + phase * 2);
            let warm_b = ExpertId::new(0, 3 + phase * 2);
            let cold = ExpertId::new((step % 6) + 1, (step * 7) % 16);
            let req = [hot[0], hot[1], warm_a, warm_b, cold];
            let res = cache.resolve_step(&req, None, Some(1), 2).unwrap();
            for op in &res.required_transfers {
                if matches!(op, TransferOp::DemoteVramToRam { .. }) {
                    demotions += 1;
                }
            }
            // Every requested expert must now have a distinct valid VRAM slot.
            let mut used = HashSet::new();
            for &(e, slot) in &res.slot_assignments {
                assert!((slot as usize) < cache.vram_capacity());
                assert_eq!(cache.vram_slot_of(e), Some(slot));
                assert!(used.insert(slot), "duplicate VRAM slot assigned in one step");
            }
            cache.unpin_all();
        }

        // Verify internal index <-> slot table bijection after heavy thrashing.
        let occupied = cache.vram_slots.iter().filter(|s| s.is_some()).count();
        assert_eq!(occupied, cache.vram_index.len());
        assert!(cache.stats.evictions > 50);
        assert!(
            cache.stats.vram_hit_rate() > 0.45,
            "expected hot experts to stay resident in VRAM, hit rate={}",
            cache.stats.vram_hit_rate()
        );
        assert!(demotions > 0, "expected warm victims to demote into RAM tier");
    }
}
