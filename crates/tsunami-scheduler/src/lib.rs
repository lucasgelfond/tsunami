//! Continuous batching scheduler, paged KV block pool, content-hashed OPFS prefix cache,
//! and multi-token speculative / MTP draft verification.
//!
//! Why continuous batching in a browser tab?
//! 1. Multiple concurrent browser-tab agents (or parallel branches) share hot MoE experts,
//!    amortizing OPFS expert misses across all active sequences.
//! 2. Speculative / MTP verification runs `B = 1 + k` tokens per sequence in one forward
//!    pass, multiplying effective tok/s when bound by SSD/OPFS bandwidth.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};

pub type SeqId = u64;
pub type KvBlockId = u32;

/// Content hash identifying a canonical KV prefix block (survives page reload in OPFS).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrefixHash(pub u64);

/// FNV-1a 64-bit chained hash over `(parent_hash, tokens, kv_quant_tag)` for deterministic prefix keys.
pub fn hash_prefix_block(parent: PrefixHash, tokens: &[u32], kv_quant_tag: u32) -> PrefixHash {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ parent.0;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    h ^= kv_quant_tag as u64;
    h = h.wrapping_mul(PRIME);
    for &tok in tokens {
        h ^= tok as u64;
        h = h.wrapping_mul(PRIME);
    }
    PrefixHash(h)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixCheckpointEntry {
    pub hash: PrefixHash,
    pub block_tokens: Vec<u32>,
    pub opfs_offset: u64,
    pub byte_len: u64,
}

#[derive(Clone, Debug)]
struct KvBlock {
    ref_count: u32,
    prefix_hash: Option<PrefixHash>,
    last_used_step: u64,
}

/// Paged KV cache with reference-counted prefix sharing + OPFS checkpoint manifest.
pub struct KvBlockPool {
    block_size: usize,
    kv_quant_tag: u32,
    step: u64,
    blocks: Vec<KvBlock>,
    free_list: VecDeque<KvBlockId>,
    prefix_index: HashMap<PrefixHash, KvBlockId>,
    /// Blocks persisted in OPFS that can be restored without re-prefilling.
    opfs_checkpoints: HashMap<PrefixHash, PrefixCheckpointEntry>,
}

impl KvBlockPool {
    pub fn new(num_blocks: usize, block_size: usize, kv_quant_tag: u32) -> Self {
        let blocks = (0..num_blocks)
            .map(|_| KvBlock {
                ref_count: 0,
                prefix_hash: None,
                last_used_step: 0,
            })
            .collect();
        let free_list = (0..num_blocks as u32).collect();
        Self {
            block_size,
            kv_quant_tag,
            step: 0,
            blocks,
            free_list,
            prefix_index: HashMap::new(),
            opfs_checkpoints: HashMap::new(),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn register_opfs_checkpoint(&mut self, entry: PrefixCheckpointEntry) {
        self.opfs_checkpoints.insert(entry.hash, entry);
    }

    /// Match the longest prefix of `tokens` already cached in VRAM (or restorable from OPFS).
    /// Returns `(matched_vram_blocks, opfs_restores_needed, num_tokens_covered)`.
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
    ) -> (Vec<KvBlockId>, Vec<(PrefixCheckpointEntry, KvBlockId)>, usize) {
        self.step += 1;
        let mut matched_blocks = Vec::new();
        let mut opfs_restores = Vec::new();
        let mut parent = PrefixHash(0);
        let mut covered = 0usize;

        for chunk in tokens.chunks_exact(self.block_size) {
            let key = hash_prefix_block(parent, chunk, self.kv_quant_tag);
            if let Some(&blk_id) = self.prefix_index.get(&key) {
                let blk = &mut self.blocks[blk_id as usize];
                blk.ref_count += 1;
                blk.last_used_step = self.step;
                matched_blocks.push(blk_id);
                covered += self.block_size;
                parent = key;
            } else if let Some(ckpt) = self.opfs_checkpoints.get(&key).cloned() {
                if let Some(blk_id) = self.allocate_block() {
                    let blk = &mut self.blocks[blk_id as usize];
                    blk.prefix_hash = Some(key);
                    self.prefix_index.insert(key, blk_id);
                    matched_blocks.push(blk_id);
                    opfs_restores.push((ckpt, blk_id));
                    covered += self.block_size;
                    parent = key;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        (matched_blocks, opfs_restores, covered)
    }

    /// Allocate one KV block, reclaiming the least-recently-used unreferenced cached prefix block if needed.
    pub fn allocate_block(&mut self) -> Option<KvBlockId> {
        self.step += 1;
        if let Some(id) = self.free_list.pop_front() {
            let blk = &mut self.blocks[id as usize];
            blk.ref_count = 1;
            blk.prefix_hash = None;
            blk.last_used_step = self.step;
            return Some(id);
        }

        // Reclaim oldest zero-refcount prefix-cached block.
        let mut victim = None;
        let mut oldest = u64::MAX;
        for (idx, blk) in self.blocks.iter().enumerate() {
            if blk.ref_count == 0 && blk.last_used_step < oldest {
                oldest = blk.last_used_step;
                victim = Some(idx as KvBlockId);
            }
        }
        let id = victim?;
        let blk = &mut self.blocks[id as usize];
        if let Some(old_hash) = blk.prefix_hash.take() {
            self.prefix_index.remove(&old_hash);
        }
        blk.ref_count = 1;
        blk.last_used_step = self.step;
        Some(id)
    }

    /// Seal a newly filled full block into the in-memory content-hashed prefix index.
    pub fn seal_prefix_block(
        &mut self,
        blk_id: KvBlockId,
        parent: PrefixHash,
        block_tokens: &[u32],
    ) -> PrefixHash {
        let key = hash_prefix_block(parent, block_tokens, self.kv_quant_tag);
        let blk = &mut self.blocks[blk_id as usize];
        blk.prefix_hash = Some(key);
        self.prefix_index.insert(key, blk_id);
        key
    }

    /// Release all blocks owned by a finished sequence (blocks with a `prefix_hash` stay
    /// cached at `ref_count == 0` for instant reuse until evicted).
    pub fn release_blocks(&mut self, blocks: &[KvBlockId]) {
        for &id in blocks {
            let blk = &mut self.blocks[id as usize];
            blk.ref_count = blk.ref_count.saturating_sub(1);
            if blk.ref_count == 0 && blk.prefix_hash.is_none() {
                self.free_list.push_back(id);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeqPhase {
    Prefill,
    Decode,
    Finished,
}

#[derive(Clone, Debug)]
pub struct SequenceState {
    pub id: SeqId,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub prefill_cursor: usize,
    pub max_new_tokens: usize,
    pub phase: SeqPhase,
    pub kv_blocks: Vec<KvBlockId>,
    pub last_prefix_hash: PrefixHash,
    /// Optional speculative/MTP draft tokens queued for parallel verification.
    pub pending_draft_tokens: Vec<u32>,
}

/// One sequence's slice inside a continuously batched forward step.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScheduledSeqStep {
    pub seq_id: SeqId,
    pub input_tokens: Vec<u32>,
    pub start_pos: usize,
    pub kv_blocks: Vec<KvBlockId>,
    pub is_draft_verify: bool,
}

/// Unified batch emitted by the scheduler for one GPU forward pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepBatch {
    pub steps: Vec<ScheduledSeqStep>,
    pub total_tokens: usize,
    pub opfs_prefix_restores: Vec<(PrefixCheckpointEntry, KvBlockId)>,
}

/// Continuous batching scheduler for concurrent browser-tab agents + MTP/speculative verification.
pub struct ContinuousBatchScheduler {
    next_seq_id: SeqId,
    max_batch_tokens: usize,
    max_active_seqs: usize,
    sequences: BTreeMap<SeqId, SequenceState>,
    pending_restores: Vec<(PrefixCheckpointEntry, KvBlockId)>,
    pub kv_pool: KvBlockPool,
}

impl ContinuousBatchScheduler {
    pub fn new(
        num_kv_blocks: usize,
        block_size: usize,
        kv_quant_tag: u32,
        max_batch_tokens: usize,
        max_active_seqs: usize,
    ) -> Self {
        Self {
            next_seq_id: 1,
            max_batch_tokens,
            max_active_seqs,
            sequences: BTreeMap::new(),
            pending_restores: Vec::new(),
            kv_pool: KvBlockPool::new(num_kv_blocks, block_size, kv_quant_tag),
        }
    }

    /// Enqueue a new agent request, immediately matching any cached VRAM or OPFS KV prefix!
    pub fn add_request(&mut self, prompt_tokens: Vec<u32>, max_new_tokens: usize) -> SeqId {
        let id = self.next_seq_id;
        self.next_seq_id += 1;

        // Leave at least 1 token to run forward so we always produce logits for the first token.
        let match_len = prompt_tokens.len().saturating_sub(1);
        let (kv_blocks, restores, covered) = self.kv_pool.match_prefix(&prompt_tokens[..match_len]);
        self.pending_restores.extend(restores);

        let mut last_hash = PrefixHash(0);
        for chunk in prompt_tokens[..covered].chunks_exact(self.kv_pool.block_size()) {
            last_hash = hash_prefix_block(last_hash, chunk, self.kv_pool.kv_quant_tag);
        }

        self.sequences.insert(
            id,
            SequenceState {
                id,
                prompt_tokens,
                generated_tokens: Vec::new(),
                prefill_cursor: covered,
                max_new_tokens,
                phase: SeqPhase::Prefill,
                kv_blocks,
                last_prefix_hash: last_hash,
                pending_draft_tokens: Vec::new(),
            },
        );
        id
    }

    /// Attach speculative / MTP draft tokens to verify in parallel on the next decode step.
    pub fn queue_draft_tokens(&mut self, seq_id: SeqId, drafts: Vec<u32>) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.pending_draft_tokens = drafts;
        }
    }

    /// Build the next continuously-batched forward pass (mixing decode, draft-verify, and chunked prefill).
    pub fn schedule_step(&mut self) -> StepBatch {
        let mut steps = Vec::new();
        let mut token_budget = self.max_batch_tokens;
        let block_size = self.kv_pool.block_size();

        // Priority 1: Active decode & speculative-verify sequences (low latency + amortize expert I/O).
        let seq_ids: Vec<SeqId> = self.sequences.keys().copied().take(self.max_active_seqs).collect();
        for id in &seq_ids {
            if token_budget == 0 {
                break;
            }
            let seq = self.sequences.get_mut(id).unwrap();
            if seq.phase != SeqPhase::Decode {
                continue;
            }
            let last_tok = *seq
                .generated_tokens
                .last()
                .or_else(|| seq.prompt_tokens.last())
                .unwrap_or(&0);
            let mut input_tokens = vec![last_tok];
            let is_draft_verify = !seq.pending_draft_tokens.is_empty();
            if is_draft_verify {
                let take = seq.pending_draft_tokens.len().min(token_budget.saturating_sub(1));
                input_tokens.extend_from_slice(&seq.pending_draft_tokens[..take]);
            }
            let start_pos = seq.prompt_tokens.len() + seq.generated_tokens.len().saturating_sub(1);
            let needed_blocks = (start_pos + input_tokens.len()).div_ceil(block_size);
            while seq.kv_blocks.len() < needed_blocks {
                if let Some(blk) = self.kv_pool.allocate_block() {
                    seq.kv_blocks.push(blk);
                } else {
                    break;
                }
            }
            if seq.kv_blocks.len() < needed_blocks {
                continue;
            }
            token_budget = token_budget.saturating_sub(input_tokens.len());
            steps.push(ScheduledSeqStep {
                seq_id: *id,
                input_tokens,
                start_pos,
                kv_blocks: seq.kv_blocks.clone(),
                is_draft_verify,
            });
        }

        // Priority 2: Chunked prefill for waiting/prefilling sequences within remaining token budget.
        for id in &seq_ids {
            if token_budget == 0 {
                break;
            }
            let seq = self.sequences.get_mut(id).unwrap();
            if seq.phase != SeqPhase::Prefill {
                continue;
            }
            let remaining = seq.prompt_tokens.len().saturating_sub(seq.prefill_cursor);
            if remaining == 0 {
                seq.phase = SeqPhase::Decode;
                continue;
            }
            let chunk_len = remaining.min(token_budget);
            let start_pos = seq.prefill_cursor;
            let needed_blocks = (start_pos + chunk_len).div_ceil(block_size);
            while seq.kv_blocks.len() < needed_blocks {
                if let Some(blk) = self.kv_pool.allocate_block() {
                    seq.kv_blocks.push(blk);
                } else {
                    break;
                }
            }
            if seq.kv_blocks.len() < needed_blocks {
                continue;
            }
            let input_tokens = seq.prompt_tokens[start_pos..start_pos + chunk_len].to_vec();
            token_budget -= chunk_len;
            steps.push(ScheduledSeqStep {
                seq_id: *id,
                input_tokens,
                start_pos,
                kv_blocks: seq.kv_blocks.clone(),
                is_draft_verify: false,
            });
        }

        let total_tokens = steps.iter().map(|s| s.input_tokens.len()).sum();
        let opfs_prefix_restores = std::mem::take(&mut self.pending_restores);
        StepBatch {
            steps,
            total_tokens,
            opfs_prefix_restores,
        }
    }

    /// Commit accepted token(s) after a forward step completes (supports multi-token speculative accept).
    pub fn commit_tokens(&mut self, seq_id: SeqId, accepted_tokens: &[u32], eos_token: Option<u32>) {
        let block_size = self.kv_pool.block_size();
        let Some(seq) = self.sequences.get_mut(&seq_id) else {
            return;
        };
        seq.pending_draft_tokens.clear();

        if seq.phase == SeqPhase::Prefill {
            // Advance prefill cursor; seal any newly completed prompt blocks into the prefix cache.
            let prev_full = seq.prefill_cursor / block_size;
            seq.prefill_cursor = (seq.prefill_cursor + self.max_batch_tokens).min(seq.prompt_tokens.len());
            let now_full = seq.prefill_cursor / block_size;
            for b in prev_full..now_full {
                let start = b * block_size;
                let blk_id = seq.kv_blocks[b];
                seq.last_prefix_hash = self.kv_pool.seal_prefix_block(
                    blk_id,
                    seq.last_prefix_hash,
                    &seq.prompt_tokens[start..start + block_size],
                );
            }
            if seq.prefill_cursor >= seq.prompt_tokens.len() {
                seq.phase = SeqPhase::Decode;
                if let Some(&first) = accepted_tokens.first() {
                    seq.generated_tokens.push(first);
                }
            }
        } else {
            for &tok in accepted_tokens {
                seq.generated_tokens.push(tok);
                if eos_token == Some(tok) || seq.generated_tokens.len() >= seq.max_new_tokens {
                    seq.phase = SeqPhase::Finished;
                    break;
                }
            }
        }

        if seq.phase == SeqPhase::Finished {
            let released = seq.kv_blocks.clone();
            self.kv_pool.release_blocks(&released);
            self.sequences.remove(&seq_id);
        }
    }

    pub fn active_count(&self) -> usize {
        self.sequences.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_batching_prefix_sharing_and_speculative_verify() {
        let mut sched = ContinuousBatchScheduler::new(64, 4, 0, 16, 4);

        // Agent 1 with 9-token shared system prompt
        let sys_prompt = vec![10, 11, 12, 13, 14, 15, 16, 17, 99];
        let s1 = sched.add_request(sys_prompt.clone(), 4);
        let b1 = sched.schedule_step();
        assert_eq!(b1.total_tokens, 9);
        sched.commit_tokens(s1, &[100], None);

        // Agent 2 arrives with the SAME 8-token system prefix + different user token!
        let mut prompt2 = sys_prompt[..8].to_vec();
        prompt2.push(200);
        let s2 = sched.add_request(prompt2, 4);

        // Queue 3 speculative draft tokens on Agent 1 simultaneously with Agent 2's prefill!
        sched.queue_draft_tokens(s1, vec![101, 102, 103]);
        let b2 = sched.schedule_step();

        // Both agents run in one unified batch: Agent 1 verifies 4 tokens (1+3 drafts),
        // Agent 2 only prefills 1 uncached token (8 prefix tokens were a cache hit!).
        assert_eq!(b2.steps.len(), 2);
        assert!(b2.steps[0].is_draft_verify);
        assert_eq!(b2.steps[0].input_tokens, vec![100, 101, 102, 103]);
        assert_eq!(b2.steps[1].seq_id, s2);
        assert_eq!(b2.steps[1].start_pos, 8);
        assert_eq!(b2.steps[1].input_tokens, vec![200]);
    }

    #[test]
    fn kv_pool_oom_defers_gracefully_and_reclaims_lru_prefix_blocks() {
        // Tight pool: only 3 blocks of 4 tokens each (12 tokens total VRAM).
        let mut sched = ContinuousBatchScheduler::new(3, 4, 1, 16, 4);

        // Request 1 uses 2 blocks (8 prompt tokens -> 1 full prefix block + 1 partial block) and finishes on EOS.
        let s1 = sched.add_request(vec![1, 2, 3, 4, 5], 4);
        let b1 = sched.schedule_step();
        assert_eq!(b1.steps.len(), 1);
        sched.commit_tokens(s1, &[99], None); // seals prefix block [1,2,3,4], enters Decode
        sched.commit_tokens(s1, &[2], Some(2)); // EOS -> finishes and releases blocks (block 0 stays cached at ref_count=0)
        assert_eq!(sched.active_count(), 0);

        // Request 2 hits cached prefix [1,2,3,4], and Request 3 asks for a brand-new 8-token prompt.
        let s2 = sched.add_request(vec![1, 2, 3, 4, 6], 4);
        let s3 = sched.add_request(vec![10, 11, 12, 13, 14], 4);
        let b2 = sched.schedule_step();
        // s2 needs 2 blocks (1 shared + 1 new = 2); s3 needs 2 more blocks -> total 4 > pool(3),
        // so s3 must be gracefully deferred without panicking or corrupting s2!
        assert_eq!(b2.steps.len(), 1);
        assert_eq!(b2.steps[0].seq_id, s2);
        assert_eq!(b2.steps[0].start_pos, 4); // prefix hit!

        // Finish s2 -> frees blocks so s3 can now evict the LRU prefix block and run cleanly.
        sched.commit_tokens(s2, &[50], None);
        sched.commit_tokens(s2, &[2], Some(2));
        assert_eq!(sched.active_count(), 1);

        let b3 = sched.schedule_step();
        assert_eq!(b3.steps.len(), 1);
        assert_eq!(b3.steps[0].seq_id, s3);
        assert_eq!(b3.steps[0].input_tokens, vec![10, 11, 12, 13, 14]);
        sched.commit_tokens(s3, &[60], None);
        sched.commit_tokens(s3, &[2], Some(2));
        assert_eq!(sched.active_count(), 0);

        // Zero-leak check: every block in the pool must now have ref_count == 0 and be allocatable again.
        let mut allocated = Vec::new();
        for _ in 0..3 {
            allocated.push(sched.kv_pool.allocate_block().expect("all 3 blocks must be reclaimable"));
        }
        assert!(sched.kv_pool.allocate_block().is_none(), "pool of 3 blocks should now be exhausted");
        sched.kv_pool.release_blocks(&allocated);
    }

    #[test]
    fn opfs_prefix_checkpoint_restores_and_survives_eviction() {
        let mut sched = ContinuousBatchScheduler::new(4, 4, 7, 16, 4);
        let blk0 = [100u32, 101, 102, 103];
        let blk1 = [104u32, 105, 106, 107];
        let h0 = hash_prefix_block(PrefixHash(0), &blk0, 7);
        let h1 = hash_prefix_block(h0, &blk1, 7);
        sched.kv_pool.register_opfs_checkpoint(PrefixCheckpointEntry {
            hash: h0,
            block_tokens: blk0.to_vec(),
            opfs_offset: 0,
            byte_len: 4096,
        });
        sched.kv_pool.register_opfs_checkpoint(PrefixCheckpointEntry {
            hash: h1,
            block_tokens: blk1.to_vec(),
            opfs_offset: 4096,
            byte_len: 4096,
        });

        let mut prompt = Vec::new();
        prompt.extend_from_slice(&blk0);
        prompt.extend_from_slice(&blk1);
        prompt.push(999);

        let s1 = sched.add_request(prompt.clone(), 2);
        let batch = sched.schedule_step();
        assert_eq!(batch.opfs_prefix_restores.len(), 2);
        assert_eq!(batch.steps[0].seq_id, s1);
        assert_eq!(batch.steps[0].start_pos, 8);
        assert_eq!(batch.steps[0].input_tokens, vec![999]);

        // Second request sharing the same prefix hits VRAM directly (0 new OPFS restores).
        let s2 = sched.add_request(prompt, 2);
        let batch2 = sched.schedule_step();
        assert!(batch2.opfs_prefix_restores.is_empty());
        assert!(batch2.steps.iter().any(|st| st.seq_id == s2 && st.start_pos == 8));
    }

    #[test]
    fn chunked_prefill_seals_blocks_across_batches_and_handles_speculative_eos() {
        // max_batch_tokens = 4 forces a 9-token prompt across 3 prefill chunks (4 + 4 + 1).
        let mut sched = ContinuousBatchScheduler::new(16, 4, 0, 4, 4);
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        let s1 = sched.add_request(prompt.clone(), 8);

        let c1 = sched.schedule_step();
        assert_eq!(c1.steps[0].input_tokens, vec![1, 2, 3, 4]);
        sched.commit_tokens(s1, &[], None);

        let c2 = sched.schedule_step();
        assert_eq!(c2.steps[0].start_pos, 4);
        assert_eq!(c2.steps[0].input_tokens, vec![5, 6, 7, 8]);
        sched.commit_tokens(s1, &[], None);

        let c3 = sched.schedule_step();
        assert_eq!(c3.steps[0].start_pos, 8);
        assert_eq!(c3.steps[0].input_tokens, vec![9]);
        sched.commit_tokens(s1, &[42], None);

        // A new request with the same 8-token prefix must hit BOTH chunk-sealed blocks!
        let mut prompt2 = prompt[..8].to_vec();
        prompt2.push(77);
        let s2 = sched.add_request(prompt2, 2);

        // Speculative commit containing EOS in the middle stops generation early and frees s1.
        sched.queue_draft_tokens(s1, vec![43, 999, 44]);
        let dec = sched.schedule_step();
        assert_eq!(dec.steps[0].seq_id, s1);
        assert!(dec.steps[0].is_draft_verify);
        sched.commit_tokens(s1, &[43, 999, 44], Some(999));
        assert_eq!(sched.active_count(), 1); // s1 finished on EOS=999, s2 still active
        let b_s2 = sched.schedule_step();
        assert_eq!(b_s2.steps[0].seq_id, s2);
        assert_eq!(b_s2.steps[0].start_pos, 8);
    }
}
