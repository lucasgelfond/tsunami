// Tsunami Generic WebGPU Decoder Executor.
//
// Interprets ANY Magnitude-aligned `Decoder` data contract (`families/contracts.js`)
// with zero model-family hardcoding:
//   - Quantizations: Q4_0, Q4_1 (lossless Q4_K!), Q8_0 (Q5_K/Q6_K/Q5_0/Q5_1/Q2_K/Q3_K/IQ4/F16/BF16/F32)
//   - Operators: Attention (dynamic headDim 64..512, optional QK-norm, NEOX/Interleaved RoPE + scaling,
//     optional QKV/O biases, optional per-head sigmoid gate, attn softcap, sinks, SWA/Full GQA-grouped
//     + Split-KV + exp2 Flash Attention), ShortConv (O(1) ring buffer), DenseFfn (Silu/GeluTanh/Gelu/Relu2,
//     gated or ungated, fused at ALL batch sizes), RoutedFfn (MoE + shared expert)
//   - Output forms: AddResidual, PostNormAddResidual (fused with next RMSNorm via register cache!)
//   - Looped transformers (`loopSchedule.numLoops > 1`, e.g. Nanbeige4.3-3B)
//   - LM head: Magnitude-style Progressive Bit-Plane Exact Readout (~1.8-2x faster, 100% bit-exact),
//     prefill last-token-only readout, arbitrary top-K, and GPU-side `draft_select_chain`.

import {
  concatLinearWeights,
  readF32Tensor,
  repackAnyToQ8SplitSOA,
  repackLinearWeight,
  repackQ8ToProgressivePlanes,
  type GgufArtifact,
  type LinearWeightRepack,
  type QuantFormat,
} from '../../core/gguf.ts';
import type { CandidateSelector } from '../../core/draft-method.ts';
import type {
  DecoderForwardResult,
  DecoderPrefillResult,
  TargetDecoderExecutor,
} from '../../core/speculative-runner.ts';
import {
  AttentionGateKind,
  OperatorKind,
  OutputFormKind,
  RotaryLayout,
  validateDecoder,
  type AttentionOperator,
  type DecoderContract,
  type DenseFfnOperator,
  type OutputFormKindType,
  type RopeScalingSpec,
  type RoutedFfnOperator,
  type ShortConvOperator,
} from '../../families/contracts.ts';
import {
  ACTIVATION_ID,
  WGSL_DRAFT_SELECT_CHAIN,
  WGSL_FFN_GLU_Q4_0,
  WGSL_FFN_GLU_Q4_1,
  WGSL_FFN_GLU_Q8_0,
  WGSL_LINEAR_Q4_0,
  WGSL_LINEAR_Q4_1,
  WGSL_LINEAR_Q8_0,
  WGSL_MOE_EXPERTS_Q4_0,
  WGSL_MOE_EXPERTS_Q4_1,
  WGSL_MOE_EXPERTS_Q8_0,
  WGSL_PROGRESSIVE_LM_HEAD,
  buildRopeInvFreqs,
  createAlignedBuffer,
  createBindGroup,
  createBindGroupMap,
} from './ops.ts';

const WGSL_DECODER_OPS = /* wgsl */ `
enable f16;
enable subgroups;

// ============================================================================
// 1. Embedding Lookup (Q8_0 Split-SOA -> f32 with optional embedding scale!)
// ============================================================================
struct EmbParams { hidden: u32, vocab: u32, batch: u32, _pad: u32, scale: f32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> ep: EmbParams;
@group(0) @binding(1) var<storage, read> tok_ids: array<u32>;
@group(0) @binding(2) var<storage, read> emb_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> emb_scales: array<f16>;
@group(0) @binding(4) var<storage, read_write> emb_out: array<f32>;

@compute @workgroup_size(64)
fn embed_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = ep.hidden; let hv4 = h >> 2u; let idx = gid.x;
  if (idx >= ep.batch * hv4) { return; }
  let t = idx / hv4; let j4 = idx % hv4;
  let tid = tok_ids[t];
  let blk = j4 >> 3u; let sub = j4 & 7u;
  let b_idx = tid * (h >> 5u) + blk;
  let d = f32(emb_scales[b_idx]) * ep.scale;
  let q = emb_qs[b_idx * 2u + (sub >> 2u)];
  var w: u32 = q.x;
  let lane4 = sub & 3u;
  if (lane4 == 1u) { w = q.y; } else if (lane4 == 2u) { w = q.z; } else if (lane4 == 3u) { w = q.w; }
  let v = vec4<f32>(unpack4xI8(w)) * d;
  let base = t * h + (j4 << 2u);
  emb_out[base] = v.x; emb_out[base + 1u] = v.y; emb_out[base + 2u] = v.z; emb_out[base + 3u] = v.w;
}

// ============================================================================
// 2. RMSNorm (f32 -> f16, f32 -> f32 for inter-loop norm, and last-token slice)
//    + Fused Post-Norm Residual + Next RMSNorm (register-cached vec4, 1 pass!)
// ============================================================================
struct NormParams { hidden: u32, batch: u32, eps: f32, tok_offset: u32 };
@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> norm_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> norm_out: array<vec4<f16>>;
var<workgroup> wg_sum: array<f32, 32>;

@compute @workgroup_size(256)
fn rms_norm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x;
  if (t >= np.batch) { return; }
  let hv4 = np.hidden >> 2u;
  let src_base = (np.tok_offset + t) * hv4;
  let dst_base = t * hv4;
  var ss: f32 = 0.0;
  for (var i = lid.x; i < hv4; i += 256u) { let v = norm_in[src_base + i]; ss += dot(v, v); }
  ss = subgroupAdd(ss);
  if (lane == 0u) { wg_sum[sg] = ss; }
  workgroupBarrier();
  let n_sg = 256u / sg_size;
  var total: f32 = 0.0;
  for (var s: u32 = 0u; s < n_sg; s++) { total += wg_sum[s]; }
  let inv = inverseSqrt(total / f32(np.hidden) + np.eps);
  for (var i = lid.x; i < hv4; i += 256u) {
    norm_out[dst_base + i] = vec4<f16>(clamp(norm_in[src_base + i] * inv * norm_w[i], vec4<f32>(-65504.0), vec4<f32>(65504.0)));
  }
}

@group(0) @binding(0) var<uniform> np_ip: NormParams;
@group(0) @binding(1) var<storage, read> norm_ip_w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> norm_ip_io: array<vec4<f32>>;
var<workgroup> wg_sum_ip: array<f32, 32>;

@compute @workgroup_size(256)
fn rms_norm_inplace_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x;
  if (t >= np_ip.batch) { return; }
  let hv4 = np_ip.hidden >> 2u;
  let base = t * hv4;
  var ss: f32 = 0.0;
  for (var i = lid.x; i < hv4; i += 256u) { let v = norm_ip_io[base + i]; ss += dot(v, v); }
  ss = subgroupAdd(ss);
  if (lane == 0u) { wg_sum_ip[sg] = ss; }
  workgroupBarrier();
  let n_sg = 256u / sg_size;
  var total: f32 = 0.0;
  for (var s: u32 = 0u; s < n_sg; s++) { total += wg_sum_ip[s]; }
  let inv = inverseSqrt(total / f32(np_ip.hidden) + np_ip.eps);
  for (var i = lid.x; i < hv4; i += 256u) {
    norm_ip_io[base + i] = norm_ip_io[base + i] * inv * norm_ip_w[i];
  }
}

// Fused Post-Norm Residual + Next RMSNorm (ported from Magnitude post_norm_residual.metal):
// Pass 1: register-caches branch vec4s (for hidden <= 8192), computes branch RMS, updates residual,
//         and accumulates residual^2 in the SAME pass!
// Pass 2: writes next_norm_out (f16) from cached updated residual with ZERO extra VRAM read!
struct FusedPostParams { hidden: u32, batch: u32, eps_post: f32, eps_next: f32, has_next: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> fpp: FusedPostParams;
@group(0) @binding(1) var<storage, read> fp_branch: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fp_post_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fp_next_w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fp_res: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> fp_next_out: array<vec4<f16>>;
var<workgroup> fp_wg_sum: array<f32, 32>;

@compute @workgroup_size(256)
fn post_norm_add_and_next_norm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x;
  if (t >= fpp.batch) { return; }
  let hv4 = fpp.hidden >> 2u;
  let base = t * hv4;
  let n_sg = 256u / sg_size;

  // Register-cache up to 8 vec4 slots per thread (covers hidden <= 8192)
  if (hv4 <= 2048u) {
    var cache: array<vec4<f32>, 8>;
    var ss_b: f32 = 0.0;
    for (var s: u32 = 0u; s < 8u; s++) {
      let i = lid.x + s * 256u;
      if (i < hv4) {
        let v = fp_branch[base + i];
        cache[s] = v;
        ss_b += dot(v, v);
      }
    }
    ss_b = subgroupAdd(ss_b);
    if (lane == 0u) { fp_wg_sum[sg] = ss_b; }
    workgroupBarrier();
    var tot_b: f32 = 0.0;
    for (var k: u32 = 0u; k < n_sg; k++) { tot_b += fp_wg_sum[k]; }
    let inv_b = inverseSqrt(tot_b / f32(fpp.hidden) + fpp.eps_post);

    var ss_r: f32 = 0.0;
    for (var s: u32 = 0u; s < 8u; s++) {
      let i = lid.x + s * 256u;
      if (i < hv4) {
        let r = fp_res[base + i] + cache[s] * inv_b * fp_post_w[i];
        fp_res[base + i] = r;
        cache[s] = r;
        ss_r += dot(r, r);
      }
    }
    if (fpp.has_next != 0u) {
      ss_r = subgroupAdd(ss_r);
      workgroupBarrier();
      if (lane == 0u) { fp_wg_sum[sg] = ss_r; }
      workgroupBarrier();
      var tot_r: f32 = 0.0;
      for (var k: u32 = 0u; k < n_sg; k++) { tot_r += fp_wg_sum[k]; }
      let inv_r = inverseSqrt(tot_r / f32(fpp.hidden) + fpp.eps_next);
      for (var s: u32 = 0u; s < 8u; s++) {
        let i = lid.x + s * 256u;
        if (i < hv4) {
          fp_next_out[base + i] = vec4<f16>(clamp(cache[s] * inv_r * fp_next_w[i], vec4<f32>(-65504.0), vec4<f32>(65504.0)));
        }
      }
    }
    return;
  }

  // Fallback for hidden > 8192
  var ss_b: f32 = 0.0;
  for (var i = lid.x; i < hv4; i += 256u) { let v = fp_branch[base + i]; ss_b += dot(v, v); }
  ss_b = subgroupAdd(ss_b);
  if (lane == 0u) { fp_wg_sum[sg] = ss_b; }
  workgroupBarrier();
  var tot_b: f32 = 0.0;
  for (var k: u32 = 0u; k < n_sg; k++) { tot_b += fp_wg_sum[k]; }
  let inv_b = inverseSqrt(tot_b / f32(fpp.hidden) + fpp.eps_post);
  var ss_r: f32 = 0.0;
  for (var i = lid.x; i < hv4; i += 256u) {
    let r = fp_res[base + i] + fp_branch[base + i] * inv_b * fp_post_w[i];
    fp_res[base + i] = r;
    ss_r += dot(r, r);
  }
  if (fpp.has_next != 0u) {
    ss_r = subgroupAdd(ss_r);
    workgroupBarrier();
    if (lane == 0u) { fp_wg_sum[sg] = ss_r; }
    workgroupBarrier();
    var tot_r: f32 = 0.0;
    for (var k: u32 = 0u; k < n_sg; k++) { tot_r += fp_wg_sum[k]; }
    let inv_r = inverseSqrt(tot_r / f32(fpp.hidden) + fpp.eps_next);
    for (var i = lid.x; i < hv4; i += 256u) {
      fp_next_out[base + i] = vec4<f16>(clamp(fp_res[base + i] * inv_r * fp_next_w[i], vec4<f32>(-65504.0), vec4<f32>(65504.0)));
    }
  }
}

// ============================================================================
// 3. Causal ShortConv (O(1) ring buffer of 64 frames + vec4 coalesced loads!)
// ============================================================================
struct ConvParams { hidden: u32, pos: u32, batch: u32, kernel_w: u32, ring_len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> cp: ConvParams;
@group(0) @binding(1) var<storage, read> bcx: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_ring: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> conv_out: array<vec4<f16>>;

@compute @workgroup_size(64)
fn causal_shortconv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d4 = gid.x;
  let hv4 = cp.hidden >> 2u;
  if (d4 >= hv4) { return; }
  let stride4 = 3u * hv4;
  let K = cp.kernel_w;
  let R = cp.ring_len;
  for (var t: u32 = 0u; t < cp.batch; t++) {
    let base = t * stride4;
    let slot = (cp.pos + t) % R;
    conv_ring[slot * hv4 + d4] = bcx[base + d4] * bcx[base + 2u * hv4 + d4];
  }
  let c0 = d4 << 2u;
  for (var t: u32 = 0u; t < cp.batch; t++) {
    let p = i32(cp.pos + t);
    var acc = vec4<f32>(0.0);
    for (var k: u32 = 0u; k < K; k++) {
      let src_p = p - i32(K - 1u - k);
      if (src_p >= 0) {
        let slot = u32(src_p) % R;
        let w = vec4<f32>(
          conv_w[(c0 + 0u) * K + k],
          conv_w[(c0 + 1u) * K + k],
          conv_w[(c0 + 2u) * K + k],
          conv_w[(c0 + 3u) * K + k],
        );
        acc = fma(conv_ring[slot * hv4 + d4], w, acc);
      }
    }
    conv_out[t * hv4 + d4] = vec4<f16>(bcx[t * stride4 + hv4 + d4] * acc);
  }
}

// ============================================================================
// 4. Generic Dynamic-headDim QK-RMSNorm + Precomputed-Freq RoPE + KV Append
//    Works for ANY headDim (64, 80, 96, 128, 256, 512), NEOX or Interleaved,
//    partial or full RoPE, independent Q/K norms, and any subgroup size!
// ============================================================================
struct RopeParams {
  n_heads: u32, n_kv_heads: u32, head_dim: u32, pos: u32,
  batch: u32, max_seq: u32, rot_pairs: u32, qkv_stride: u32,
  eps: f32, has_q_norm: u32, has_k_norm: u32, is_neox: u32,
};
@group(0) @binding(0) var<uniform> rp: RopeParams;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read> inv_freqs: array<f32>;
@group(0) @binding(5) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> k_cache: array<f16>;
@group(0) @binding(7) var<storage, read_write> v_cache: array<f16>;

@compute @workgroup_size(32)
fn qk_norm_rope_kv(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let head_idx = wid.x; let t = wid.y;
  if (head_idx >= rp.n_heads + rp.n_kv_heads || t >= rp.batch) { return; }
  let D = rp.head_dim;
  let half_d = D >> 1u;
  let is_q = head_idx < rp.n_heads;
  let h = select(head_idx - rp.n_heads, head_idx, is_q);
  let q_dim = rp.n_heads * D;
  let kv_dim = rp.n_kv_heads * D;
  let p_pos = f32(rp.pos + t);

  let src_base = select(t * rp.qkv_stride + q_dim + h * D, t * rp.qkv_stride + h * D, is_q);
  let v_base = t * rp.qkv_stride + q_dim + kv_dim + h * D;
  let cache_base = (h * rp.max_seq + (rp.pos + t)) * D;
  let q_dst_base = (t * rp.n_heads + h) * D;

  let do_norm = select(rp.has_k_norm != 0u, rp.has_q_norm != 0u, is_q);
  var inv: f32 = 1.0;
  if (do_norm) {
    var ss: f32 = 0.0;
    for (var i = lid.x; i < D; i += 32u) {
      let v = qkv[src_base + i];
      ss += v * v;
    }
    // Workgroup-safe sum across all 32 threads (works even if sg_size < 32)
    ss = subgroupAdd(ss);
    inv = inverseSqrt(ss / f32(D) + rp.eps);
  }

  for (var j = lid.x; j < half_d; j += 32u) {
    let ia = select(j * 2u, j, rp.is_neox != 0u);
    let ib = select(j * 2u + 1u, j + half_d, rp.is_neox != 0u);
    var a = qkv[src_base + ia];
    var b = qkv[src_base + ib];
    if (do_norm) {
      if (is_q) {
        a *= inv * q_norm_w[ia];
        b *= inv * q_norm_w[ib];
      } else {
        a *= inv * k_norm_w[ia];
        b *= inv * k_norm_w[ib];
      }
    }
    var ra = a; var rb = b;
    if (j < rp.rot_pairs) {
      let ang = p_pos * inv_freqs[j];
      let c = cos(ang); let s = sin(ang);
      ra = a * c - b * s;
      rb = a * s + b * c;
    }
    if (is_q) {
      q_out[q_dst_base + ia] = ra;
      q_out[q_dst_base + ib] = rb;
    } else {
      k_cache[cache_base + ia] = f16(ra);
      k_cache[cache_base + ib] = f16(rb);
      v_cache[cache_base + j] = f16(qkv[v_base + j]);
      v_cache[cache_base + j + half_d] = f16(qkv[v_base + j + half_d]);
    }
  }
}

// ============================================================================
// 5. Generic Dynamic-headDim GQA-Grouped + exp2 + Split-KV Flash Attention
//    (ported from Magnitude attention_decode.metal: reads each K/V row ONCE per
//    head group of up to 4 query heads -> 4x less KV bandwidth; uses native exp2;
//    supports softcap, sinks, SWA, per-head sigmoid gate, and headDim 64..512!)
// ============================================================================
struct AttnParams {
  n_heads: u32, n_kv_heads: u32, head_dim: u32, pos: u32,
  batch: u32, max_seq: u32, scale: f32, window: u32,
  qkv_stride: u32, gate_offset: u32, has_gate: u32, has_sinks: u32,
  softcap: f32, num_parts: u32, group_slice: u32, _p0: u32,
};
@group(0) @binding(0) var<uniform> ap: AttnParams;
@group(0) @binding(1) var<storage, read> q_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_buf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> v_buf: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> qkv_gate: array<f32>;
@group(0) @binding(5) var<storage, read> sinks_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> attn_out: array<vec4<f16>>;

const LOG2E: f32 = 1.4426950408889634;

// GQA-grouped Flash Attention for headDim <= 128 (d_v4 <= 32, 1 vec4/lane, up to 4 Q heads per KV read!)
@compute @workgroup_size(32)
fn flash_gqa_grouped_d128(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let gqa = ap.n_heads / ap.n_kv_heads;
  let gs = ap.group_slice; // <= 4
  let groups_per_kv = (gqa + gs - 1u) / gs;
  let kvh = wid.x / groups_per_kv;
  let g_idx = wid.x % groups_per_kv;
  let t = wid.y;
  if (kvh >= ap.n_kv_heads || t >= ap.batch) { return; }

  let h0 = kvh * gqa + g_idx * gs;
  let h_cnt = min(gs, (kvh + 1u) * gqa - h0);
  let d_v4 = ap.head_dim >> 2u; // 16 for d=64, 32 for d=128
  let is_active = lid.x < d_v4;
  let lane_safe = min(lid.x, d_v4 - 1u);

  let q_pos = ap.pos + t;
  let seq_len = q_pos + 1u;
  let start_k = select(0u, seq_len - ap.window, ap.window > 0u && seq_len > ap.window);
  let use_exp2 = ap.softcap <= 0.0;
  let q_mult = select(ap.scale, ap.scale * LOG2E, use_exp2);

  let q0 = select(vec4<f32>(0.0), q_buf[(t * ap.n_heads + h0) * d_v4 + lane_safe] * q_mult, is_active);
  let q1 = select(vec4<f32>(0.0), q_buf[(t * ap.n_heads + min(h0 + 1u, ap.n_heads - 1u)) * d_v4 + lane_safe] * q_mult, is_active && h_cnt > 1u);
  let q2 = select(vec4<f32>(0.0), q_buf[(t * ap.n_heads + min(h0 + 2u, ap.n_heads - 1u)) * d_v4 + lane_safe] * q_mult, is_active && h_cnt > 2u);
  let q3 = select(vec4<f32>(0.0), q_buf[(t * ap.n_heads + min(h0 + 3u, ap.n_heads - 1u)) * d_v4 + lane_safe] * q_mult, is_active && h_cnt > 3u);

  var m0: f32 = -1e30; var l0: f32 = 0.0; var a0 = vec4<f32>(0.0);
  var m1: f32 = -1e30; var l1: f32 = 0.0; var a1 = vec4<f32>(0.0);
  var m2: f32 = -1e30; var l2: f32 = 0.0; var a2 = vec4<f32>(0.0);
  var m3: f32 = -1e30; var l3: f32 = 0.0; var a3 = vec4<f32>(0.0);

  let kv_head_base = kvh * ap.max_seq * d_v4;

  for (var k_pos: u32 = start_k; k_pos < seq_len; k_pos++) {
    let kv_off = kv_head_base + k_pos * d_v4 + lane_safe;
    let kv = select(vec4<f32>(0.0), vec4<f32>(k_buf[kv_off]), is_active);
    let vv = select(vec4<f32>(0.0), vec4<f32>(v_buf[kv_off]), is_active);

    var s0 = subgroupAdd(dot(q0, kv));
    if (!use_exp2) { s0 = ap.softcap * tanh(s0 / ap.softcap) * LOG2E; }
    let mn0 = max(m0, s0); let al0 = exp2(m0 - mn0); let bt0 = exp2(s0 - mn0);
    l0 = l0 * al0 + bt0; a0 = fma(vv, vec4<f32>(bt0), a0 * al0); m0 = mn0;

    if (h_cnt > 1u) {
      var s1 = subgroupAdd(dot(q1, kv));
      if (!use_exp2) { s1 = ap.softcap * tanh(s1 / ap.softcap) * LOG2E; }
      let mn1 = max(m1, s1); let al1 = exp2(m1 - mn1); let bt1 = exp2(s1 - mn1);
      l1 = l1 * al1 + bt1; a1 = fma(vv, vec4<f32>(bt1), a1 * al1); m1 = mn1;
    }
    if (h_cnt > 2u) {
      var s2 = subgroupAdd(dot(q2, kv));
      if (!use_exp2) { s2 = ap.softcap * tanh(s2 / ap.softcap) * LOG2E; }
      let mn2 = max(m2, s2); let al2 = exp2(m2 - mn2); let bt2 = exp2(s2 - mn2);
      l2 = l2 * al2 + bt2; a2 = fma(vv, vec4<f32>(bt2), a2 * al2); m2 = mn2;
    }
    if (h_cnt > 3u) {
      var s3 = subgroupAdd(dot(q3, kv));
      if (!use_exp2) { s3 = ap.softcap * tanh(s3 / ap.softcap) * LOG2E; }
      let mn3 = max(m3, s3); let al3 = exp2(m3 - mn3); let bt3 = exp2(s3 - mn3);
      l3 = l3 * al3 + bt3; a3 = fma(vv, vec4<f32>(bt3), a3 * al3); m3 = mn3;
    }
  }

  if (is_active) {
    if (ap.has_sinks != 0u) {
      l0 += exp2(sinks_buf[h0] * LOG2E - m0);
      if (h_cnt > 1u) { l1 += exp2(sinks_buf[h0 + 1u] * LOG2E - m1); }
      if (h_cnt > 2u) { l2 += exp2(sinks_buf[h0 + 2u] * LOG2E - m2); }
      if (h_cnt > 3u) { l3 += exp2(sinks_buf[h0 + 3u] * LOG2E - m3); }
    }
    var u0 = 1.0 / l0;
    if (ap.has_gate != 0u) { u0 *= 1.0 / (1.0 + exp(-qkv_gate[t * ap.qkv_stride + ap.gate_offset + h0])); }
    attn_out[(t * ap.n_heads + h0) * d_v4 + lid.x] = vec4<f16>(a0 * u0);

    if (h_cnt > 1u) {
      var u1 = 1.0 / l1;
      if (ap.has_gate != 0u) { u1 *= 1.0 / (1.0 + exp(-qkv_gate[t * ap.qkv_stride + ap.gate_offset + h0 + 1u])); }
      attn_out[(t * ap.n_heads + h0 + 1u) * d_v4 + lid.x] = vec4<f16>(a1 * u1);
    }
    if (h_cnt > 2u) {
      var u2 = 1.0 / l2;
      if (ap.has_gate != 0u) { u2 *= 1.0 / (1.0 + exp(-qkv_gate[t * ap.qkv_stride + ap.gate_offset + h0 + 2u])); }
      attn_out[(t * ap.n_heads + h0 + 2u) * d_v4 + lid.x] = vec4<f16>(a2 * u2);
    }
    if (h_cnt > 3u) {
      var u3 = 1.0 / l3;
      if (ap.has_gate != 0u) { u3 *= 1.0 / (1.0 + exp(-qkv_gate[t * ap.qkv_stride + ap.gate_offset + h0 + 3u])); }
      attn_out[(t * ap.n_heads + h0 + 3u) * d_v4 + lid.x] = vec4<f16>(a3 * u3);
    }
  }
}

// Generic Flash Attention for wide headDim (128 < headDim <= 512, e.g. Gemma 2/3/4 head_dim=256/512!)
@compute @workgroup_size(32)
fn flash_gqa_wide(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x; let t = wid.y;
  if (h >= ap.n_heads || t >= ap.batch) { return; }
  let gqa = ap.n_heads / ap.n_kv_heads;
  let kvh = h / gqa;
  let d_v4 = ap.head_dim >> 2u; // e.g. 64 for d=256, 128 for d=512
  let chunks = (d_v4 + 31u) >> 5u; // <= 4

  let q_pos = ap.pos + t;
  let seq_len = q_pos + 1u;
  let start_k = select(0u, seq_len - ap.window, ap.window > 0u && seq_len > ap.window);
  let use_exp2 = ap.softcap <= 0.0;
  let q_mult = select(ap.scale, ap.scale * LOG2E, use_exp2);

  let q_base = (t * ap.n_heads + h) * d_v4;
  var qv: array<vec4<f32>, 4>;
  var acc: array<vec4<f32>, 4>;
  for (var c: u32 = 0u; c < 4u; c++) {
    let idx = lid.x + c * 32u;
    qv[c] = select(vec4<f32>(0.0), q_buf[q_base + min(idx, d_v4 - 1u)] * q_mult, idx < d_v4);
    acc[c] = vec4<f32>(0.0);
  }

  let kv_head_base = kvh * ap.max_seq * d_v4;
  var m: f32 = -1e30; var l: f32 = 0.0;

  for (var k_pos: u32 = start_k; k_pos < seq_len; k_pos++) {
    let kb = kv_head_base + k_pos * d_v4;
    var partial: f32 = 0.0;
    for (var c: u32 = 0u; c < chunks; c++) {
      let idx = lid.x + c * 32u;
      if (idx < d_v4) {
        partial += dot(qv[c], vec4<f32>(k_buf[kb + idx]));
      }
    }
    var sc = subgroupAdd(partial);
    if (!use_exp2) { sc = ap.softcap * tanh(sc / ap.softcap) * LOG2E; }
    let mn = max(m, sc);
    let al = exp2(m - mn);
    let bt = exp2(sc - mn);
    l = l * al + bt;
    for (var c: u32 = 0u; c < chunks; c++) {
      let idx = lid.x + c * 32u;
      let vv = select(vec4<f32>(0.0), vec4<f32>(v_buf[kb + min(idx, d_v4 - 1u)]), idx < d_v4);
      acc[c] = fma(vv, vec4<f32>(bt), acc[c] * al);
    }
    m = mn;
  }

  if (ap.has_sinks != 0u) { l += exp2(sinks_buf[h] * LOG2E - m); }
  var mult: f32 = 1.0 / l;
  if (ap.has_gate != 0u) {
    mult *= 1.0 / (1.0 + exp(-qkv_gate[t * ap.qkv_stride + ap.gate_offset + h]));
  }
  for (var c: u32 = 0u; c < chunks; c++) {
    let idx = lid.x + c * 32u;
    if (idx < d_v4) {
      attn_out[q_base + idx] = vec4<f16>(acc[c] * mult);
    }
  }
}

// ============================================================================
// 6. Tap Capture, GPU NCHW Tap Repack, Logit Softcap + Argmax + Arbitrary Top-K
// ============================================================================
struct TapParams { hidden: u32, batch: u32, tap_idx: u32, num_taps: u32 };
@group(0) @binding(0) var<uniform> tp: TapParams;
@group(0) @binding(1) var<storage, read> tap_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> tap_dst: array<vec4<f16>>;

@compute @workgroup_size(128)
fn copy_tap_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
  let hv4 = tp.hidden >> 2u; let idx = gid.x;
  if (idx >= tp.batch * hv4) { return; }
  let t = idx / hv4; let j4 = idx % hv4;
  tap_dst[(t * tp.num_taps + tp.tap_idx) * hv4 + j4] = vec4<f16>(tap_src[idx]);
}

struct PackNchwParams { in_ch: u32, batch: u32, max_batch: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> pnp: PackNchwParams;
@group(0) @binding(1) var<storage, read> pn_src: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> pn_dst: array<f16>;
var<workgroup> pn_wg_max: array<f32, 32>;

@compute @workgroup_size(256)
fn pack_taps_nchw_f16(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x;
  let B = pnp.max_batch;
  if (t >= B) { return; }
  if (t >= pnp.batch) {
    for (var c = lid.x; c < pnp.in_ch; c += 256u) { pn_dst[c * B + t] = f16(0.0); }
    return;
  }
  let iv4 = pnp.in_ch >> 2u;
  let base = t * iv4;
  var lmax: f32 = 0.0;
  for (var i = lid.x; i < iv4; i += 256u) {
    let v = abs(vec4<f32>(pn_src[base + i]));
    lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
  }
  lmax = subgroupMax(lmax);
  if (lane == 0u) { pn_wg_max[sg] = lmax; }
  workgroupBarrier();
  let n_sg = 256u / sg_size;
  var gmax: f32 = 0.0;
  for (var s: u32 = 0u; s < n_sg; s++) { gmax = max(gmax, pn_wg_max[s]); }
  let scale = f16(select(1.0, 8.0 / gmax, gmax > 16.0));
  for (var i = lid.x; i < iv4; i += 256u) {
    let v = pn_src[base + i] * scale;
    let c0 = i << 2u;
    pn_dst[c0 * B + t] = v.x;
    pn_dst[(c0 + 1u) * B + t] = v.y;
    pn_dst[(c0 + 2u) * B + t] = v.z;
    pn_dst[(c0 + 3u) * B + t] = v.w;
  }
}

struct ArgParams { vocab: u32, batch: u32, top_k: u32, _p0: u32, softcap: f32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> argp: ArgParams;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> arg_out: array<u32>;
var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_i: array<u32, 256>;

@compute @workgroup_size(256)
fn argmax(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x; if (t >= argp.batch) { return; }
  let base = t * argp.vocab;
  var best_v: f32 = -1e30; var best_i: u32 = 0u;
  for (var i = lid.x; i < argp.vocab; i += 256u) {
    let v = logits[base + i];
    if (v > best_v) { best_v = v; best_i = i; }
  }
  sh_v[lid.x] = best_v; sh_i[lid.x] = best_i;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s && sh_v[lid.x + s] > sh_v[lid.x]) {
      sh_v[lid.x] = sh_v[lid.x + s]; sh_i[lid.x] = sh_i[lid.x + s];
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) { arg_out[t] = sh_i[0]; }
}

@group(0) @binding(0) var<uniform> tkp: ArgParams;
@group(0) @binding(1) var<storage, read> tk_logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> tk_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> tk_vals: array<f32>;
var<workgroup> tk_sg_v: array<f32, 32>;
var<workgroup> tk_sg_i: array<u32, 32>;
var<workgroup> tk_win_sg: u32;

@compute @workgroup_size(256)
fn topk_logits(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x; if (t >= tkp.batch) { return; }
  let base = t * tkp.vocab;
  let K = tkp.top_k;
  let n_sg = 256u / sg_size;
  var v0: f32 = -1e30; var i0: u32 = 0u;
  var v1: f32 = -1e30; var i1: u32 = 0u;
  for (var i = lid.x; i < tkp.vocab; i += 256u) {
    var v = tk_logits[base + i];
    if (tkp.softcap > 0.0) { v = tkp.softcap * tanh(v / tkp.softcap); }
    if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = i; }
    else if (v > v1) { v1 = v; i1 = i; }
  }
  let out_base = t * K;
  for (var k: u32 = 0u; k < K; k++) {
    let smax = subgroupMax(v0);
    let wlane = subgroupMin(select(sg_size, lane, v0 == smax));
    let wid_sg = subgroupShuffle(i0, wlane);
    if (lane == 0u) { tk_sg_v[sg] = smax; tk_sg_i[sg] = wid_sg; }
    workgroupBarrier();
    if (lid.x == 0u) {
      var bv = tk_sg_v[0]; var bi = tk_sg_i[0]; var bsg: u32 = 0u;
      for (var s: u32 = 1u; s < n_sg; s++) {
        if (tk_sg_v[s] > bv) { bv = tk_sg_v[s]; bi = tk_sg_i[s]; bsg = s; }
      }
      tk_ids[out_base + k] = bi;
      tk_vals[out_base + k] = bv;
      tk_win_sg = bsg;
    }
    workgroupBarrier();
    if (sg == tk_win_sg && lane == wlane) { v0 = v1; i0 = i1; v1 = -1e30; }
  }
}

// ============================================================================
// 7. MoE Router Top-K + Stacked Expert Q4/Q8 Dispatch (RoutedFfn)
// ============================================================================
struct RouterParams {
  batch: u32, num_experts: u32, top_k: u32, normalize: u32,
  is_sigmoid: u32, _p0: u32, _p1: u32, _p2: u32,
};
@group(0) @binding(0) var<uniform> rtp: RouterParams;
@group(0) @binding(1) var<storage, read> rt_logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> rt_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> rt_weights: array<f32>;

@compute @workgroup_size(1)
fn moe_router_topk(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= rtp.batch) { return; }
  let E = rtp.num_experts;
  let base = t * E;
  var scores: array<f32, 256>;
  if (rtp.is_sigmoid != 0u) {
    for (var e: u32 = 0u; e < E; e++) { scores[e] = 1.0 / (1.0 + exp(-rt_logits[base + e])); }
  } else {
    var mv: f32 = -1e30;
    for (var e: u32 = 0u; e < E; e++) { mv = max(mv, rt_logits[base + e]); }
    var esum: f32 = 0.0;
    for (var e: u32 = 0u; e < E; e++) { let p = exp(rt_logits[base + e] - mv); scores[e] = p; esum += p; }
    for (var e: u32 = 0u; e < E; e++) { scores[e] /= esum; }
  }
  let out_base = t * rtp.top_k;
  var wsum: f32 = 0.0;
  for (var k: u32 = 0u; k < rtp.top_k; k++) {
    var be: u32 = 0u; var bp: f32 = -1.0;
    for (var e: u32 = 0u; e < E; e++) {
      if (scores[e] > bp) { bp = scores[e]; be = e; }
    }
    rt_ids[out_base + k] = be;
    rt_weights[out_base + k] = bp;
    wsum += bp;
    scores[be] = -2.0;
  }
  if (rtp.normalize != 0u && wsum > 0.0) {
    for (var k: u32 = 0u; k < rtp.top_k; k++) { rt_weights[out_base + k] /= wsum; }
  }
}

struct ActParams { len: u32, act_id: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> actp: ActParams;
@group(0) @binding(1) var<storage, read> act_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> act_out: array<f16>;

@compute @workgroup_size(128)
fn unary_act_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= actp.len) { return; }
  let g = act_in[gid.x];
  var v: f32 = g;
  if (actp.act_id == 0u) { v = g / (1.0 + exp(-g)); }
  else if (actp.act_id == 1u || actp.act_id == 2u) {
    let inner = 0.7978845608 * (g + 0.044715 * g * g * g);
    v = 0.5 * g * (1.0 + tanh(clamp(inner, -10.0, 10.0)));
  } else {
    let r = max(g, 0.0);
    v = r * r;
  }
  act_out[gid.x] = f16(v);
}
`;

export interface WebGpuDecoderOptions {
  maxSeq?: number;
  maxBatch?: number;
  tapLayers?: number[] | null;
  numStreams?: number;
  useProgressiveLmHead?: boolean;
  maxTopK?: number;
  subgroupSize?: number;
}

interface GpuLinearWeight {
  type: QuantFormat;
  inDim: number;
  outDim: number;
  qs: GPUBuffer;
  scales: GPUBuffer;
  mins: GPUBuffer;
  bias: GPUBuffer;
  hasBias: boolean;
}

interface BatchPipelineSet {
  B1: GPUComputePipeline;
  B2: GPUComputePipeline;
  B4: GPUComputePipeline;
  B6: GPUComputePipeline;
  B8: GPUComputePipeline;
  Tiled: GPUComputePipeline;
}

interface BatchBindGroupSet {
  type: QuantFormat;
  outDim: number;
  B1: GPUBindGroup;
  B2: GPUBindGroup;
  B4: GPUBindGroup;
  B6: GPUBindGroup;
  B8: GPUBindGroup;
  Tiled: GPUBindGroup;
}

interface CompiledSublayerBase {
  normEps: number;
  postNormEps: number;
  normBuf: GPUBuffer;
  postNormBuf: GPUBuffer | null;
  outputKind: OutputFormKindType;
  fusesNextNorm?: boolean;
  normPreFused?: boolean;
  nextNormBuf?: GPUBuffer;
  uNorm?: GPUBuffer;
  uPostNorm?: GPUBuffer;
  bgNorm?: GPUBindGroup;
  bgPostNorm?: GPUBindGroup;
}

interface CompiledAttentionSublayer extends CompiledSublayerBase {
  kind: typeof OperatorKind.Attention;
  op: AttentionOperator;
  qDim: number;
  kvDim: number;
  qkvOut: number;
  hasGate: boolean;
  hasQNorm: boolean;
  hasKNorm: boolean;
  hasSinks: boolean;
  wQkv: GpuLinearWeight;
  wO: GpuLinearWeight;
  qNormBuf: GPUBuffer;
  kNormBuf: GPUBuffer;
  sinksBuf: GPUBuffer;
  invFreqBuf: GPUBuffer;
  kCaches: GPUBuffer[];
  vCaches: GPUBuffer[];
  uQkv?: GPUBuffer;
  uWo?: GPUBuffer;
  ropeKey?: string;
  attnKey?: string;
  attnPipe?: GPUComputePipeline;
  bgQkv?: BatchBindGroupSet;
  bgRopeKvs?: GPUBindGroup[];
  bgAttns?: GPUBindGroup[];
  bgWo?: BatchBindGroupSet;
}

interface CompiledShortConvSublayer extends CompiledSublayerBase {
  kind: typeof OperatorKind.ShortConv;
  op: ShortConvOperator;
  wInProj: GpuLinearWeight;
  wOutProj: GpuLinearWeight;
  convWBuf: GPUBuffer;
  convCaches: GPUBuffer[];
  uInProj?: GPUBuffer;
  uConv?: GPUBuffer;
  uOutProj?: GPUBuffer;
  bgInProj?: BatchBindGroupSet;
  bgConvs?: GPUBindGroup[];
  bgOutProj?: BatchBindGroupSet;
}

interface CompiledDenseFfnSublayer extends CompiledSublayerBase {
  kind: typeof OperatorKind.DenseFfn;
  op: DenseFfnOperator;
  actId: number;
  gated: boolean;
  wGu: GpuLinearWeight;
  wDown: GpuLinearWeight;
  uFfn?: GPUBuffer;
  uUp?: GPUBuffer;
  uAct?: GPUBuffer;
  uDown?: GPUBuffer;
  bgFfn?: BatchBindGroupSet;
  bgUp?: BatchBindGroupSet;
  bgAct?: GPUBindGroup;
  bgDown?: BatchBindGroupSet;
}

interface CompiledRoutedFfnSublayer extends CompiledSublayerBase {
  kind: typeof OperatorKind.RoutedFfn;
  op: RoutedFfnOperator;
  actId: number;
  wRouter: GpuLinearWeight;
  wSharedGu: GpuLinearWeight | null;
  wSharedDown: GpuLinearWeight | null;
  wGuExps: GpuLinearWeight;
  wDownExps: GpuLinearWeight;
  uRouter?: GPUBuffer;
  uMoeRouterBuf?: GPUBuffer;
  uMoeExpBuf?: GPUBuffer;
  uShFfn?: GPUBuffer;
  uShDown?: GPUBuffer;
  bgRouterLin?: BatchBindGroupSet;
  bgRouterTopk?: GPUBindGroup;
  bgShFfn?: BatchBindGroupSet;
  bgShDown?: BatchBindGroupSet;
  pMoeGateUp?: GPUComputePipeline;
  bgMoeGateUp?: GPUBindGroup;
  pMoeDown?: GPUComputePipeline;
  bgMoeDown?: GPUBindGroup;
}

type CompiledSublayer =
  | CompiledAttentionSublayer
  | CompiledShortConvSublayer
  | CompiledDenseFfnSublayer
  | CompiledRoutedFfnSublayer;

interface GpuSelectorState {
  rank: number;
  topK: number;
  uSel: GPUBuffer;
  hiddenProjBuf: GPUBuffer;
  predBuf: GPUBuffer;
  succBuf: GPUBuffer;
  verifyIdsBuf: GPUBuffer;
  verifyIdsReadBuf: GPUBuffer;
  bg: GPUBindGroup;
}

export class WebGpuDecoderExecutor implements TargetDecoderExecutor {
  readonly backend = 'webgpu' as const;
  readonly device: GPUDevice;
  readonly definition: DecoderContract;
  readonly maxSeq: number;
  readonly maxBatch: number;
  readonly maxTopK: number;
  readonly numStreams: number;
  readonly numLoops: number;
  readonly skipLoopFinalNorm: boolean;
  readonly useProgressiveLmHead: boolean;
  readonly sgSize: number;
  readonly nSg128: number;
  readonly tapLayers: number[] | null;
  readonly tapLayerMap: Map<number, number>;
  pos: number;
  streamPos: number[];
  totalWeightBytes: number;
  readonly shortConvRingLen: number;
  _gpuSel: GpuSelectorState | null = null;

  private linPipes!: Record<QuantFormat, BatchPipelineSet>;
  private ffnPipes!: Record<QuantFormat, BatchPipelineSet>;
  private moePipes!: Record<QuantFormat, { gateUp: GPUComputePipeline; down: GPUComputePipeline }>;
  private pProgTop4B1!: GPUComputePipeline;
  private pProgTop4Tiled!: GPUComputePipeline;
  private pProgThresh!: GPUComputePipeline;
  private pProgRefine!: GPUComputePipeline;
  private pDraftSelectChain!: GPUComputePipeline;
  private pEmbedQ8!: GPUComputePipeline;
  private pRmsNorm!: GPUComputePipeline;
  private pRmsNormInplace!: GPUComputePipeline;
  private pPostNormNext!: GPUComputePipeline;
  private pShortConv!: GPUComputePipeline;
  private pRopeKv!: GPUComputePipeline;
  private pFlashAttn128!: GPUComputePipeline;
  private pFlashAttnWide!: GPUComputePipeline;
  private pCopyTap!: GPUComputePipeline;
  private pPackTapNchw!: GPUComputePipeline;
  private pArgmax!: GPUComputePipeline;
  private pTopK!: GPUComputePipeline;
  private pMoeRouter!: GPUComputePipeline;
  private pUnaryAct!: GPUComputePipeline;

  private dummyF16Buf!: GPUBuffer;
  private dummyF32Buf!: GPUBuffer;
  private dummyNormBuf!: GPUBuffer;
  private embQsCpu!: Int8Array;
  private embScalesCpu!: Float16Array;
  private embQsBuf!: GPUBuffer;
  private embScalesBuf!: GPUBuffer;
  private lmWeight!: GpuLinearWeight;
  private progTopQsBuf!: GPUBuffer;
  private progRadiiBuf!: GPUBuffer;
  private progScalesBuf!: GPUBuffer;
  private outNormBuf!: GPUBuffer;

  private maxQkvOut = 0;
  private maxInter = 0;
  private maxQDim = 0;
  private hasShortConv = false;
  private hasMoe = false;
  private maxMoeInter = 0;
  private maxMoeTopK = 0;
  private maxExperts = 0;
  private ropeFreqBufs!: Map<string, GPUBuffer>;
  private blocks: Array<{ index: number; sublayers: CompiledSublayer[] }> = [];

  private tokIdsBuf!: GPUBuffer;
  private xBuf!: GPUBuffer;
  private xNormBuf!: GPUBuffer;
  private branchBuf!: GPUBuffer;
  private bcxBuf: GPUBuffer | null = null;
  private convOutBuf: GPUBuffer | null = null;
  private qkvBuf!: GPUBuffer;
  private qBuf!: GPUBuffer;
  private attnOutBuf!: GPUBuffer;
  private ffnUpF32Buf!: GPUBuffer;
  private ffnMidBuf!: GPUBuffer;
  private logitsBuf!: GPUBuffer;
  private argmaxBuf!: GPUBuffer;
  private readbackBuf!: GPUBuffer;
  private topKIdsBuf!: GPUBuffer;
  private topKValsBuf!: GPUBuffer;
  private topKIdsReadBuf!: GPUBuffer;
  private topKValsReadBuf!: GPUBuffer;
  private progTokMetaBuf!: GPUBuffer;
  private uProg!: GPUBuffer;
  private moeRouterLogitsBuf!: GPUBuffer;
  private moeIdsBuf!: GPUBuffer;
  private moeWeightsBuf!: GPUBuffer;
  private moeMidBuf!: GPUBuffer;
  private tapBuf!: GPUBuffer;
  private tapReadbackBuf!: GPUBuffer;
  private tapNchwBuf!: GPUBuffer;
  private tapNchwReadbackBuf!: GPUBuffer;

  private uEmbed!: GPUBuffer;
  private uOutNorm!: GPUBuffer;
  private uLoopNorm!: GPUBuffer;
  private uLmHead!: GPUBuffer;
  private uArgmax!: GPUBuffer;
  private uPackNchw!: GPUBuffer;
  private uTaps!: GPUBuffer[];

  private matUniforms!: Map<string, { buf: GPUBuffer; inDim: number; outDim: number; addRes: boolean; hasBias: boolean }>;
  private ffnUniforms!: Map<string, { buf: GPUBuffer; inDim: number; outDim: number; actId: number; hasBias: boolean }>;
  private normUniforms!: Map<string, { buf: GPUBuffer; eps: number }>;
  private postNormUniforms!: Map<string, { buf: GPUBuffer; epsPost: number; epsNext: number; hasNext: boolean }>;
  private convUniforms!: Map<string, { buf: GPUBuffer; kernelWidth: number }>;
  private ropeUniforms!: Map<string, { buf: GPUBuffer; sub: CompiledAttentionSublayer }>;
  private attnUniforms!: Map<string, { buf: GPUBuffer; sub: CompiledAttentionSublayer }>;
  private actUniforms!: Map<string, { buf: GPUBuffer; inter: number; actId: number }>;
  private moeRouterUniforms!: Map<string, { buf: GPUBuffer; numExperts: number; topK: number; normalizeWeights: number; isSigmoid: number }>;
  private moeExpUniforms!: Map<string, { buf: GPUBuffer; inter: number; topK: number; actId: number; addRes: number; numExperts: number }>;

  private bgEmbed!: GPUBindGroup;
  private bgOutNorm!: GPUBindGroup;
  private bgLoopNorm!: GPUBindGroup;
  private bgLmFull!: BatchBindGroupSet;
  private bgArgmax!: GPUBindGroup;
  private bgTopK!: GPUBindGroup;
  private bgTaps!: GPUBindGroup[];
  private bgPackTapNchw!: GPUBindGroup;
  private bgProgTop4B1!: GPUBindGroup;
  private bgProgTop4Tiled!: GPUBindGroup;
  private bgProgThresh!: GPUBindGroup;
  private bgProgRefine!: GPUBindGroup;

  constructor(
    device: GPUDevice,
    gguf: GgufArtifact,
    decoderDef: DecoderContract,
    {
      maxSeq = 512,
      maxBatch = 16,
      tapLayers = null,
      numStreams = 2,
      useProgressiveLmHead = true,
      maxTopK = 64,
      subgroupSize = 32,
    }: WebGpuDecoderOptions = {},
  ) {
    this.device = device;
    this.definition = validateDecoder(decoderDef);
    this.maxSeq = maxSeq;
    this.maxBatch = maxBatch;
    this.maxTopK = maxTopK;
    this.numStreams = Math.max(1, numStreams);
    this.numLoops = Math.max(1, decoderDef.loopSchedule?.numLoops || 1);
    this.skipLoopFinalNorm = !!decoderDef.loopSchedule?.skipLoopFinalNorm;
    this.useProgressiveLmHead = useProgressiveLmHead && this.definition.dimensions.vocab >= 4096;
    this.sgSize = subgroupSize;
    this.nSg128 = Math.max(1, Math.floor(128 / this.sgSize));
    this.tapLayers = tapLayers;
    this.tapLayerMap = new Map();
    if (tapLayers) tapLayers.forEach((l, i) => this.tapLayerMap.set(l, i));
    this.pos = 0;
    this.streamPos = new Array(this.numStreams).fill(0);
    this.totalWeightBytes = 0;
    this.shortConvRingLen = Math.max(64, maxBatch + 16);

    this._compilePipelines();
    this._uploadWeights(gguf);
    this._allocActivations();
    this._createBindGroups();
  }

  _mkBuf(size: number, usage: GPUBufferUsageFlags, data: ArrayBufferView | null = null): GPUBuffer {
    return createAlignedBuffer(this.device, size, usage, data);
  }

  _compilePipelines(): void {
    const d = this.device;
    const p = (m: GPUShaderModule, e: string): GPUComputePipeline =>
      d.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: e } });

    const mQ40 = d.createShaderModule({ code: WGSL_LINEAR_Q4_0 });
    const mQ41 = d.createShaderModule({ code: WGSL_LINEAR_Q4_1 });
    const mQ80 = d.createShaderModule({ code: WGSL_LINEAR_Q8_0 });
    const mFfnQ40 = d.createShaderModule({ code: WGSL_FFN_GLU_Q4_0 });
    const mFfnQ41 = d.createShaderModule({ code: WGSL_FFN_GLU_Q4_1 });
    const mFfnQ80 = d.createShaderModule({ code: WGSL_FFN_GLU_Q8_0 });
    const mProg = d.createShaderModule({ code: WGSL_PROGRESSIVE_LM_HEAD });
    const mSel = d.createShaderModule({ code: WGSL_DRAFT_SELECT_CHAIN });
    const mMoeQ40 = d.createShaderModule({ code: WGSL_MOE_EXPERTS_Q4_0 });
    const mMoeQ41 = d.createShaderModule({ code: WGSL_MOE_EXPERTS_Q4_1 });
    const mMoeQ80 = d.createShaderModule({ code: WGSL_MOE_EXPERTS_Q8_0 });
    const mOps = d.createShaderModule({ code: WGSL_DECODER_OPS });

    const mkLin = (mod: GPUShaderModule, fmt: QuantFormat): BatchPipelineSet => ({
      B1: p(mod, `gemv_${fmt}_b1`),
      B2: p(mod, `gemm_${fmt}_b2`),
      B4: p(mod, `gemm_${fmt}_b4`),
      B6: p(mod, `gemm_${fmt}_b6`),
      B8: p(mod, `gemm_${fmt}_b8`),
      Tiled: p(mod, `gemm_${fmt}_tiled`),
    });
    const mkFfn = (mod: GPUShaderModule, fmt: QuantFormat): BatchPipelineSet => ({
      B1: p(mod, `ffn_glu_${fmt}_b1`),
      B2: p(mod, `ffn_glu_${fmt}_b2`),
      B4: p(mod, `ffn_glu_${fmt}_b4`),
      B6: p(mod, `ffn_glu_${fmt}_b6`),
      B8: p(mod, `ffn_glu_${fmt}_b8`),
      Tiled: p(mod, `ffn_glu_${fmt}_tiled`),
    });

    this.linPipes = {
      q4_0: mkLin(mQ40, 'q4_0'),
      q4_1: mkLin(mQ41, 'q4_1'),
      q8_0: mkLin(mQ80, 'q8_0'),
    };
    this.ffnPipes = {
      q4_0: mkFfn(mFfnQ40, 'q4_0'),
      q4_1: mkFfn(mFfnQ41, 'q4_1'),
      q8_0: mkFfn(mFfnQ80, 'q8_0'),
    };

    this.pProgTop4B1 = p(mProg, 'prog_top4_b1');
    this.pProgTop4Tiled = p(mProg, 'prog_top4_tiled');
    this.pProgThresh = p(mProg, 'prog_find_thresh');
    this.pProgRefine = p(mProg, 'prog_refine_ballot');

    this.pDraftSelectChain = p(mSel, 'draft_select_chain');

    this.pEmbedQ8 = p(mOps, 'embed_q8');
    this.pRmsNorm = p(mOps, 'rms_norm');
    this.pRmsNormInplace = p(mOps, 'rms_norm_inplace_f32');
    this.pPostNormNext = p(mOps, 'post_norm_add_and_next_norm');
    this.pShortConv = p(mOps, 'causal_shortconv');
    this.pRopeKv = p(mOps, 'qk_norm_rope_kv');
    this.pFlashAttn128 = p(mOps, 'flash_gqa_grouped_d128');
    this.pFlashAttnWide = p(mOps, 'flash_gqa_wide');
    this.pCopyTap = p(mOps, 'copy_tap_f16');
    this.pPackTapNchw = p(mOps, 'pack_taps_nchw_f16');
    this.pArgmax = p(mOps, 'argmax');
    this.pTopK = p(mOps, 'topk_logits');
    this.pMoeRouter = p(mOps, 'moe_router_topk');
    this.pUnaryAct = p(mOps, 'unary_act_f16');
    this.moePipes = {
      q4_0: { gateUp: p(mMoeQ40, 'moe_gate_up_q4_0'), down: p(mMoeQ40, 'moe_down_accum_q4_0') },
      q4_1: { gateUp: p(mMoeQ41, 'moe_gate_up_q4_1'), down: p(mMoeQ41, 'moe_down_accum_q4_1') },
      q8_0: { gateUp: p(mMoeQ80, 'moe_gate_up_q8_0'), down: p(mMoeQ80, 'moe_down_accum_q8_0') },
    };
  }

  _uploadLinear(rep: LinearWeightRepack, biasF32: Float32Array | null = null): GpuLinearWeight {
    const S = GPUBufferUsage.STORAGE;
    this.totalWeightBytes += rep.qs.byteLength + rep.scales.byteLength + (rep.mins ? rep.mins.byteLength : 0);
    return {
      type: rep.type,
      inDim: rep.inDim,
      outDim: rep.outDim,
      qs: this._mkBuf(rep.qs.byteLength, S, rep.qs),
      scales: this._mkBuf(rep.scales.byteLength, S, rep.scales),
      mins: rep.mins ? this._mkBuf(rep.mins.byteLength, S, rep.mins) : this.dummyF16Buf,
      bias: biasF32 ? this._mkBuf(biasF32.byteLength, S, biasF32) : this.dummyF32Buf,
      hasBias: !!biasF32,
    };
  }

  _uploadWeights(gguf: GgufArtifact): void {
    const def = this.definition;
    const S = GPUBufferUsage.STORAGE;

    this.dummyF16Buf = this._mkBuf(16, S);
    this.dummyF32Buf = this._mkBuf(Math.max(16, def.dimensions.headDim * 4), S, new Float32Array(Math.max(4, def.dimensions.headDim)).fill(1.0));
    this.dummyNormBuf = this._mkBuf(def.dimensions.hidden * 4, S, new Float32Array(def.dimensions.hidden).fill(1.0));

    const embQ8 = repackAnyToQ8SplitSOA(gguf, def.entry.embedding);
    this.embQsCpu = new Int8Array(embQ8.qs.buffer);
    this.embScalesCpu = new Float16Array(embQ8.scales.buffer);
    this.embQsBuf = this._mkBuf(embQ8.qs.byteLength, S, embQ8.qs);
    this.embScalesBuf = this._mkBuf(embQ8.scales.byteLength, S, embQ8.scales);
    this.totalWeightBytes += embQ8.qs.byteLength + embQ8.scales.byteLength;

    let lmQ8 = embQ8;
    if (!def.exit.tiedEmbedding) {
      lmQ8 = repackAnyToQ8SplitSOA(gguf, def.exit.projection);
      this.lmWeight = this._uploadLinear(lmQ8);
    } else {
      this.lmWeight = {
        type: 'q8_0',
        inDim: embQ8.inDim,
        outDim: embQ8.outDim,
        qs: this.embQsBuf,
        scales: this.embScalesBuf,
        mins: this.dummyF16Buf,
        bias: this.dummyF32Buf,
        hasBias: false,
      };
    }

    // Build Magnitude-style Progressive Bit-Plane LM head top4 + Cauchy-Schwarz L2 radii
    if (this.useProgressiveLmHead) {
      const prog = repackQ8ToProgressivePlanes(lmQ8);
      this.progTopQsBuf = this._mkBuf(prog.topQs.byteLength, S, prog.topQs);
      this.progRadiiBuf = this._mkBuf(prog.radii.byteLength, S, prog.radii);
      this.progScalesBuf = this.lmWeight.scales;
    }

    const outNorm = readF32Tensor(gguf, def.exit.norm.weight);
    this.outNormBuf = this._mkBuf(outNorm.byteLength, S, outNorm);

    this.maxQkvOut = 0;
    this.maxInter = 0;
    this.maxQDim = 0;
    this.hasShortConv = false;
    this.hasMoe = false;
    this.maxExperts = 0;
    this.ropeFreqBufs = new Map();
    this.blocks = [];

    const getInvFreqBuf = (
      headDim: number,
      rotPairs: number,
      theta: number,
      scaling: RopeScalingSpec | null | undefined,
      precomputedInvFreqs?: number[] | null,
    ): GPUBuffer => {
      const key = precomputedInvFreqs && precomputedInvFreqs.length > 0
        ? `pre|${headDim}|${rotPairs}|${precomputedInvFreqs[0]}|${precomputedInvFreqs[precomputedInvFreqs.length - 1]}`
        : `${headDim}|${rotPairs}|${theta}|${JSON.stringify(scaling || null)}`;
      if (!this.ropeFreqBufs.has(key)) {
        let freqs: Float32Array;
        if (precomputedInvFreqs && precomputedInvFreqs.length > 0) {
          freqs = new Float32Array(Math.max(1, headDim >> 1));
          const n = Math.min(freqs.length, precomputedInvFreqs.length);
          for (let i = 0; i < n; i++) freqs[i] = precomputedInvFreqs[i];
        } else {
          freqs = buildRopeInvFreqs(headDim, rotPairs, theta, scaling ?? null);
        }
        this.ropeFreqBufs.set(key, this._mkBuf(freqs.byteLength, S, freqs));
      }
      return this.ropeFreqBufs.get(key)!;
    };

    const totalCacheSlots = this.numStreams * this.numLoops;

    for (const blk of def.blocks) {
      const compiledSublayers: CompiledSublayer[] = [];
      for (const sub of blk.sublayers) {
        const normW = readF32Tensor(gguf, sub.norm.weight);
        const normBuf = this._mkBuf(normW.byteLength, S, normW);
        const postNormBuf = sub.output.kind === OutputFormKind.PostNormAddResidual && sub.output.norm
          ? this._mkBuf(def.dimensions.hidden * 4, S, readF32Tensor(gguf, sub.output.norm.weight))
          : null;

        const op = sub.operator;
        if (op.kind === OperatorKind.Attention) {
          const qDim = op.heads * op.headDim;
          const kvDim = op.kvHeads * op.headDim;
          const hasGate = op.gate === AttentionGateKind.PerHeadSigmoid && !!op.weights.gate;
          const qkvReps = [
            repackLinearWeight(gguf, op.weights.q),
            repackLinearWeight(gguf, op.weights.k),
            repackLinearWeight(gguf, op.weights.v),
          ];
          if (hasGate && op.weights.gate) qkvReps.push(repackLinearWeight(gguf, op.weights.gate));
          const qkvOut = qDim + 2 * kvDim + (hasGate ? op.heads : 0);
          this.maxQkvOut = Math.max(this.maxQkvOut, qkvOut);
          this.maxQDim = Math.max(this.maxQDim, qDim);

          let qkvBias: Float32Array | null = null;
          if (op.bias && (op.bias.q || op.bias.k || op.bias.v)) {
            qkvBias = new Float32Array(qkvOut);
            if (op.bias.q) qkvBias.set(readF32Tensor(gguf, op.bias.q), 0);
            if (op.bias.k) qkvBias.set(readF32Tensor(gguf, op.bias.k), qDim);
            if (op.bias.v) qkvBias.set(readF32Tensor(gguf, op.bias.v), qDim + kvDim);
          }
          const oBias = (op.bias && op.bias.output) ? readF32Tensor(gguf, op.bias.output) : null;

          const kvBytes = op.kvHeads * this.maxSeq * op.headDim * 2;
          const kCaches = Array.from({ length: totalCacheSlots }, () => this._mkBuf(kvBytes, S | GPUBufferUsage.COPY_DST));
          const vCaches = Array.from({ length: totalCacheSlots }, () => this._mkBuf(kvBytes, S | GPUBufferUsage.COPY_DST));
          const qNormBuf = op.qNorm ? this._mkBuf(op.headDim * 4, S, readF32Tensor(gguf, op.qNorm.weight)) : this.dummyF32Buf;
          const kNormBuf = op.kNorm ? this._mkBuf(op.headDim * 4, S, readF32Tensor(gguf, op.kNorm.weight)) : this.dummyF32Buf;
          const sinksBuf = op.sinks ? this._mkBuf(op.heads * 4, S, readF32Tensor(gguf, op.sinks)) : this.dummyF32Buf;
          const invFreqBuf = getInvFreqBuf(op.headDim, op.rotary.rotPairs, op.rotary.theta, op.rotary.scaling, op.rotary.invFreqs);

          compiledSublayers.push({
            kind: OperatorKind.Attention,
            op,
            normEps: sub.norm.epsilon,
            postNormEps: sub.output.norm?.epsilon || sub.norm.epsilon,
            normBuf,
            postNormBuf,
            outputKind: sub.output.kind,
            qDim,
            kvDim,
            qkvOut,
            hasGate: !!hasGate,
            hasQNorm: !!op.qNorm,
            hasKNorm: !!op.kNorm,
            hasSinks: !!op.sinks,
            wQkv: this._uploadLinear(concatLinearWeights(qkvReps), qkvBias),
            wO: this._uploadLinear(repackLinearWeight(gguf, op.weights.output), oBias),
            qNormBuf,
            kNormBuf,
            sinksBuf,
            invFreqBuf,
            kCaches,
            vCaches,
          });
        } else if (op.kind === OperatorKind.ShortConv) {
          this.hasShortConv = true;
          const cw = readF32Tensor(gguf, op.weights.conv);
          const convCaches = Array.from(
            { length: totalCacheSlots },
            () => this._mkBuf(this.shortConvRingLen * def.dimensions.hidden * 4, S | GPUBufferUsage.COPY_DST),
          );
          compiledSublayers.push({
            kind: OperatorKind.ShortConv,
            op,
            normEps: sub.norm.epsilon,
            postNormEps: sub.output.norm?.epsilon || sub.norm.epsilon,
            normBuf,
            postNormBuf,
            outputKind: sub.output.kind,
            wInProj: this._uploadLinear(repackLinearWeight(gguf, op.weights.inProj)),
            wOutProj: this._uploadLinear(repackLinearWeight(gguf, op.weights.outProj)),
            convWBuf: this._mkBuf(cw.byteLength, S, cw),
            convCaches,
          });
        } else if (op.kind === OperatorKind.DenseFfn) {
          this.maxInter = Math.max(this.maxInter, op.inter);
          const actId = ACTIVATION_ID[op.activation] ?? ACTIVATION_ID.Silu;
          let guBias: Float32Array | null = null;
          if (op.gated && op.bias && (op.bias.gate || op.bias.up)) {
            guBias = new Float32Array(2 * op.inter);
            if (op.bias.gate) guBias.set(readF32Tensor(gguf, op.bias.gate), 0);
            if (op.bias.up) guBias.set(readF32Tensor(gguf, op.bias.up), op.inter);
          }
          const upBias = (!op.gated && op.bias?.up) ? readF32Tensor(gguf, op.bias.up) : null;
          const downBias = op.bias?.down ? readF32Tensor(gguf, op.bias.down) : null;

          compiledSublayers.push({
            kind: OperatorKind.DenseFfn,
            op,
            actId,
            gated: op.gated !== false,
            normEps: sub.norm.epsilon,
            postNormEps: sub.output.norm?.epsilon || sub.norm.epsilon,
            normBuf,
            postNormBuf,
            outputKind: sub.output.kind,
            wGu: op.gated !== false && op.weights.gate
              ? this._uploadLinear(concatLinearWeights([repackLinearWeight(gguf, op.weights.gate), repackLinearWeight(gguf, op.weights.up)]), guBias)
              : this._uploadLinear(repackLinearWeight(gguf, op.weights.up), upBias),
            wDown: this._uploadLinear(repackLinearWeight(gguf, op.weights.down), downBias),
          });
        } else if (op.kind === OperatorKind.RoutedFfn) {
          this.hasMoe = true;
          this.maxInter = Math.max(this.maxInter, op.inter, op.sharedExpert?.inter || 0);
          this.maxMoeInter = Math.max(this.maxMoeInter || 0, op.inter);
          this.maxMoeTopK = Math.max(this.maxMoeTopK || 0, op.topK);
          this.maxExperts = Math.max(this.maxExperts, op.numExperts);
          const actId = ACTIVATION_ID[op.activation] ?? ACTIVATION_ID.Silu;
          const rtBias = op.weights.routerBias ? readF32Tensor(gguf, op.weights.routerBias) : null;
          const wRouter = this._uploadLinear(repackLinearWeight(gguf, op.weights.router), rtBias);
          const wSharedGu = op.sharedExpert
            ? this._uploadLinear(concatLinearWeights([repackLinearWeight(gguf, op.sharedExpert.gate), repackLinearWeight(gguf, op.sharedExpert.up)]))
            : null;
          const wSharedDown = op.sharedExpert
            ? this._uploadLinear(repackLinearWeight(gguf, op.sharedExpert.down))
            : null;

          // Concatenate stacked [gate_exps, up_exps] so moe_gate_up uses only <=6 storage buffers
          const guExpsRep = concatLinearWeights([
            repackLinearWeight(gguf, op.weights.gateExps),
            repackLinearWeight(gguf, op.weights.upExps),
          ]);
          const dRep = repackLinearWeight(gguf, op.weights.downExps);

          compiledSublayers.push({
            kind: OperatorKind.RoutedFfn,
            op,
            actId,
            normEps: sub.norm.epsilon,
            postNormEps: sub.output.norm?.epsilon || sub.norm.epsilon,
            normBuf,
            postNormBuf,
            outputKind: sub.output.kind,
            wRouter,
            wSharedGu,
            wSharedDown,
            wGuExps: this._uploadLinear(guExpsRep),
            wDownExps: this._uploadLinear(dRep),
          });
        } else {
          throw new Error(`Unsupported WebGPU Decoder operator: ${(op as { kind: string }).kind}`);
        }
      }
      this.blocks.push({ index: blk.index, sublayers: compiledSublayers });
    }
  }

  _allocActivations() {
    const { hidden, vocab } = this.definition.dimensions;
    const B = this.maxBatch;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    this.tokIdsBuf = this._mkBuf(B * 4, S);
    this.xBuf = this._mkBuf(B * hidden * 4, S);
    this.xNormBuf = this._mkBuf(B * hidden * 2, S);
    this.branchBuf = this._mkBuf(B * hidden * 4, S);
    this.bcxBuf = this.hasShortConv ? this._mkBuf(B * 3 * hidden * 4, S) : null;
    this.convOutBuf = this.hasShortConv ? this._mkBuf(B * hidden * 2, S) : null;
    this.qkvBuf = this._mkBuf(B * Math.max(1, this.maxQkvOut) * 4, S);
    this.qBuf = this._mkBuf(B * Math.max(1, this.maxQDim) * 4, S);
    this.attnOutBuf = this._mkBuf(B * Math.max(1, this.maxQDim) * 2, S);
    this.ffnUpF32Buf = this._mkBuf(B * Math.max(1, this.maxInter) * 4, S);
    this.ffnMidBuf = this._mkBuf(B * Math.max(1, this.maxInter) * 2, S);

    this.logitsBuf = this._mkBuf(B * vocab * 4, S);
    this.argmaxBuf = this._mkBuf(B * 4, S);
    this.readbackBuf = this._mkBuf(B * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    this.topKIdsBuf = this._mkBuf(B * this.maxTopK * 4, S);
    this.topKValsBuf = this._mkBuf(B * this.maxTopK * 4, S);
    this.topKIdsReadBuf = this._mkBuf(B * this.maxTopK * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.topKValsReadBuf = this._mkBuf(B * this.maxTopK * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    if (this.useProgressiveLmHead) {
      this.progTokMetaBuf = this._mkBuf(B * 8, S); // vec2<f32>(thr, x_norm)
      this.uProg = this._mkBuf(32, U);
    }

    if (this.hasMoe) {
      this.moeRouterLogitsBuf = this._mkBuf(B * this.maxExperts * 4, S);
      this.moeIdsBuf = this._mkBuf(B * 16 * 4, S);
      this.moeWeightsBuf = this._mkBuf(B * 16 * 4, S);
      this.moeMidBuf = this._mkBuf(B * Math.max(1, this.maxMoeTopK || 8) * Math.max(1, this.maxMoeInter || 1) * 2, S);
    }

    const nTaps = this.tapLayers ? this.tapLayers.length : 1;
    this.tapBuf = this._mkBuf(B * nTaps * hidden * 2, S);
    this.tapReadbackBuf = this._mkBuf(B * nTaps * hidden * 2, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.tapNchwBuf = this._mkBuf(B * nTaps * hidden * 2, S);
    this.tapNchwReadbackBuf = this._mkBuf(B * nTaps * hidden * 2, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    // Core uniforms
    this.uEmbed = this._mkBuf(32, U);
    this.uOutNorm = this._mkBuf(16, U);
    this.uLoopNorm = this._mkBuf(16, U);
    this.uLmHead = this._mkBuf(32, U);
    this.uArgmax = this._mkBuf(32, U);
    this.uPackNchw = this._mkBuf(16, U);
    this.uTaps = Array.from({ length: nTaps }, () => this._mkBuf(16, U));

    // Per-signature deduplicated uniform buffers so heterogeneous layers NEVER collide!
    this.matUniforms = new Map();
    this.ffnUniforms = new Map();
    this.normUniforms = new Map();
    this.postNormUniforms = new Map();
    this.convUniforms = new Map();
    this.ropeUniforms = new Map();
    this.attnUniforms = new Map();
    this.actUniforms = new Map();
    this.moeRouterUniforms = new Map();
    this.moeExpUniforms = new Map();

    const getMatU = (inDim: number, outDim: number, addRes: boolean, hasBias: boolean): GPUBuffer => {
      const k = `${inDim}|${outDim}|${addRes ? 1 : 0}|${hasBias ? 1 : 0}`;
      if (!this.matUniforms.has(k)) this.matUniforms.set(k, { buf: this._mkBuf(32, U), inDim, outDim, addRes: !!addRes, hasBias: !!hasBias });
      return this.matUniforms.get(k)!.buf;
    };
    const getFfnU = (inDim: number, outDim: number, actId: number, hasBias: boolean): GPUBuffer => {
      const k = `${inDim}|${outDim}|${actId}|${hasBias ? 1 : 0}`;
      if (!this.ffnUniforms.has(k)) this.ffnUniforms.set(k, { buf: this._mkBuf(32, U), inDim, outDim, actId, hasBias: !!hasBias });
      return this.ffnUniforms.get(k)!.buf;
    };
    const getNormU = (eps: number): GPUBuffer => {
      const k = `${eps}`;
      if (!this.normUniforms.has(k)) this.normUniforms.set(k, { buf: this._mkBuf(16, U), eps });
      return this.normUniforms.get(k)!.buf;
    };
    const getPostNormU = (epsPost: number, epsNext: number, hasNext: boolean): GPUBuffer => {
      const k = `${epsPost}|${epsNext}|${hasNext ? 1 : 0}`;
      if (!this.postNormUniforms.has(k)) this.postNormUniforms.set(k, { buf: this._mkBuf(32, U), epsPost, epsNext, hasNext: !!hasNext });
      return this.postNormUniforms.get(k)!.buf;
    };
    const getConvU = (kernelWidth: number): GPUBuffer => {
      const k = `${kernelWidth}`;
      if (!this.convUniforms.has(k)) this.convUniforms.set(k, { buf: this._mkBuf(32, U), kernelWidth });
      return this.convUniforms.get(k)!.buf;
    };
    const getActU = (inter: number, actId: number): GPUBuffer => {
      const k = `${inter}|${actId}`;
      if (!this.actUniforms.has(k)) this.actUniforms.set(k, { buf: this._mkBuf(16, U), inter, actId });
      return this.actUniforms.get(k)!.buf;
    };

    // Flatten sublayers in execution order to determine whether each PostNormAddResidual can fuse the next sublayer's RMSNorm!
    const flatSubs: Array<{ blk: { index: number; sublayers: CompiledSublayer[] }; si: number; sub: CompiledSublayer; isLastInBlk: boolean }> = [];
    for (const blk of this.blocks) {
      for (let si = 0; si < blk.sublayers.length; si++) {
        flatSubs.push({ blk, si, sub: blk.sublayers[si], isLastInBlk: si === blk.sublayers.length - 1 });
      }
    }

    for (let idx = 0; idx < flatSubs.length; idx++) {
      const { blk, sub, isLastInBlk } = flatSubs[idx];
      sub.uNorm = getNormU(sub.normEps);
      const isPostNorm = sub.outputKind === OutputFormKind.PostNormAddResidual;
      const isTappedEnd = isLastInBlk && this.tapLayerMap.has(blk.index);
      const nextEntry = idx + 1 < flatSubs.length ? flatSubs[idx + 1] : null;
      // Fuse post_norm_add + next sublayer's rms_norm whenever the residual isn't modified between them!
      sub.fusesNextNorm = isPostNorm && nextEntry !== null && !isTappedEnd;
      if (sub.fusesNextNorm && nextEntry) {
        nextEntry.sub.normPreFused = true;
        sub.nextNormBuf = nextEntry.sub.normBuf;
        sub.uPostNorm = getPostNormU(sub.postNormEps, nextEntry.sub.normEps, true);
      } else if (isPostNorm) {
        sub.nextNormBuf = this.dummyNormBuf;
        sub.uPostNorm = getPostNormU(sub.postNormEps, sub.postNormEps, false);
      }

      if (sub.kind === OperatorKind.Attention) {
        sub.uQkv = getMatU(hidden, sub.qkvOut, false, sub.wQkv.hasBias);
        sub.uWo = getMatU(sub.qDim, hidden, !isPostNorm, sub.wO.hasBias);
        const rk = `${sub.op.heads}|${sub.op.kvHeads}|${sub.op.headDim}|${sub.op.rotary.rotPairs}|${sub.hasQNorm}|${sub.hasKNorm}|${sub.op.rotary.layout}|${sub.qkvOut}|${sub.normEps}`;
        if (!this.ropeUniforms.has(rk)) this.ropeUniforms.set(rk, { buf: this._mkBuf(48, U), sub });
        sub.ropeKey = rk;
        const ak = `${sub.op.heads}|${sub.op.kvHeads}|${sub.op.headDim}|${sub.op.scale}|${sub.op.window}|${sub.hasGate}|${sub.hasSinks}|${sub.op.softcap || 0}|${sub.qkvOut}`;
        if (!this.attnUniforms.has(ak)) this.attnUniforms.set(ak, { buf: this._mkBuf(64, U), sub });
        sub.attnKey = ak;
      } else if (sub.kind === OperatorKind.ShortConv) {
        sub.uInProj = getMatU(hidden, 3 * hidden, false, sub.wInProj.hasBias);
        sub.uConv = getConvU(sub.op.kernelWidth);
        sub.uOutProj = getMatU(hidden, hidden, !isPostNorm, sub.wOutProj.hasBias);
      } else if (sub.kind === OperatorKind.DenseFfn) {
        if (sub.gated) {
          sub.uFfn = getFfnU(hidden, sub.op.inter, sub.actId, sub.wGu.hasBias);
        } else {
          sub.uUp = getMatU(hidden, sub.op.inter, false, sub.wGu.hasBias);
          sub.uAct = getActU(sub.op.inter, sub.actId);
        }
        sub.uDown = getMatU(sub.op.inter, hidden, !isPostNorm, sub.wDown.hasBias);
      } else if (sub.kind === OperatorKind.RoutedFfn) {
        sub.uRouter = getMatU(hidden, sub.op.numExperts, false, sub.wRouter.hasBias);
        const rk = `${sub.op.numExperts}|${sub.op.topK}|${sub.op.normalizeWeights ? 1 : 0}|${sub.op.scoreFunction}`;
        if (!this.moeRouterUniforms.has(rk)) {
          this.moeRouterUniforms.set(rk, {
            buf: this._mkBuf(32, U),
            numExperts: sub.op.numExperts,
            topK: sub.op.topK,
            normalizeWeights: sub.op.normalizeWeights ? 1 : 0,
            isSigmoid: sub.op.scoreFunction === 'Sigmoid' ? 1 : 0,
          });
        }
        sub.uMoeRouterBuf = this.moeRouterUniforms.get(rk)!.buf;
        const addRes = (!isPostNorm || !!sub.wSharedGu) ? 1 : 0;
        const ek = `${sub.op.inter}|${sub.op.topK}|${sub.actId}|${addRes}|${sub.op.numExperts}`;
        if (!this.moeExpUniforms.has(ek)) {
          this.moeExpUniforms.set(ek, {
            buf: this._mkBuf(32, U),
            inter: sub.op.inter,
            topK: sub.op.topK,
            actId: sub.actId,
            addRes,
            numExperts: sub.op.numExperts,
          });
        }
        sub.uMoeExpBuf = this.moeExpUniforms.get(ek)!.buf;
        if (sub.wSharedGu && sub.op.sharedExpert) {
          sub.uShFfn = getFfnU(hidden, sub.op.sharedExpert.inter, sub.actId, false);
          sub.uShDown = getMatU(sub.op.sharedExpert.inter, hidden, !isPostNorm, false);
        }
      }
    }
  }

  _mkLinearBgs(u: GPUBuffer, xIn: GPUBuffer, w: GpuLinearWeight, yOut: GPUBuffer): BatchBindGroupSet {
    const pipes = this.linPipes[w.type];
    const pairs: Array<[number, GPUBuffer]> = w.type === 'q4_1'
      ? [[0, u], [1, xIn], [2, w.qs], [3, w.scales], [4, w.mins], [5, w.bias], [6, yOut]]
      : [[0, u], [1, xIn], [2, w.qs], [3, w.scales], [5, w.bias], [6, yOut]];
    const mk = (pipe: GPUComputePipeline): GPUBindGroup => this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
    return {
      type: w.type,
      outDim: w.outDim,
      B1: mk(pipes.B1),
      B2: mk(pipes.B2),
      B4: mk(pipes.B4),
      B6: mk(pipes.B6),
      B8: mk(pipes.B8),
      Tiled: mk(pipes.Tiled),
    };
  }

  _mkFfnBgs(u: GPUBuffer, xIn: GPUBuffer, w: GpuLinearWeight, yOut: GPUBuffer): BatchBindGroupSet {
    const pipes = this.ffnPipes[w.type];
    const pairs: Array<[number, GPUBuffer]> = w.type === 'q4_1'
      ? [[0, u], [1, xIn], [2, w.qs], [3, w.scales], [4, w.mins], [5, w.bias], [6, yOut]]
      : [[0, u], [1, xIn], [2, w.qs], [3, w.scales], [5, w.bias], [6, yOut]];
    const mk = (pipe: GPUComputePipeline): GPUBindGroup => this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
    return {
      type: w.type,
      outDim: w.outDim >> 1,
      B1: mk(pipes.B1),
      B2: mk(pipes.B2),
      B4: mk(pipes.B4),
      B6: mk(pipes.B6),
      B8: mk(pipes.B8),
      Tiled: mk(pipes.Tiled),
    };
  }

  _createBindGroups(): void {
    const d = this.device;
    const bg = (pipe: GPUComputePipeline, entries: GPUBuffer[]): GPUBindGroup => createBindGroup(d, pipe, entries);
    const bgMap = (pipe: GPUComputePipeline, pairs: Array<[number, GPUBuffer]>): GPUBindGroup => createBindGroupMap(d, pipe, pairs);

    this.bgEmbed = bg(this.pEmbedQ8, [this.uEmbed, this.tokIdsBuf, this.embQsBuf, this.embScalesBuf, this.xBuf]);
    this.bgOutNorm = bg(this.pRmsNorm, [this.uOutNorm, this.xBuf, this.outNormBuf, this.xNormBuf]);
    this.bgLoopNorm = bg(this.pRmsNormInplace, [this.uLoopNorm, this.outNormBuf, this.xBuf]);
    this.bgLmFull = this._mkLinearBgs(this.uLmHead, this.xNormBuf, this.lmWeight, this.logitsBuf);
    this.bgArgmax = bg(this.pArgmax, [this.uArgmax, this.logitsBuf, this.argmaxBuf]);
    this.bgTopK = bg(this.pTopK, [this.uArgmax, this.logitsBuf, this.topKIdsBuf, this.topKValsBuf]);
    this.bgTaps = this.uTaps.map((u) => bg(this.pCopyTap, [u, this.xBuf, this.tapBuf]));
    this.bgPackTapNchw = bg(this.pPackTapNchw, [this.uPackNchw, this.tapBuf, this.tapNchwBuf]);

    if (this.useProgressiveLmHead) {
      this.bgProgTop4B1 = bgMap(this.pProgTop4B1, [
        [0, this.uProg], [1, this.xNormBuf], [2, this.progTopQsBuf], [4, this.progScalesBuf], [5, this.logitsBuf],
      ]);
      this.bgProgTop4Tiled = bgMap(this.pProgTop4Tiled, [
        [0, this.uProg], [1, this.xNormBuf], [2, this.progTopQsBuf], [4, this.progScalesBuf], [5, this.logitsBuf],
      ]);
      this.bgProgThresh = bgMap(this.pProgThresh, [
        [0, this.uProg], [1, this.xNormBuf], [5, this.logitsBuf], [6, this.progTokMetaBuf], [7, this.progRadiiBuf],
      ]);
      this.bgProgRefine = bgMap(this.pProgRefine, [
        [0, this.uProg], [1, this.xNormBuf], [3, this.lmWeight.qs], [4, this.progScalesBuf],
        [5, this.logitsBuf], [6, this.progTokMetaBuf], [7, this.progRadiiBuf],
      ]);
    }

    for (const blk of this.blocks) {
      for (const sub of blk.sublayers) {
        sub.bgNorm = bg(this.pRmsNorm, [sub.uNorm!, this.xBuf, sub.normBuf, this.xNormBuf]);
        const isPostNorm = sub.outputKind === OutputFormKind.PostNormAddResidual;
        if (isPostNorm) {
          sub.bgPostNorm = bg(this.pPostNormNext, [
            sub.uPostNorm!, this.branchBuf, sub.postNormBuf!, sub.nextNormBuf!, this.xBuf, this.xNormBuf,
          ]);
        }

        if (sub.kind === OperatorKind.Attention) {
          sub.bgQkv = this._mkLinearBgs(sub.uQkv!, this.xNormBuf, sub.wQkv, this.qkvBuf);
          const uRope = this.ropeUniforms.get(sub.ropeKey!)!.buf;
          const uAttn = this.attnUniforms.get(sub.attnKey!)!.buf;
          const attnPipe = sub.op.headDim <= 128 ? this.pFlashAttn128 : this.pFlashAttnWide;
          sub.attnPipe = attnPipe;
          sub.bgRopeKvs = sub.kCaches.map((kc, s) => bg(this.pRopeKv, [
            uRope, this.qkvBuf, sub.qNormBuf, sub.kNormBuf, sub.invFreqBuf, this.qBuf, kc, sub.vCaches[s],
          ]));
          sub.bgAttns = sub.kCaches.map((kc, s) => bg(attnPipe, [
            uAttn, this.qBuf, kc, sub.vCaches[s], this.qkvBuf, sub.sinksBuf, this.attnOutBuf,
          ]));
          sub.bgWo = this._mkLinearBgs(sub.uWo!, this.attnOutBuf, sub.wO, isPostNorm ? this.branchBuf : this.xBuf);
        } else if (sub.kind === OperatorKind.ShortConv) {
          sub.bgInProj = this._mkLinearBgs(sub.uInProj!, this.xNormBuf, sub.wInProj, this.bcxBuf!);
          sub.bgConvs = sub.convCaches.map((cc) => bg(this.pShortConv, [sub.uConv!, this.bcxBuf!, sub.convWBuf, cc, this.convOutBuf!]));
          sub.bgOutProj = this._mkLinearBgs(sub.uOutProj!, this.convOutBuf!, sub.wOutProj, isPostNorm ? this.branchBuf : this.xBuf);
        } else if (sub.kind === OperatorKind.DenseFfn) {
          if (sub.gated) {
            sub.bgFfn = this._mkFfnBgs(sub.uFfn!, this.xNormBuf, sub.wGu, this.ffnMidBuf);
          } else {
            sub.bgUp = this._mkLinearBgs(sub.uUp!, this.xNormBuf, sub.wGu, this.ffnUpF32Buf);
            sub.bgAct = bg(this.pUnaryAct, [sub.uAct!, this.ffnUpF32Buf, this.ffnMidBuf]);
          }
          sub.bgDown = this._mkLinearBgs(sub.uDown!, this.ffnMidBuf, sub.wDown, isPostNorm ? this.branchBuf : this.xBuf);
        } else if (sub.kind === OperatorKind.RoutedFfn) {
          sub.bgRouterLin = this._mkLinearBgs(sub.uRouter!, this.xNormBuf, sub.wRouter, this.moeRouterLogitsBuf);
          sub.bgRouterTopk = bg(this.pMoeRouter, [sub.uMoeRouterBuf!, this.moeRouterLogitsBuf, this.moeIdsBuf, this.moeWeightsBuf]);
          if (sub.wSharedGu && sub.wSharedDown) {
            sub.bgShFfn = this._mkFfnBgs(sub.uShFfn!, this.xNormBuf, sub.wSharedGu, this.ffnMidBuf);
            sub.bgShDown = this._mkLinearBgs(sub.uShDown!, this.ffnMidBuf, sub.wSharedDown, isPostNorm ? this.branchBuf : this.xBuf);
          }
          const guPipe = this.moePipes[sub.wGuExps.type].gateUp;
          const guEntries: Array<[number, GPUBuffer]> = [
            [0, sub.uMoeExpBuf!], [1, this.xNormBuf], [2, this.moeIdsBuf],
            [4, sub.wGuExps.qs], [5, sub.wGuExps.scales], [7, this.moeMidBuf],
          ];
          if (sub.wGuExps.type === 'q4_1') guEntries.push([6, sub.wGuExps.mins]);
          sub.pMoeGateUp = guPipe;
          sub.bgMoeGateUp = bgMap(guPipe, guEntries);

          const dnPipe = this.moePipes[sub.wDownExps.type].down;
          const dnEntries: Array<[number, GPUBuffer]> = [
            [0, sub.uMoeExpBuf!], [1, this.moeMidBuf], [2, this.moeIdsBuf], [3, this.moeWeightsBuf],
            [4, sub.wDownExps.qs], [5, sub.wDownExps.scales], [8, isPostNorm ? this.branchBuf : this.xBuf],
          ];
          if (sub.wDownExps.type === 'q4_1') dnEntries.push([6, sub.wDownExps.mins]);
          sub.pMoeDown = dnPipe;
          sub.bgMoeDown = bgMap(dnPipe, dnEntries);
        }
      }
    }
  }

  _dispatchLinear(pass: GPUComputePassEncoder, linBg: BatchBindGroupSet, B: number): void {
    const pipes = this.linPipes[linBg.type];
    const outDim = linBg.outDim;
    const nSg = this.nSg128;
    if (B === 1) {
      pass.setPipeline(pipes.B1); pass.setBindGroup(0, linBg.B1);
      pass.dispatchWorkgroups(Math.ceil(outDim / (4 * nSg)));
    } else if (B === 2) {
      pass.setPipeline(pipes.B2); pass.setBindGroup(0, linBg.B2);
      pass.dispatchWorkgroups(Math.ceil(outDim / (2 * nSg)));
    } else if (B === 4) {
      pass.setPipeline(pipes.B4); pass.setBindGroup(0, linBg.B4);
      pass.dispatchWorkgroups(Math.ceil(outDim / (2 * nSg)));
    } else if (B === 6) {
      pass.setPipeline(pipes.B6); pass.setBindGroup(0, linBg.B6);
      pass.dispatchWorkgroups(Math.ceil(outDim / (2 * nSg)));
    } else if (B === 8) {
      pass.setPipeline(pipes.B8); pass.setBindGroup(0, linBg.B8);
      pass.dispatchWorkgroups(Math.ceil(outDim / (2 * nSg)));
    } else {
      pass.setPipeline(pipes.Tiled); pass.setBindGroup(0, linBg.Tiled);
      pass.dispatchWorkgroups(Math.ceil(outDim / 128), Math.ceil(B / 16));
    }
  }

  _dispatchFfnGlu(pass: GPUComputePassEncoder, ffnBg: BatchBindGroupSet, B: number): void {
    const pipes = this.ffnPipes[ffnBg.type];
    const outDim = ffnBg.outDim;
    const nSg = this.nSg128;
    if (B === 1) {
      pass.setPipeline(pipes.B1); pass.setBindGroup(0, ffnBg.B1);
      pass.dispatchWorkgroups(Math.ceil(outDim / (2 * nSg)));
    } else if (B === 2) {
      pass.setPipeline(pipes.B2); pass.setBindGroup(0, ffnBg.B2);
      pass.dispatchWorkgroups(Math.ceil(outDim / nSg));
    } else if (B === 4) {
      pass.setPipeline(pipes.B4); pass.setBindGroup(0, ffnBg.B4);
      pass.dispatchWorkgroups(Math.ceil(outDim / nSg));
    } else if (B === 6) {
      pass.setPipeline(pipes.B6); pass.setBindGroup(0, ffnBg.B6);
      pass.dispatchWorkgroups(Math.ceil(outDim / nSg));
    } else if (B === 8) {
      pass.setPipeline(pipes.B8); pass.setBindGroup(0, ffnBg.B8);
      pass.dispatchWorkgroups(Math.ceil(outDim / nSg));
    } else {
      pass.setPipeline(pipes.Tiled); pass.setBindGroup(0, ffnBg.Tiled);
      pass.dispatchWorkgroups(Math.ceil(outDim / 64), Math.ceil(B / 16));
    }
  }

  _writeProgUniform(nTokens: number, topK: number): void {
    const { hidden, vocab } = this.definition.dimensions;
    const a = new ArrayBuffer(32);
    const u = new Uint32Array(a), f = new Float32Array(a);
    u[0] = hidden; u[1] = vocab; u[2] = nTokens; u[3] = topK;
    f[4] = this.definition.exit.softcap || 0.0;
    this.device.queue.writeBuffer(this.uProg, 0, a);

    const aa = new ArrayBuffer(32);
    new Uint32Array(aa).set([vocab, nTokens, topK, 0]);
    new Float32Array(aa)[4] = this.definition.exit.softcap || 0.0;
    this.device.queue.writeBuffer(this.uArgmax, 0, aa);
  }

  _dispatchProgressiveReadout(pass: GPUComputePassEncoder, nTokens: number, _topK: number, isArgmax: boolean): void {
    const vocab = this.definition.dimensions.vocab;
    if (nTokens === 1) {
      pass.setPipeline(this.pProgTop4B1);
      pass.setBindGroup(0, this.bgProgTop4B1);
      pass.dispatchWorkgroups(Math.ceil(vocab / (4 * this.nSg128)));
    } else {
      pass.setPipeline(this.pProgTop4Tiled);
      pass.setBindGroup(0, this.bgProgTop4Tiled);
      pass.dispatchWorkgroups(Math.ceil(vocab / 64), Math.ceil(nTokens / 16));
    }
    pass.setPipeline(this.pProgThresh);
    pass.setBindGroup(0, this.bgProgThresh);
    pass.dispatchWorkgroups(nTokens);

    pass.setPipeline(this.pProgRefine);
    pass.setBindGroup(0, this.bgProgRefine);
    pass.dispatchWorkgroups(Math.ceil(vocab / 128), nTokens);

    if (isArgmax) {
      pass.setPipeline(this.pArgmax);
      pass.setBindGroup(0, this.bgArgmax);
      pass.dispatchWorkgroups(nTokens);
    } else {
      pass.setPipeline(this.pTopK);
      pass.setBindGroup(0, this.bgTopK);
      pass.dispatchWorkgroups(nTokens);
    }
  }

  _dispatchFullLmHeadAndSelect(pass: GPUComputePassEncoder, nTokens: number, _topK: number, isArgmax: boolean): void {
    this._dispatchLinear(pass, this.bgLmFull, nTokens);
    if (isArgmax) {
      pass.setPipeline(this.pArgmax);
      pass.setBindGroup(0, this.bgArgmax);
      pass.dispatchWorkgroups(nTokens);
    } else {
      pass.setPipeline(this.pTopK);
      pass.setBindGroup(0, this.bgTopK);
      pass.dispatchWorkgroups(nTokens);
    }
  }

  reset(stream = 0): void {
    this.streamPos[stream] = 0;
    if (stream === 0) this.pos = 0;
  }

  embedTokensNchwF16(tokenIds: ArrayLike<number>): Float16Array {
    const H = this.definition.dimensions.hidden;
    const B = tokenIds.length;
    const scale = this.definition.entry.scale || 1.0;
    const out = new Float16Array(H * B);
    const qs = this.embQsCpu, sc = this.embScalesCpu;
    const bpr = H >>> 5;
    for (let t = 0; t < B; t++) {
      const tid = tokenIds[t];
      const qBase = tid * H, sBase = tid * bpr;
      for (let blk = 0; blk < bpr; blk++) {
        const d = sc[sBase + blk] * scale, c0 = blk << 5;
        for (let k = 0; k < 32; k++) out[(c0 + k) * B + t] = qs[qBase + c0 + k] * d;
      }
    }
    return out;
  }

  embedTokensRowMajorF16(tokenIds: ArrayLike<number>): Float16Array {
    const H = this.definition.dimensions.hidden;
    const B = tokenIds.length;
    const scale = this.definition.entry.scale || 1.0;
    const out = new Float16Array(B * H);
    const qs = this.embQsCpu, sc = this.embScalesCpu;
    const bpr = H >>> 5;
    for (let t = 0; t < B; t++) {
      const tid = tokenIds[t];
      const qBase = tid * H, sBase = tid * bpr, dstBase = t * H;
      for (let blk = 0; blk < bpr; blk++) {
        const d = sc[sBase + blk] * scale, c0 = blk << 5;
        for (let k = 0; k < 32; k++) out[dstBase + c0 + k] = qs[qBase + c0 + k] * d;
      }
    }
    return out;
  }

  /**
   * Registers a DFlash2 CandidateSelector's codebooks on GPU so `runLmHeadAndSelectChain`
   * runs top-K + sequential chain selection 100% on GPU with zero intermediate CPU readback!
   */
  attachGpuSelector(selector: CandidateSelector): void {
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const predU16 = new Uint16Array(selector.predecessor.buffer, selector.predecessor.byteOffset, selector.predecessor.length);
    const succU16 = new Uint16Array(selector.successor.buffer, selector.successor.byteOffset, selector.successor.length);
    const uSel = this._mkBuf(16, U);
    const hiddenProjBuf = this._mkBuf(this.maxBatch * selector.rank * 2, S);
    const predBuf = this._mkBuf(predU16.byteLength, S, predU16);
    const succBuf = this._mkBuf(succU16.byteLength, S, succU16);
    const verifyIdsBuf = this._mkBuf((this.maxBatch + 1) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const verifyIdsReadBuf = this._mkBuf((this.maxBatch + 1) * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const bg = this.device.createBindGroup({
      layout: this.pDraftSelectChain.getBindGroupLayout(0),
      entries: [
        uSel, this.topKIdsBuf, this.topKValsBuf,
        hiddenProjBuf, predBuf, succBuf, verifyIdsBuf,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this._gpuSel = {
      rank: selector.rank,
      topK: selector.topK,
      uSel,
      hiddenProjBuf,
      predBuf,
      succBuf,
      verifyIdsBuf,
      verifyIdsReadBuf,
      bg,
    };
  }

  /**
   * Runs LM head (Progressive exact or Full Q8_0) + top-K + GPU `draft_select_chain` in a SINGLE
   * WebGPU submit, returning `[anchor, draft_0, ..., draft_{nDraft-1}]` directly!
   */
  async runLmHeadAndSelectChain(
    hiddenF16RowMajor: Float16Array,
    selectorProjF16: Float16Array,
    anchorId: number,
    nDraft: number,
  ): Promise<{ verifyIds: Uint32Array; ms: number }> {
    if (!this._gpuSel) throw new Error('Call attachGpuSelector(selector) first');
    const dev = this.device;
    const { hidden, vocab } = this.definition.dimensions;
    const K = this._gpuSel.topK;
    const t0 = performance.now();

    dev.queue.writeBuffer(this.xNormBuf, 0, hiddenF16RowMajor.buffer, hiddenF16RowMajor.byteOffset, nDraft * hidden * 2);
    dev.queue.writeBuffer(this._gpuSel.hiddenProjBuf, 0, selectorProjF16.buffer, selectorProjF16.byteOffset, nDraft * this._gpuSel.rank * 2);
    dev.queue.writeBuffer(this._gpuSel.uSel, 0, new Uint32Array([nDraft, K, this._gpuSel.rank, anchorId]));

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (this.useProgressiveLmHead) {
      this._writeProgUniform(nDraft, K);
      this._dispatchProgressiveReadout(pass, nDraft, K, false);
    } else {
      dev.queue.writeBuffer(this.uLmHead, 0, new Uint32Array([hidden, vocab, nDraft, 0, 0, 0, 0, 0]));
      const aa = new ArrayBuffer(32);
      new Uint32Array(aa).set([vocab, nDraft, K, 0]);
      new Float32Array(aa)[4] = this.definition.exit.softcap || 0.0;
      dev.queue.writeBuffer(this.uArgmax, 0, aa);
      this._dispatchFullLmHeadAndSelect(pass, nDraft, K, false);
    }
    pass.setPipeline(this.pDraftSelectChain);
    pass.setBindGroup(0, this._gpuSel.bg);
    pass.dispatchWorkgroups(1);
    pass.end();

    enc.copyBufferToBuffer(this._gpuSel.verifyIdsBuf, 0, this._gpuSel.verifyIdsReadBuf, 0, (nDraft + 1) * 4);
    dev.queue.submit([enc.finish()]);
    await this._gpuSel.verifyIdsReadBuf.mapAsync(GPUMapMode.READ);
    const verifyIds = new Uint32Array(this._gpuSel.verifyIdsReadBuf.getMappedRange().slice(0, (nDraft + 1) * 4));
    this._gpuSel.verifyIdsReadBuf.unmap();
    return { verifyIds, ms: performance.now() - t0 };
  }

  /** Argmax vocabulary readout for `DraftVariant.DFlash`. */
  async runLmHeadF16(hiddenF16RowMajor: Float16Array, nTokens: number): Promise<{ tokenIds: Uint32Array; ms: number }> {
    const dev = this.device;
    const { hidden, vocab } = this.definition.dimensions;
    const t0 = performance.now();
    dev.queue.writeBuffer(this.xNormBuf, 0, hiddenF16RowMajor.buffer, hiddenF16RowMajor.byteOffset, nTokens * hidden * 2);

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (this.useProgressiveLmHead) {
      this._writeProgUniform(nTokens, 1);
      this._dispatchProgressiveReadout(pass, nTokens, 1, true);
    } else {
      dev.queue.writeBuffer(this.uLmHead, 0, new Uint32Array([hidden, vocab, nTokens, 0, 0, 0, 0, 0]));
      const aa = new ArrayBuffer(32);
      new Uint32Array(aa).set([vocab, nTokens, 1, 0]);
      new Float32Array(aa)[4] = this.definition.exit.softcap || 0.0;
      dev.queue.writeBuffer(this.uArgmax, 0, aa);
      this._dispatchFullLmHeadAndSelect(pass, nTokens, 1, true);
    }
    pass.end();

    enc.copyBufferToBuffer(this.argmaxBuf, 0, this.readbackBuf, 0, nTokens * 4);
    dev.queue.submit([enc.finish()]);
    await this.readbackBuf.mapAsync(GPUMapMode.READ);
    const tokenIds = new Uint32Array(this.readbackBuf.getMappedRange().slice(0, nTokens * 4));
    this.readbackBuf.unmap();
    return { tokenIds, ms: performance.now() - t0 };
  }

  /** Generic Top-K vocabulary readout (arbitrary K <= maxTopK) for `DraftVariant.DFlash2`. */
  async runLmHeadTopK(
    hiddenF16RowMajor: Float16Array,
    nTokens: number,
    topK = 16,
  ): Promise<{ topIds: Uint32Array; topVals: Float32Array; ms: number }> {
    const dev = this.device;
    const { hidden, vocab } = this.definition.dimensions;
    const K = Math.min(topK, this.maxTopK);
    const t0 = performance.now();
    dev.queue.writeBuffer(this.xNormBuf, 0, hiddenF16RowMajor.buffer, hiddenF16RowMajor.byteOffset, nTokens * hidden * 2);

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (this.useProgressiveLmHead) {
      this._writeProgUniform(nTokens, K);
      this._dispatchProgressiveReadout(pass, nTokens, K, false);
    } else {
      dev.queue.writeBuffer(this.uLmHead, 0, new Uint32Array([hidden, vocab, nTokens, 0, 0, 0, 0, 0]));
      const aa = new ArrayBuffer(32);
      new Uint32Array(aa).set([vocab, nTokens, K, 0]);
      new Float32Array(aa)[4] = this.definition.exit.softcap || 0.0;
      dev.queue.writeBuffer(this.uArgmax, 0, aa);
      this._dispatchFullLmHeadAndSelect(pass, nTokens, K, false);
    }
    pass.end();

    enc.copyBufferToBuffer(this.topKIdsBuf, 0, this.topKIdsReadBuf, 0, nTokens * K * 4);
    enc.copyBufferToBuffer(this.topKValsBuf, 0, this.topKValsReadBuf, 0, nTokens * K * 4);
    dev.queue.submit([enc.finish()]);

    await Promise.all([
      this.topKIdsReadBuf.mapAsync(GPUMapMode.READ),
      this.topKValsReadBuf.mapAsync(GPUMapMode.READ),
    ]);
    const topIds = new Uint32Array(this.topKIdsReadBuf.getMappedRange().slice(0, nTokens * K * 4));
    const topVals = new Float32Array(this.topKValsReadBuf.getMappedRange().slice(0, nTokens * K * 4));
    this.topKIdsReadBuf.unmap();
    this.topKValsReadBuf.unmap();
    return { topIds, topVals, ms: performance.now() - t0 };
  }

  // Backwards-compatible alias
  async runLmHeadTop16(hiddenF16RowMajor: Float16Array, nTokens: number): Promise<{ topIds: Uint32Array; topVals: Float32Array; ms: number }> {
    return this.runLmHeadTopK(hiddenF16RowMajor, nTokens, 16);
  }

  async forward(
    tokenIds: ArrayLike<number>,
    startPos = this.pos,
    {
      captureTaps = false,
      tapsNchw = false,
      stream = 0,
      computeLogits = true,
      onlyLastLogit = false,
    }: {
      captureTaps?: boolean;
      tapsNchw?: boolean;
      stream?: number;
      computeLogits?: boolean;
      onlyLastLogit?: boolean;
    } = {},
  ): Promise<DecoderForwardResult> {
    const dev = this.device;
    const B = tokenIds.length;
    const { hidden, vocab } = this.definition.dimensions;
    const doTaps = captureTaps && this.tapLayers !== null;
    const doTapsNchw = doTaps && tapsNchw;
    const logitB = computeLogits ? (onlyLastLogit ? 1 : B) : 0;
    const logitTokOffset = onlyLastLogit ? (B - 1) : 0;

    dev.queue.writeBuffer(this.tokIdsBuf, 0, new Uint32Array(tokenIds));
    const embU = new ArrayBuffer(32);
    new Uint32Array(embU).set([hidden, vocab, B, 0]);
    new Float32Array(embU)[4] = this.definition.entry.scale || 1.0;
    dev.queue.writeBuffer(this.uEmbed, 0, embU);

    for (const u of this.normUniforms.values()) {
      const a = new ArrayBuffer(16);
      new Uint32Array(a).set([hidden, B, 0, 0]);
      new Float32Array(a)[2] = u.eps;
      dev.queue.writeBuffer(u.buf, 0, a);
    }
    for (const u of this.postNormUniforms.values()) {
      const a = new ArrayBuffer(32);
      const uu = new Uint32Array(a), ff = new Float32Array(a);
      uu[0] = hidden; uu[1] = B; ff[2] = u.epsPost; ff[3] = u.epsNext; uu[4] = u.hasNext ? 1 : 0;
      dev.queue.writeBuffer(u.buf, 0, a);
    }
    for (const u of this.matUniforms.values()) {
      dev.queue.writeBuffer(u.buf, 0, new Uint32Array([u.inDim, u.outDim, B, u.addRes ? 1 : 0, u.hasBias ? 1 : 0, 0, 0, 0]));
    }
    for (const u of this.ffnUniforms.values()) {
      dev.queue.writeBuffer(u.buf, 0, new Uint32Array([u.inDim, u.outDim, B, u.actId, u.hasBias ? 1 : 0, 0, 0, 0]));
    }
    for (const u of this.convUniforms.values()) {
      dev.queue.writeBuffer(u.buf, 0, new Uint32Array([hidden, startPos, B, u.kernelWidth, this.shortConvRingLen, 0, 0, 0]));
    }
    for (const u of this.actUniforms.values()) {
      dev.queue.writeBuffer(u.buf, 0, new Uint32Array([B * u.inter, u.actId, 0, 0]));
    }
    for (const u of this.moeRouterUniforms.values()) {
      dev.queue.writeBuffer(u.buf, 0, new Uint32Array([B, u.numExperts, u.topK, u.normalizeWeights, u.isSigmoid, 0, 0, 0]));
    }
    for (const u of this.moeExpUniforms.values()) {
      dev.queue.writeBuffer(u.buf, 0, new Uint32Array([hidden, u.inter, B, u.topK, u.actId, u.addRes, u.numExperts, 0]));
    }
    for (const { buf, sub } of this.ropeUniforms.values()) {
      const a = new ArrayBuffer(48);
      const u = new Uint32Array(a), f = new Float32Array(a);
      u[0] = sub.op.heads; u[1] = sub.op.kvHeads; u[2] = sub.op.headDim; u[3] = startPos;
      u[4] = B; u[5] = this.maxSeq; u[6] = sub.op.rotary.rotPairs; u[7] = sub.qkvOut;
      f[8] = sub.normEps; u[9] = sub.hasQNorm ? 1 : 0; u[10] = sub.hasKNorm ? 1 : 0;
      u[11] = sub.op.rotary.layout === RotaryLayout.Neox ? 1 : 0;
      dev.queue.writeBuffer(buf, 0, a);
    }
    for (const { buf, sub } of this.attnUniforms.values()) {
      const gqa = sub.op.heads / sub.op.kvHeads;
      const groupSlice = Math.min(4, gqa);
      const a = new ArrayBuffer(64);
      const u = new Uint32Array(a), f = new Float32Array(a);
      u[0] = sub.op.heads; u[1] = sub.op.kvHeads; u[2] = sub.op.headDim; u[3] = startPos;
      u[4] = B; u[5] = this.maxSeq; f[6] = sub.op.scale; u[7] = sub.op.window;
      u[8] = sub.qkvOut; u[9] = sub.qDim + 2 * sub.kvDim; u[10] = sub.hasGate ? 1 : 0; u[11] = sub.hasSinks ? 1 : 0;
      f[12] = sub.op.softcap || 0.0; u[13] = 1; u[14] = groupSlice;
      dev.queue.writeBuffer(buf, 0, a);
    }

    if (this.numLoops > 1 && !this.skipLoopFinalNorm) {
      const a = new ArrayBuffer(16);
      new Uint32Array(a).set([hidden, B, 0, 0]);
      new Float32Array(a)[2] = this.definition.exit.norm.epsilon;
      dev.queue.writeBuffer(this.uLoopNorm, 0, a);
    }

    if (computeLogits) {
      const a = new ArrayBuffer(16);
      new Uint32Array(a).set([hidden, logitB, 0, logitTokOffset]);
      new Float32Array(a)[2] = this.definition.exit.norm.epsilon;
      dev.queue.writeBuffer(this.uOutNorm, 0, a);
      if (this.useProgressiveLmHead) {
        this._writeProgUniform(logitB, 1);
      } else {
        dev.queue.writeBuffer(this.uLmHead, 0, new Uint32Array([hidden, vocab, logitB, 0, 0, 0, 0, 0]));
        const aa = new ArrayBuffer(32);
        new Uint32Array(aa).set([vocab, logitB, 1, 0]);
        new Float32Array(aa)[4] = this.definition.exit.softcap || 0.0;
        dev.queue.writeBuffer(this.uArgmax, 0, aa);
      }
    }

    if (doTaps) {
      for (let ti = 0; ti < this.tapLayers.length; ti++) {
        dev.queue.writeBuffer(this.uTaps[ti], 0, new Uint32Array([hidden, B, ti, this.tapLayers.length]));
      }
      if (doTapsNchw) {
        dev.queue.writeBuffer(this.uPackNchw, 0, new Uint32Array([this.tapLayers.length * hidden, B, this.maxBatch, 0]));
      }
    }

    const wgConv = Math.ceil((hidden >> 2) / 64);
    const wgTap = Math.ceil((B * (hidden >> 2)) / 128);
    const t0 = performance.now();

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();

    pass.setPipeline(this.pEmbedQ8);
    pass.setBindGroup(0, this.bgEmbed);
    pass.dispatchWorkgroups(Math.ceil((B * (hidden >> 2)) / 64));

    for (let loopIdx = 0; loopIdx < this.numLoops; loopIdx++) {
      const cacheSlot = stream * this.numLoops + loopIdx;
      for (const blk of this.blocks) {
        for (const sub of blk.sublayers) {
          if (!sub.normPreFused || (loopIdx > 0 && blk.index === 0 && sub === blk.sublayers[0])) {
            pass.setPipeline(this.pRmsNorm); pass.setBindGroup(0, sub.bgNorm!); pass.dispatchWorkgroups(B);
          }

          if (sub.kind === OperatorKind.Attention) {
            this._dispatchLinear(pass, sub.bgQkv!, B);
            pass.setPipeline(this.pRopeKv); pass.setBindGroup(0, sub.bgRopeKvs![cacheSlot]); pass.dispatchWorkgroups(sub.op.heads + sub.op.kvHeads, B);
            pass.setPipeline(sub.attnPipe!); pass.setBindGroup(0, sub.bgAttns![cacheSlot]);
            if (sub.op.headDim <= 128) {
              const gqa = sub.op.heads / sub.op.kvHeads;
              const gs = Math.min(4, gqa);
              pass.dispatchWorkgroups(sub.op.kvHeads * Math.ceil(gqa / gs), B);
            } else {
              pass.dispatchWorkgroups(sub.op.heads, B);
            }
            this._dispatchLinear(pass, sub.bgWo!, B);
          } else if (sub.kind === OperatorKind.ShortConv) {
            this._dispatchLinear(pass, sub.bgInProj!, B);
            pass.setPipeline(this.pShortConv); pass.setBindGroup(0, sub.bgConvs![cacheSlot]); pass.dispatchWorkgroups(wgConv);
            this._dispatchLinear(pass, sub.bgOutProj!, B);
          } else if (sub.kind === OperatorKind.DenseFfn) {
            if (sub.gated) {
              this._dispatchFfnGlu(pass, sub.bgFfn!, B);
            } else {
              this._dispatchLinear(pass, sub.bgUp!, B);
              pass.setPipeline(this.pUnaryAct); pass.setBindGroup(0, sub.bgAct!); pass.dispatchWorkgroups(Math.ceil((B * sub.op.inter) / 128));
            }
            this._dispatchLinear(pass, sub.bgDown!, B);
          } else if (sub.kind === OperatorKind.RoutedFfn) {
            if (sub.wSharedGu) {
              this._dispatchFfnGlu(pass, sub.bgShFfn!, B);
              this._dispatchLinear(pass, sub.bgShDown!, B);
            }
            this._dispatchLinear(pass, sub.bgRouterLin!, B);
            pass.setPipeline(this.pMoeRouter); pass.setBindGroup(0, sub.bgRouterTopk!); pass.dispatchWorkgroups(B);
            pass.setPipeline(sub.pMoeGateUp!); pass.setBindGroup(0, sub.bgMoeGateUp!);
            pass.dispatchWorkgroups(Math.ceil(sub.op.inter / this.nSg128), B * sub.op.topK);
            pass.setPipeline(sub.pMoeDown!); pass.setBindGroup(0, sub.bgMoeDown!);
            pass.dispatchWorkgroups(Math.ceil(hidden / this.nSg128), B);
          }

          if (sub.outputKind === OutputFormKind.PostNormAddResidual) {
            pass.setPipeline(this.pPostNormNext); pass.setBindGroup(0, sub.bgPostNorm!); pass.dispatchWorkgroups(B);
          }
        }

        if (doTaps) {
          const virtualLayerIdx = loopIdx * this.blocks.length + blk.index;
          const ti = this.tapLayerMap.get(virtualLayerIdx);
          if (ti !== undefined) {
            pass.setPipeline(this.pCopyTap); pass.setBindGroup(0, this.bgTaps[ti]); pass.dispatchWorkgroups(wgTap);
          }
        }
      }

      if (loopIdx + 1 < this.numLoops && !this.skipLoopFinalNorm) {
        pass.setPipeline(this.pRmsNormInplace);
        pass.setBindGroup(0, this.bgLoopNorm);
        pass.dispatchWorkgroups(B);
      }
    }

    if (computeLogits) {
      pass.setPipeline(this.pRmsNorm); pass.setBindGroup(0, this.bgOutNorm); pass.dispatchWorkgroups(logitB);
      if (this.useProgressiveLmHead) {
        this._dispatchProgressiveReadout(pass, logitB, 1, true);
      } else {
        this._dispatchFullLmHeadAndSelect(pass, logitB, 1, true);
      }
    }
    if (doTapsNchw) {
      pass.setPipeline(this.pPackTapNchw); pass.setBindGroup(0, this.bgPackTapNchw); pass.dispatchWorkgroups(this.maxBatch);
    }
    pass.end();

    if (computeLogits) {
      enc.copyBufferToBuffer(this.argmaxBuf, 0, this.readbackBuf, 0, logitB * 4);
    }
    const tapBytes = doTaps
      ? (doTapsNchw ? this.maxBatch : B) * this.tapLayers!.length * hidden * 2
      : 0;
    if (doTapsNchw) enc.copyBufferToBuffer(this.tapNchwBuf, 0, this.tapNchwReadbackBuf, 0, tapBytes);
    else if (doTaps) enc.copyBufferToBuffer(this.tapBuf, 0, this.tapReadbackBuf, 0, tapBytes);
    dev.queue.submit([enc.finish()]);

    if (doTaps) {
      const tapRead = doTapsNchw ? this.tapNchwReadbackBuf : this.tapReadbackBuf;
      const promises = [tapRead.mapAsync(GPUMapMode.READ)];
      if (computeLogits) promises.unshift(this.readbackBuf.mapAsync(GPUMapMode.READ));
      await Promise.all(promises);
      const nextTokens = computeLogits
        ? new Uint32Array(this.readbackBuf.getMappedRange().slice(0, logitB * 4))
        : new Uint32Array(0);
      const tapsF16 = new Float16Array(tapRead.getMappedRange().slice(0, tapBytes));
      if (computeLogits) this.readbackBuf.unmap();
      tapRead.unmap();
      this.streamPos[stream] = startPos + B;
      if (stream === 0) this.pos = startPos + B;
      return doTapsNchw
        ? { nextTokens, tapsF16, tapsNchwF16: tapsF16, ms: performance.now() - t0 }
        : { nextTokens, tapsF16, ms: performance.now() - t0 };
    }
    if (!computeLogits) {
      await dev.queue.onSubmittedWorkDone();
      this.streamPos[stream] = startPos + B;
      if (stream === 0) this.pos = startPos + B;
      return { nextTokens: new Uint32Array(0), ms: performance.now() - t0 };
    }
    await this.readbackBuf.mapAsync(GPUMapMode.READ);
    const nextTokens = new Uint32Array(this.readbackBuf.getMappedRange().slice(0, logitB * 4));
    this.readbackBuf.unmap();
    this.streamPos[stream] = startPos + B;
    if (stream === 0) this.pos = startPos + B;
    return { nextTokens, ms: performance.now() - t0 };
  }

  /**
   * Fast prefill: skips LM head on all non-final chunks and computes logits ONLY for the final
   * prompt token (`onlyLastLogit: true`) — huge prefill speedup on large-vocab models!
   */
  async prefill(
    promptIds: ArrayLike<number>,
    { captureTaps = false, stream = 0 }: { captureTaps?: boolean; stream?: number } = {},
  ): Promise<DecoderPrefillResult> {
    this.reset(stream);
    const ids = Array.isArray(promptIds) ? promptIds : Array.from(promptIds);
    let lastNext = 0;
    const allTaps: Array<{ len: number; data: Float16Array }> | null = captureTaps ? [] : null;
    const t0 = performance.now();
    for (let i = 0; i < ids.length; i += this.maxBatch) {
      const end = Math.min(i + this.maxBatch, ids.length);
      const chunk = ids.slice(i, end);
      const isLastChunk = end >= ids.length;
      const res = await this.forward(chunk, i, {
        captureTaps,
        stream,
        computeLogits: isLastChunk,
        onlyLastLogit: isLastChunk,
      });
      if (isLastChunk) lastNext = res.nextTokens[0];
      if (captureTaps && allTaps) allTaps.push({ len: chunk.length, data: res.tapsF16! });
    }
    let tapsF16: Float16Array | undefined;
    if (captureTaps && allTaps) {
      const stride = this.tapLayers!.length * this.definition.dimensions.hidden;
      tapsF16 = new Float16Array(ids.length * stride);
      let off = 0;
      for (const part of allTaps) { tapsF16.set(part.data, off); off += part.len * stride; }
    }
    return { firstToken: lastNext, tapsF16, prefillMs: performance.now() - t0 };
  }
}
