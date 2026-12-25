// Tsunami Generic WebGPU Draft Executor.
//
// Interprets ANY Magnitude-aligned `DraftDefinition` contract (`families/contracts.js`)
// with zero model-family hardcoding:
//   - Supports BOTH `.safetensors` and `.gguf` draft artifacts
//   - Supports BOTH `DraftVariant.DFlash` and `DraftVariant.DFlash2` (optional `BlockConvolutions`
//     with arbitrary kernel width K, optional `CandidateSelector`, optional QK-norm)
//   - Dynamic `headDim` (64..512), per-layer `blockAttention[l]`, precomputed RoPE `inv_freq`
//   - Uses upgraded 128-thread `WGSL_LINEAR_Q8_0` (with `add_residual`), fused `WGSL_FFN_GLU_Q8_0`
//     (zero `guBuf`), and Magnitude's fused `dyn_conv_residual_norm` (register-cached 1-pass)!

import {
  readF32Tensor,
  readSafetensorAsF16,
  repackAnyToQ8SplitSOA,
  type GgufArtifact,
  type SafetensorsArtifact,
} from '../../core/gguf.ts';
import { CandidateSelector, type DraftArtifact } from '../../core/draft-method.ts';
import type { DraftExecutor, DraftStepResult } from '../../core/speculative-runner.ts';
import {
  ACTIVATION_ID,
  WGSL_FFN_GLU_Q8_0,
  WGSL_LINEAR_Q8_0,
  buildRopeInvFreqs,
  createAlignedBuffer,
  createBindGroup,
  createBindGroupMap,
} from './ops.ts';
import {
  BlockAttention,
  DraftVariant,
  RotaryLayout,
  validateDraftDefinition,
  type AttentionOperator,
  type DenseFfnOperator,
  type DraftDefinition,
} from '../../families/contracts.ts';

const WGSL_DRAFT_OPS = /* wgsl */ `
enable f16;
enable subgroups;

struct NormP { hidden: u32, batch: u32, eps: f32, _p: u32 };
@group(0) @binding(0) var<uniform> np: NormP;
@group(0) @binding(1) var<storage, read> n_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> n_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> n_out: array<vec4<f16>>;
var<workgroup> wg_s: array<f32, 32>;

@compute @workgroup_size(256)
fn rms_norm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x; if (t >= np.batch) { return; }
  let hv4 = np.hidden >> 2u; let base = t * hv4;
  var ss: f32 = 0.0;
  for (var i = lid.x; i < hv4; i += 256u) { let v = n_in[base + i]; ss += dot(v, v); }
  ss = subgroupAdd(ss);
  if (lane == 0u) { wg_s[sg] = ss; }
  workgroupBarrier();
  let n_sg = 256u / sg_size;
  var tot: f32 = 0.0; for (var s: u32 = 0u; s < n_sg; s++) { tot += wg_s[s]; }
  let inv = inverseSqrt(tot / f32(np.hidden) + np.eps);
  for (var i = lid.x; i < hv4; i += 256u) { n_out[base + i] = vec4<f16>(n_in[base + i] * inv * n_w[i]); }
}

// Generic arbitrary-kernel-width K grouped dynamic causal convolution (input half 0)
struct DynConvP {
  hidden: u32, batch: u32, groups: u32, group_sz: u32,
  kernel_k: u32, eps: f32, has_next_norm: u32, _p0: u32,
};
@group(0) @binding(0) var<uniform> dcp: DynConvP;
@group(0) @binding(1) var<storage, read> xn: array<f16>;
@group(0) @binding(2) var<storage, read> dyn: array<f32>;
@group(0) @binding(3) var<storage, read> base_k: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_conv: array<f16>;

@compute @workgroup_size(64)
fn dyn_conv_input(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let t = gid.y;
  if (c >= dcp.hidden || t >= dcp.batch) { return; }
  let g = c / dcp.group_sz; let G = dcp.groups; let H = dcp.hidden; let K = dcp.kernel_k;
  let dBase = t * 2u * K * G;
  var acc: f32 = 0.0;
  for (var o: u32 = 0u; o < K; o++) {
    if (o <= t) {
      let coeff = base_k[o * H + c] + dyn[dBase + o * G + g];
      acc = fma(coeff, f32(xn[(t - o) * H + c]), acc);
    }
  }
  out_conv[t * H + c] = f16(acc);
}

// Fused DFlash2 half-1 grouped dynamic causal conv + residual + next sublayer RMSNorm
// (ported from Magnitude draft_convolve_residual_norm.metal!)
@group(0) @binding(0) var<uniform> dcp2: DynConvP;
@group(0) @binding(1) var<storage, read> sub_out: array<f32>;
@group(0) @binding(2) var<storage, read> dyn2: array<f32>;
@group(0) @binding(3) var<storage, read> base_k2: array<f32>;
@group(0) @binding(4) var<storage, read> next_norm_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> res_io: array<f32>;
@group(0) @binding(6) var<storage, read_write> next_norm_out: array<f16>;
var<workgroup> dc_wg_s: array<f32, 32>;

@compute @workgroup_size(256)
fn dyn_conv_residual_norm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x;
  if (t >= dcp2.batch) { return; }
  let H = dcp2.hidden; let G = dcp2.groups; let K = dcp2.kernel_k;
  let dBase = t * 2u * K * G + K * G;
  let bHalf1 = K * H;
  let n_sg = 256u / sg_size;

  var ss: f32 = 0.0;
  for (var c = lid.x; c < H; c += 256u) {
    let g = c / dcp2.group_sz;
    var acc: f32 = 0.0;
    for (var o: u32 = 0u; o < K; o++) {
      if (o <= t) {
        let coeff = base_k2[bHalf1 + o * H + c] + dyn2[dBase + o * G + g];
        acc = fma(coeff, sub_out[(t - o) * H + c], acc);
      }
    }
    let v = res_io[t * H + c] + acc;
    res_io[t * H + c] = v;
    ss = fma(v, v, ss);
  }

  if (dcp2.has_next_norm != 0u) {
    ss = subgroupAdd(ss);
    if (lane == 0u) { dc_wg_s[sg] = ss; }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var s: u32 = 0u; s < n_sg; s++) { tot += dc_wg_s[s]; }
    let inv = inverseSqrt(tot / f32(H) + dcp2.eps);
    for (var c = lid.x; c < H; c += 256u) {
      next_norm_out[t * H + c] = f16(res_io[t * H + c] * inv * next_norm_w[c]);
    }
  }
}

// Generic Dynamic-headDim QK-RMSNorm (optional) + Precomputed-Freq RoPE + KV Cache write
struct DraftRopeP {
  n_heads: u32, n_kv_heads: u32, head_dim: u32, pos: u32,
  batch: u32, kv_dst_base: u32, kv_stride: u32, qkv_stride: u32,
  eps: f32, kv_only: u32, is_neox: u32, has_qk_norm: u32,
};
@group(0) @binding(0) var<uniform> rp: DraftRopeP;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> qn_w: array<f32>;
@group(0) @binding(3) var<storage, read> kn_w: array<f32>;
@group(0) @binding(4) var<storage, read> inv_freqs: array<f32>;
@group(0) @binding(5) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> k_cache: array<f16>;
@group(0) @binding(7) var<storage, read_write> v_cache: array<f16>;

@compute @workgroup_size(32)
fn draft_rope_kv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.y; if (t >= rp.batch) { return; }
  let D = rp.head_dim; let half_d = D >> 1u;
  let q_dim = rp.n_heads * D; let kv_dim = rp.n_kv_heads * D;
  let is_q = (rp.kv_only == 0u) && (wid.x < rp.n_heads);
  let h = select(select(wid.x - rp.n_heads, wid.x, rp.kv_only != 0u), wid.x, is_q);
  if (!is_q && h >= rp.n_kv_heads) { return; }

  let src_base = select(
    t * rp.qkv_stride + select(q_dim, 0u, rp.kv_only != 0u) + h * D,
    t * rp.qkv_stride + h * D,
    is_q
  );
  let v_base = t * rp.qkv_stride + select(q_dim, 0u, rp.kv_only != 0u) + kv_dim + h * D;

  var inv: f32 = 1.0;
  if (rp.has_qk_norm != 0u) {
    var ss: f32 = 0.0;
    for (var i = lid.x; i < D; i += 32u) { let v = qkv[src_base + i]; ss += v * v; }
    ss = subgroupAdd(ss);
    inv = inverseSqrt(ss / f32(D) + rp.eps);
  }

  let p_pos = f32(rp.pos + t);
  let q_dst = (t * rp.n_heads + h) * D;
  let k_dst = (h * rp.kv_stride + (rp.kv_dst_base + t)) * D;

  for (var j = lid.x; j < half_d; j += 32u) {
    let ia = select(j * 2u, j, rp.is_neox != 0u);
    let ib = select(j * 2u + 1u, j + half_d, rp.is_neox != 0u);
    var a = qkv[src_base + ia]; var b = qkv[src_base + ib];
    if (rp.has_qk_norm != 0u) {
      if (is_q) { a *= inv * qn_w[ia]; b *= inv * qn_w[ib]; }
      else { a *= inv * kn_w[ia]; b *= inv * kn_w[ib]; }
    }
    let ang = p_pos * inv_freqs[j];
    let c = cos(ang); let s = sin(ang);
    let ra = a * c - b * s; let rb = a * s + b * c;

    if (is_q) {
      q_out[q_dst + ia] = ra; q_out[q_dst + ib] = rb;
    } else {
      k_cache[k_dst + ia] = f16(ra); k_cache[k_dst + ib] = f16(rb);
      v_cache[k_dst + j] = f16(qkv[v_base + j]);
      v_cache[k_dst + j + half_d] = f16(qkv[v_base + j + half_d]);
    }
  }
}

// Generic Dynamic-headDim exp2 Draft Flash-GQA (works for headDim 64, 80, 96, 128, 256!)
struct DraftAttnP {
  n_heads: u32, n_kv_heads: u32, head_dim: u32, ctx_len: u32,
  max_ctx: u32, batch: u32, causal: u32, scale_log2e: f32,
};
@group(0) @binding(0) var<uniform> ap: DraftAttnP;
@group(0) @binding(1) var<storage, read> q_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_buf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> v_buf: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<vec4<f16>>;

@compute @workgroup_size(32)
fn draft_flash_gqa(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x; let t = wid.y;
  if (h >= ap.n_heads || t >= ap.batch) { return; }
  let gqa = ap.n_heads / ap.n_kv_heads;
  let kvh = h / gqa;
  let d_v4 = ap.head_dim >> 2u;
  let chunks = (d_v4 + 31u) >> 5u; // 1 for d<=128, 2 for d=256, 4 for d=512
  let q_base = (t * ap.n_heads + h) * d_v4;
  let kv_stride = ap.max_ctx + ap.batch;
  let kv_head_base = kvh * kv_stride * d_v4;

  var qv: array<vec4<f32>, 4>;
  var acc: array<vec4<f32>, 4>;
  for (var c: u32 = 0u; c < 4u; c++) {
    let idx = lid.x + c * 32u;
    qv[c] = select(vec4<f32>(0.0), q_buf[q_base + min(idx, d_v4 - 1u)] * ap.scale_log2e, idx < d_v4);
    acc[c] = vec4<f32>(0.0);
  }

  var m: f32 = -1e30; var l: f32 = 0.0;
  for (var k: u32 = 0u; k < ap.ctx_len; k++) {
    let kb = kv_head_base + k * d_v4;
    var dot_s: f32 = 0.0;
    for (var c: u32 = 0u; c < chunks; c++) {
      let idx = lid.x + c * 32u;
      if (idx < d_v4) { dot_s += dot(qv[c], vec4<f32>(k_buf[kb + idx])); }
    }
    let sc = subgroupAdd(dot_s);
    let mn = max(m, sc); let al = exp2(m - mn); let bt = exp2(sc - mn);
    l = l * al + bt;
    for (var c: u32 = 0u; c < chunks; c++) {
      let idx = lid.x + c * 32u;
      let vv = select(vec4<f32>(0.0), vec4<f32>(v_buf[kb + min(idx, d_v4 - 1u)]), idx < d_v4);
      acc[c] = fma(vv, vec4<f32>(bt), acc[c] * al);
    }
    m = mn;
  }
  let b_end = select(ap.batch, t + 1u, ap.causal != 0u);
  for (var k: u32 = 0u; k < b_end; k++) {
    let kb = kv_head_base + (ap.max_ctx + k) * d_v4;
    var dot_s: f32 = 0.0;
    for (var c: u32 = 0u; c < chunks; c++) {
      let idx = lid.x + c * 32u;
      if (idx < d_v4) { dot_s += dot(qv[c], vec4<f32>(k_buf[kb + idx])); }
    }
    let sc = subgroupAdd(dot_s);
    let mn = max(m, sc); let al = exp2(m - mn); let bt = exp2(sc - mn);
    l = l * al + bt;
    for (var c: u32 = 0u; c < chunks; c++) {
      let idx = lid.x + c * 32u;
      let vv = select(vec4<f32>(0.0), vec4<f32>(v_buf[kb + min(idx, d_v4 - 1u)]), idx < d_v4);
      acc[c] = fma(vv, vec4<f32>(bt), acc[c] * al);
    }
    m = mn;
  }
  let inv_l = 1.0 / l;
  for (var c: u32 = 0u; c < chunks; c++) {
    let idx = lid.x + c * 32u;
    if (idx < d_v4) { out_buf[q_base + idx] = vec4<f16>(acc[c] * inv_l); }
  }
}

struct CvtP { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> cvp: CvtP;
@group(0) @binding(1) var<storage, read> cv_in_f16: array<f16>;
@group(0) @binding(2) var<storage, read_write> cv_out_f32: array<f32>;
@compute @workgroup_size(64)
fn f16_to_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < cvp.len) { cv_out_f32[gid.x] = f32(cv_in_f16[gid.x]); }
}

@group(0) @binding(0) var<uniform> cvp2: CvtP;
@group(0) @binding(1) var<storage, read> cv_in_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> cv_out_f16: array<f16>;
@compute @workgroup_size(64)
fn f32_to_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < cvp2.len) { cv_out_f16[gid.x] = f16(cv_in_f32[gid.x]); }
}
`;

function quantizeF16ToQ8SplitSOA(f16: Float16Array, outC: number, inC: number): { qs: Uint32Array; scales: Uint16Array } {
  const bpr = inC >>> 5;
  const totalBlocks = outC * bpr;
  const qs = new Uint32Array(totalBlocks * 8);
  const qsI8 = new Int8Array(qs.buffer);
  const scales = new Uint16Array(totalBlocks);
  const scalesF16 = new Float16Array(scales.buffer);
  for (let b = 0; b < totalBlocks; b++) {
    const off = b << 5;
    let maxAbs = 0;
    for (let k = 0; k < 32; k++) { const a = Math.abs(f16[off + k]); if (a > maxAbs) maxAbs = a; }
    const d = maxAbs > 0 ? maxAbs / 127.0 : 1.0;
    const inv = maxAbs > 0 ? 127.0 / maxAbs : 0.0;
    scalesF16[b] = d;
    for (let k = 0; k < 32; k++) qsI8[off + k] = Math.max(-127, Math.min(127, Math.round(f16[off + k] * inv)));
  }
  return { qs, scales };
}

export interface WebGpuDraftOptions {
  maxCtxSeq?: number;
  numStreams?: number;
}

interface GpuQ8Buf {
  qs: GPUBuffer;
  scales: GPUBuffer;
}

interface CompiledDraftLayer {
  index: number;
  isNeox: boolean;
  causal: boolean;
  hasQkNorm: boolean;
  actId: number;
  inNorm: GPUBuffer;
  postNorm: GPUBuffer;
  qNorm: GPUBuffer;
  kNorm: GPUBuffer;
  invFreqBuf: GPUBuffer;
  wKvCtx: GpuQ8Buf;
  wQkv: GpuQ8Buf;
  wO: GpuQ8Buf;
  wGu: GpuQ8Buf;
  wDown: GpuQ8Buf;
  kCaches: GPUBuffer[];
  vCaches: GPUBuffer[];
  uRopeCtx: GPUBuffer;
  uRopeQ: GPUBuffer;
  uAttn: GPUBuffer;
  attnConvBase?: GPUBuffer;
  wAttnConvProj?: GpuQ8Buf;
  mlpConvBase?: GPUBuffer;
  wMlpConvProj?: GpuQ8Buf;
  bgKvCtx: GPUBindGroup;
  bgRopeCtxs: GPUBindGroup[];
  bgInNorm: GPUBindGroup;
  bgQkv: GPUBindGroup;
  bgRopeQs: GPUBindGroup[];
  bgAttns: GPUBindGroup[];
  bgWo: GPUBindGroup;
  bgPostNorm: GPUBindGroup;
  bgFfnGlu: GPUBindGroup;
  bgDown: GPUBindGroup;
  bgAttnDynProj?: GPUBindGroup;
  bgAttnDynIn?: GPUBindGroup;
  bgAttnDynResNorm?: GPUBindGroup;
  bgMlpDynProj?: GPUBindGroup;
  bgMlpDynIn?: GPUBindGroup;
  bgMlpDynResNorm?: GPUBindGroup;
}

export class WebGpuDraftExecutor implements DraftExecutor {
  readonly backend = 'webgpu' as const;
  readonly device: GPUDevice;
  readonly artifact: DraftArtifact;
  readonly isGguf: boolean;
  readonly definition: DraftDefinition;
  readonly maxCtxSeq: number;
  readonly numStreams: number;
  ctxLen: number;
  readonly streamCtxLen: number[];
  readonly selector: CandidateSelector | null;
  buildMs = 0;

  private pGemm!: GPUComputePipeline;
  private pFfnGlu!: GPUComputePipeline;
  private pRmsNorm!: GPUComputePipeline;
  private pDynIn!: GPUComputePipeline;
  private pDynResNorm!: GPUComputePipeline;
  private pRopeKv!: GPUComputePipeline;
  private pAttn!: GPUComputePipeline;
  private pF16ToF32!: GPUComputePipeline;
  private pF32ToF16!: GPUComputePipeline;
  private dummyF32Buf!: GPUBuffer;
  private wFc!: GpuQ8Buf;
  private hNormW!: GPUBuffer;
  private outNormW!: GPUBuffer;
  private wSelHidden: GpuQ8Buf | null = null;
  private layers: CompiledDraftLayer[] = [];

  private tapsBuf!: GPUBuffer;
  private fcOutBuf!: GPUBuffer;
  private ctxNormBuf!: GPUBuffer;
  private kvCtxBuf!: GPUBuffer;
  private xInF16Buf!: GPUBuffer;
  private xBuf!: GPUBuffer;
  private xNormBuf!: GPUBuffer;
  private dynBuf: GPUBuffer | null = null;
  private xConvBuf: GPUBuffer | null = null;
  private qkvBuf!: GPUBuffer;
  private qBuf!: GPUBuffer;
  private attnOutBuf!: GPUBuffer;
  private subOutBuf!: GPUBuffer;
  private swiBuf!: GPUBuffer;
  private selF32Buf: GPUBuffer | null = null;
  private selF16Buf: GPUBuffer | null = null;
  private hReadBuf!: GPUBuffer;
  private selReadBuf: GPUBuffer | null = null;

  private uFc!: GPUBuffer;
  private uNormCtx!: GPUBuffer;
  private uKvCtx!: GPUBuffer;
  private uCvtIn!: GPUBuffer;
  private uNorm!: GPUBuffer;
  private uDynProj!: GPUBuffer;
  private uDynConv!: GPUBuffer;
  private uQkv!: GPUBuffer;
  private uWo!: GPUBuffer;
  private uFfn!: GPUBuffer;
  private uDown!: GPUBuffer;
  private uSel!: GPUBuffer;
  private uCvtSel!: GPUBuffer;

  private bgFc!: GPUBindGroup;
  private bgHNorm!: GPUBindGroup;
  private bgCvtIn!: GPUBindGroup;
  private bgOutNorm!: GPUBindGroup;
  private bgSel: GPUBindGroup | null = null;
  private bgCvtSel: GPUBindGroup | null = null;

  constructor(
    device: GPUDevice,
    artifact: DraftArtifact,
    draftDef: DraftDefinition,
    { maxCtxSeq = 512, numStreams = 1 }: WebGpuDraftOptions = {},
  ) {
    this.device = device;
    this.artifact = artifact;
    this.isGguf = 'version' in artifact && 'meta' in artifact;
    this.definition = validateDraftDefinition(draftDef);
    this.maxCtxSeq = maxCtxSeq;
    this.numStreams = Math.max(1, numStreams);
    this.ctxLen = 0;
    this.streamCtxLen = new Array(this.numStreams).fill(0);

    this.selector = draftDef.method.variant === DraftVariant.DFlash2 && draftDef.method.selector
      ? new CandidateSelector(artifact, draftDef.method.selector)
      : null;
  }

  _mkBuf(size: number, usage: GPUBufferUsageFlags, data: ArrayBufferView | null = null): GPUBuffer {
    return createAlignedBuffer(this.device, size, usage, data);
  }

  _readQ8(outC: number, inC: number, name: string): { qs: Uint32Array; scales: Uint16Array } {
    if (this.isGguf) return repackAnyToQ8SplitSOA(this.artifact as GgufArtifact, name);
    return quantizeF16ToQ8SplitSOA(readSafetensorAsF16(this.artifact as SafetensorsArtifact, name), outC, inC);
  }

  _uploadQ8(outC: number, inC: number, name: string): GpuQ8Buf {
    const { qs, scales } = this._readQ8(outC, inC, name);
    return { qs: this._mkBuf(qs.byteLength, GPUBufferUsage.STORAGE, qs), scales: this._mkBuf(scales.byteLength, GPUBufferUsage.STORAGE, scales) };
  }

  _uploadConcatQ8(specs: Array<[number, number, string]>): GpuQ8Buf {
    const parts = specs.map(([oc, ic, name]) => this._readQ8(oc, ic, name));
    let tq = 0, ts = 0;
    for (const p of parts) { tq += p.qs.length; ts += p.scales.length; }
    const qs = new Uint32Array(tq), scales = new Uint16Array(ts);
    let oq = 0, os = 0;
    for (const p of parts) { qs.set(p.qs, oq); oq += p.qs.length; scales.set(p.scales, os); os += p.scales.length; }
    return { qs: this._mkBuf(qs.byteLength, GPUBufferUsage.STORAGE, qs), scales: this._mkBuf(scales.byteLength, GPUBufferUsage.STORAGE, scales) };
  }

  _uploadF32(name: string): GPUBuffer {
    let f32: Float32Array;
    if (this.isGguf) {
      f32 = readF32Tensor(this.artifact as GgufArtifact, name);
    } else {
      const f16 = readSafetensorAsF16(this.artifact as SafetensorsArtifact, name);
      f32 = new Float32Array(f16.length);
      for (let i = 0; i < f16.length; i++) f32[i] = f16[i];
    }
    return this._mkBuf(f32.byteLength, GPUBufferUsage.STORAGE, f32);
  }

  async init(): Promise<this> {
    const t0 = performance.now();
    const d = this.device;
    const def = this.definition;
    const { hidden, inter, nHeads, nKvHeads, headDim } = def.dimensions;
    const B = def.blockSize;
    const S = this.maxCtxSeq;
    const hasConv = !!def.convolutions;
    const convK = def.convolutions ? def.convolutions.kernel : 2;
    const convGroup = def.convolutions ? def.convolutions.group : 16;
    const G = Math.round(hidden / convGroup);
    const qDim = nHeads * headDim;
    const kvDim = nKvHeads * headDim;
    const inCh = def.taps.length * hidden;
    const selectorRank = this.selector && def.method.selector ? def.method.selector.rank : 0;

    const mLin = d.createShaderModule({ code: WGSL_LINEAR_Q8_0 });
    const mFfn = d.createShaderModule({ code: WGSL_FFN_GLU_Q8_0 });
    const mOps = d.createShaderModule({ code: WGSL_DRAFT_OPS });
    const pipe = (m: GPUShaderModule, e: string): GPUComputePipeline =>
      d.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: e } });
    this.pGemm = pipe(mLin, 'gemm_q8_0_tiled');
    this.pFfnGlu = pipe(mFfn, 'ffn_glu_q8_0_tiled');
    this.pRmsNorm = pipe(mOps, 'rms_norm');
    this.pDynIn = pipe(mOps, 'dyn_conv_input');
    this.pDynResNorm = pipe(mOps, 'dyn_conv_residual_norm');
    this.pRopeKv = pipe(mOps, 'draft_rope_kv');
    this.pAttn = pipe(mOps, 'draft_flash_gqa');
    this.pF16ToF32 = pipe(mOps, 'f16_to_f32');
    this.pF32ToF16 = pipe(mOps, 'f32_to_f16');

    const ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    this.dummyF32Buf = this._mkBuf(Math.max(16, headDim * 4), GPUBufferUsage.STORAGE, new Float32Array(Math.max(4, headDim)).fill(1.0));

    this.wFc = this._uploadQ8(hidden, inCh, def.fusion.projection);
    this.hNormW = this._uploadF32(def.fusion.norm.weight);
    this.outNormW = this._uploadF32(def.outputNorm.weight);
    this.wSelHidden = this.selector && def.method.selector ? this._uploadQ8(selectorRank, hidden, def.method.selector.hidden) : null;

    this.layers = [];
    const kvBytes = nKvHeads * (S + B) * headDim * 2;
    for (let l = 0; l < def.blocks.length; l++) {
      const blk = def.blocks[l];
      const attnSub = blk.sublayers[0], ffnSub = blk.sublayers[1];
      const attn = attnSub.operator as AttentionOperator;
      const ffn = ffnSub.operator as DenseFfnOperator;
      const invFreqs = buildRopeInvFreqs(headDim, attn.rotary.rotPairs, attn.rotary.theta, attn.rotary.scaling ?? null);
      const layer = {
        index: l,
        isNeox: attn.rotary.layout === RotaryLayout.Neox,
        causal: def.blockAttention[l] === BlockAttention.Causal,
        hasQkNorm: !!(attn.qNorm && attn.kNorm),
        actId: ACTIVATION_ID[ffn.activation] ?? ACTIVATION_ID.Silu,
        inNorm: this._uploadF32(attnSub.norm.weight),
        postNorm: this._uploadF32(ffnSub.norm.weight),
        qNorm: attn.qNorm ? this._uploadF32(attn.qNorm.weight) : this.dummyF32Buf,
        kNorm: attn.kNorm ? this._uploadF32(attn.kNorm.weight) : this.dummyF32Buf,
        invFreqBuf: this._mkBuf(invFreqs.byteLength, GPUBufferUsage.STORAGE, invFreqs),
        wKvCtx: this._uploadConcatQ8([[kvDim, hidden, attn.weights.k], [kvDim, hidden, attn.weights.v]]),
        wQkv: this._uploadConcatQ8([[qDim, hidden, attn.weights.q], [kvDim, hidden, attn.weights.k], [kvDim, hidden, attn.weights.v]]),
        wO: this._uploadQ8(hidden, qDim, attn.weights.output),
        wGu: this._uploadConcatQ8([[inter, hidden, ffn.weights.gate!], [inter, hidden, ffn.weights.up]]),
        wDown: this._uploadQ8(hidden, inter, ffn.weights.down),
        kCaches: Array.from({ length: this.numStreams }, () => this._mkBuf(kvBytes, ST)),
        vCaches: Array.from({ length: this.numStreams }, () => this._mkBuf(kvBytes, ST)),
        uRopeCtx: this._mkBuf(48, U),
        uRopeQ: this._mkBuf(48, U),
        uAttn: this._mkBuf(32, U),
      } as CompiledDraftLayer;
      if (hasConv && def.convolutions) {
        const cl = def.convolutions.layers[l];
        layer.attnConvBase = this._uploadF32(cl.attention.base);
        layer.wAttnConvProj = this._uploadQ8(2 * convK * G, hidden, cl.attention.projection);
        layer.mlpConvBase = this._uploadF32(cl.feedForward.base);
        layer.wMlpConvProj = this._uploadQ8(2 * convK * G, hidden, cl.feedForward.projection);
      }
      this.layers.push(layer);
    }

    this.tapsBuf = this._mkBuf(B * inCh * 2, ST);
    this.fcOutBuf = this._mkBuf(B * hidden * 4, ST);
    this.ctxNormBuf = this._mkBuf(B * hidden * 2, ST);
    this.kvCtxBuf = this._mkBuf(B * 2 * kvDim * 4, ST);
    this.xInF16Buf = this._mkBuf(B * hidden * 2, ST);
    this.xBuf = this._mkBuf(B * hidden * 4, ST);
    this.xNormBuf = this._mkBuf(B * hidden * 2, ST);
    this.dynBuf = hasConv ? this._mkBuf(B * 2 * convK * G * 4, ST) : null;
    this.xConvBuf = hasConv ? this._mkBuf(B * hidden * 2, ST) : null;
    this.qkvBuf = this._mkBuf(B * (qDim + 2 * kvDim) * 4, ST);
    this.qBuf = this._mkBuf(B * qDim * 4, ST);
    this.attnOutBuf = this._mkBuf(B * qDim * 2, ST);
    this.subOutBuf = this._mkBuf(B * hidden * 4, ST);
    this.swiBuf = this._mkBuf(B * inter * 2, ST);
    this.selF32Buf = this.selector ? this._mkBuf(B * selectorRank * 4, ST) : null;
    this.selF16Buf = this.selector ? this._mkBuf(B * selectorRank * 2, ST) : null;
    this.hReadBuf = this._mkBuf((B - 1) * hidden * 2, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.selReadBuf = this.selector ? this._mkBuf((B - 1) * selectorRank * 2, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST) : null;

    this.uFc = this._mkBuf(32, U); this.uNormCtx = this._mkBuf(16, U); this.uKvCtx = this._mkBuf(32, U);
    this.uCvtIn = this._mkBuf(16, U); this.uNorm = this._mkBuf(16, U);
    this.uDynProj = this._mkBuf(32, U); this.uDynConv = this._mkBuf(32, U);
    this.uQkv = this._mkBuf(32, U); this.uWo = this._mkBuf(32, U);
    this.uFfn = this._mkBuf(32, U); this.uDown = this._mkBuf(32, U);
    this.uSel = this._mkBuf(32, U); this.uCvtSel = this._mkBuf(16, U);

    const bg = (p: GPUComputePipeline, bufs: GPUBuffer[]): GPUBindGroup => createBindGroup(d, p, bufs);
    const bgMap = (p: GPUComputePipeline, pairs: Array<[number, GPUBuffer]>): GPUBindGroup => createBindGroupMap(d, p, pairs);
    const linBg = (u: GPUBuffer, xIn: GPUBuffer, w: GpuQ8Buf, yOut: GPUBuffer): GPUBindGroup =>
      bgMap(this.pGemm, [[0, u], [1, xIn], [2, w.qs], [3, w.scales], [5, this.dummyF32Buf], [6, yOut]]);
    const opInBuf = (hasConv ? this.xConvBuf! : this.xNormBuf);

    this.bgFc = linBg(this.uFc, this.tapsBuf, this.wFc, this.fcOutBuf);
    this.bgHNorm = bg(this.pRmsNorm, [this.uNormCtx, this.fcOutBuf, this.hNormW, this.ctxNormBuf]);
    this.bgCvtIn = bg(this.pF16ToF32, [this.uCvtIn, this.xInF16Buf, this.xBuf]);
    this.bgOutNorm = bg(this.pRmsNorm, [this.uNorm, this.xBuf, this.outNormW, this.xNormBuf]);
    if (this.selector && this.wSelHidden && this.selF32Buf && this.selF16Buf) {
      this.bgSel = linBg(this.uSel, this.xNormBuf, this.wSelHidden, this.selF32Buf);
      this.bgCvtSel = bg(this.pF32ToF16, [this.uCvtSel, this.selF32Buf, this.selF16Buf]);
    }

    for (let l = 0; l < this.layers.length; l++) {
      const L = this.layers[l];
      const nextLayerInNorm = l + 1 < this.layers.length ? this.layers[l + 1].inNorm : this.outNormW;

      L.bgKvCtx = linBg(this.uKvCtx, this.ctxNormBuf, L.wKvCtx, this.kvCtxBuf);
      L.bgRopeCtxs = Array.from({ length: this.numStreams }, (_, s) =>
        bg(this.pRopeKv, [L.uRopeCtx, this.kvCtxBuf, L.qNorm, L.kNorm, L.invFreqBuf, this.qBuf, L.kCaches[s], L.vCaches[s]]),
      );
      L.bgInNorm = bg(this.pRmsNorm, [this.uNorm, this.xBuf, L.inNorm, this.xNormBuf]);
      L.bgQkv = linBg(this.uQkv, opInBuf, L.wQkv, this.qkvBuf);
      L.bgRopeQs = Array.from({ length: this.numStreams }, (_, s) =>
        bg(this.pRopeKv, [L.uRopeQ, this.qkvBuf, L.qNorm, L.kNorm, L.invFreqBuf, this.qBuf, L.kCaches[s], L.vCaches[s]]),
      );
      L.bgAttns = Array.from({ length: this.numStreams }, (_, s) =>
        bg(this.pAttn, [L.uAttn, this.qBuf, L.kCaches[s], L.vCaches[s], this.attnOutBuf]),
      );
      L.bgWo = linBg(this.uWo, this.attnOutBuf, L.wO, hasConv ? this.subOutBuf : this.xBuf);
      L.bgPostNorm = bg(this.pRmsNorm, [this.uNorm, this.xBuf, L.postNorm, this.xNormBuf]);
      L.bgFfnGlu = bgMap(this.pFfnGlu, [[0, this.uFfn], [1, opInBuf], [2, L.wGu.qs], [3, L.wGu.scales], [5, this.dummyF32Buf], [6, this.swiBuf]]);
      L.bgDown = linBg(this.uDown, this.swiBuf, L.wDown, hasConv ? this.subOutBuf : this.xBuf);
      if (hasConv && this.dynBuf && this.xConvBuf) {
        L.bgAttnDynProj = linBg(this.uDynProj, this.xNormBuf, L.wAttnConvProj!, this.dynBuf);
        L.bgAttnDynIn = bg(this.pDynIn, [this.uDynConv, this.xNormBuf, this.dynBuf, L.attnConvBase!, this.xConvBuf]);
        L.bgAttnDynResNorm = bg(this.pDynResNorm, [
          this.uDynConv, this.subOutBuf, this.dynBuf, L.attnConvBase!, L.postNorm, this.xBuf, this.xNormBuf,
        ]);
        L.bgMlpDynProj = linBg(this.uDynProj, this.xNormBuf, L.wMlpConvProj!, this.dynBuf);
        L.bgMlpDynIn = bg(this.pDynIn, [this.uDynConv, this.xNormBuf, this.dynBuf, L.mlpConvBase!, this.xConvBuf]);
        L.bgMlpDynResNorm = bg(this.pDynResNorm, [
          this.uDynConv, this.subOutBuf, this.dynBuf, L.mlpConvBase!, nextLayerInNorm, this.xBuf, this.xNormBuf,
        ]);
      }
    }

    this.buildMs = performance.now() - t0;
    return this;
  }

  reset(stream = 0): void {
    this.streamCtxLen[stream] = 0;
    if (stream === 0) this.ctxLen = 0;
  }

  async ingestContext(tapsRowMajor: Float16Array, nTokens: number, startPos: number, stream = 0): Promise<number> {
    const t0 = performance.now();
    const dev = this.device;
    const def = this.definition;
    const { hidden, nHeads, nKvHeads, headDim } = def.dimensions;
    const B = def.blockSize, S = this.maxCtxSeq;
    const inCh = def.taps.length * hidden, kvDim = nKvHeads * headDim;
    const rmsEps = def.fusion.norm.epsilon;

    for (let offset = 0; offset < nTokens; offset += B) {
      const cnt = Math.min(B, nTokens - offset);
      if (startPos + offset + cnt > S) throw new Error('WebGPU Draft ctx overflow');
      dev.queue.writeBuffer(this.tapsBuf, 0, tapsRowMajor.buffer, tapsRowMajor.byteOffset + offset * inCh * 2, cnt * inCh * 2);
      dev.queue.writeBuffer(this.uFc, 0, new Uint32Array([inCh, hidden, cnt, 0, 0, 0, 0, 0]));
      const na = new ArrayBuffer(16);
      new Uint32Array(na)[0] = hidden; new Uint32Array(na)[1] = cnt; new Float32Array(na)[2] = rmsEps;
      dev.queue.writeBuffer(this.uNormCtx, 0, na);
      dev.queue.writeBuffer(this.uKvCtx, 0, new Uint32Array([hidden, 2 * kvDim, cnt, 0, 0, 0, 0, 0]));

      for (const L of this.layers) {
        const ra = new ArrayBuffer(48);
        const ru = new Uint32Array(ra), rf = new Float32Array(ra);
        ru[0] = nHeads; ru[1] = nKvHeads; ru[2] = headDim; ru[3] = startPos + offset;
        ru[4] = cnt; ru[5] = startPos + offset; ru[6] = S + B; ru[7] = 2 * kvDim;
        rf[8] = rmsEps; ru[9] = 1; ru[10] = L.isNeox ? 1 : 0; ru[11] = L.hasQkNorm ? 1 : 0;
        dev.queue.writeBuffer(L.uRopeCtx, 0, ra);
      }

      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pGemm); pass.setBindGroup(0, this.bgFc); pass.dispatchWorkgroups(Math.ceil(hidden / 128), Math.ceil(cnt / 16));
      pass.setPipeline(this.pRmsNorm); pass.setBindGroup(0, this.bgHNorm); pass.dispatchWorkgroups(cnt);
      for (const L of this.layers) {
        pass.setPipeline(this.pGemm); pass.setBindGroup(0, L.bgKvCtx); pass.dispatchWorkgroups(Math.ceil((2 * kvDim) / 128), Math.ceil(cnt / 16));
        pass.setPipeline(this.pRopeKv); pass.setBindGroup(0, L.bgRopeCtxs[stream]); pass.dispatchWorkgroups(nKvHeads, cnt);
      }
      pass.end();
      dev.queue.submit([enc.finish()]);
      this.streamCtxLen[stream] = startPos + offset + cnt;
      if (stream === 0) this.ctxLen = this.streamCtxLen[0];
    }
    await dev.queue.onSubmittedWorkDone();
    return performance.now() - t0;
  }

  async stepAndDraft(
    tapsInput: Float16Array,
    nTapTokens: number,
    tapStartPos: number,
    noiseEmbRowMajorF16: Float16Array,
    startPos: number,
    stream = 0,
  ): Promise<DraftStepResult> {
    const t0 = performance.now();
    if (nTapTokens > 0) {
      await this.ingestContext(tapsInput, nTapTokens, tapStartPos, stream);
    }
    const res = await this.draftBlock(noiseEmbRowMajorF16, startPos, stream);
    return { ...res, ms: performance.now() - t0 };
  }

  async draftBlock(noiseEmbRowMajorF16: Float16Array, startPos: number, stream = 0): Promise<DraftStepResult> {
    const t0 = performance.now();
    const dev = this.device;
    const def = this.definition;
    const { hidden, inter, nHeads, nKvHeads, headDim } = def.dimensions;
    const B = def.blockSize, S = this.maxCtxSeq;
    const hasConv = !!def.convolutions;
    const convK = def.convolutions ? def.convolutions.kernel : 2;
    const convGroup = def.convolutions ? def.convolutions.group : 16;
    const G = Math.round(hidden / convGroup);
    const qDim = nHeads * headDim, kvDim = nKvHeads * headDim;
    const rmsEps = def.outputNorm.epsilon;
    const selectorRank = this.selector && def.method.selector ? def.method.selector.rank : 0;
    const scaleLog2e = (1.0 / Math.sqrt(headDim)) * 1.4426950408889634;

    dev.queue.writeBuffer(this.xInF16Buf, 0, noiseEmbRowMajorF16.buffer, noiseEmbRowMajorF16.byteOffset, B * hidden * 2);
    dev.queue.writeBuffer(this.uCvtIn, 0, new Uint32Array([B * hidden, 0, 0, 0]));
    const na = new ArrayBuffer(16);
    new Uint32Array(na)[0] = hidden; new Uint32Array(na)[1] = B; new Float32Array(na)[2] = rmsEps;
    dev.queue.writeBuffer(this.uNorm, 0, na);
    if (hasConv) {
      dev.queue.writeBuffer(this.uDynProj, 0, new Uint32Array([hidden, 2 * convK * G, B, 0, 0, 0, 0, 0]));
      const dca = new ArrayBuffer(32);
      const dcu = new Uint32Array(dca), dcf = new Float32Array(dca);
      dcu[0] = hidden; dcu[1] = B; dcu[2] = G; dcu[3] = convGroup;
      dcu[4] = convK; dcf[5] = rmsEps; dcu[6] = 1;
      dev.queue.writeBuffer(this.uDynConv, 0, dca);
    }
    dev.queue.writeBuffer(this.uQkv, 0, new Uint32Array([hidden, qDim + 2 * kvDim, B, 0, 0, 0, 0, 0]));
    dev.queue.writeBuffer(this.uWo, 0, new Uint32Array([qDim, hidden, B, hasConv ? 0 : 1, 0, 0, 0, 0]));
    dev.queue.writeBuffer(this.uFfn, 0, new Uint32Array([hidden, inter, B, this.layers[0].actId, 0, 0, 0, 0]));
    dev.queue.writeBuffer(this.uDown, 0, new Uint32Array([inter, hidden, B, hasConv ? 0 : 1, 0, 0, 0, 0]));
    if (this.selector) {
      dev.queue.writeBuffer(this.uSel, 0, new Uint32Array([hidden, selectorRank, B, 0, 0, 0, 0, 0]));
      dev.queue.writeBuffer(this.uCvtSel, 0, new Uint32Array([B * selectorRank, 0, 0, 0]));
    }

    for (const L of this.layers) {
      const ra = new ArrayBuffer(48);
      const ru = new Uint32Array(ra), rf = new Float32Array(ra);
      ru[0] = nHeads; ru[1] = nKvHeads; ru[2] = headDim; ru[3] = startPos;
      ru[4] = B; ru[5] = S; ru[6] = S + B; ru[7] = qDim + 2 * kvDim;
      rf[8] = rmsEps; ru[9] = 0; ru[10] = L.isNeox ? 1 : 0; ru[11] = L.hasQkNorm ? 1 : 0;
      dev.queue.writeBuffer(L.uRopeQ, 0, ra);

      const aa = new ArrayBuffer(32);
      const au = new Uint32Array(aa), af = new Float32Array(aa);
      au[0] = nHeads; au[1] = nKvHeads; au[2] = headDim; au[3] = this.streamCtxLen[stream];
      au[4] = S; au[5] = B; au[6] = L.causal ? 1 : 0; af[7] = scaleLog2e;
      dev.queue.writeBuffer(L.uAttn, 0, aa);
    }

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pF16ToF32); pass.setBindGroup(0, this.bgCvtIn); pass.dispatchWorkgroups(Math.ceil((B * hidden) / 64));

    const wgH = Math.ceil(hidden / 64);
    const wgBTiles = Math.ceil(B / 16);
    const wgGemmH = Math.ceil(hidden / 128), wgDyn = Math.ceil((2 * convK * G) / 128);
    const wgQkv = Math.ceil((qDim + 2 * kvDim) / 128), wgFfn = Math.ceil(inter / 64);

    for (let l = 0; l < this.layers.length; l++) {
      const L = this.layers[l];
      // When hasConv is true, previous layer's `dyn_conv_residual_norm` already computed `xNormBuf`!
      if (!hasConv || l === 0) {
        pass.setPipeline(this.pRmsNorm); pass.setBindGroup(0, L.bgInNorm); pass.dispatchWorkgroups(B);
      }
      if (hasConv) {
        pass.setPipeline(this.pGemm); pass.setBindGroup(0, L.bgAttnDynProj!); pass.dispatchWorkgroups(wgDyn, wgBTiles);
        pass.setPipeline(this.pDynIn); pass.setBindGroup(0, L.bgAttnDynIn!); pass.dispatchWorkgroups(wgH, B);
      }
      pass.setPipeline(this.pGemm); pass.setBindGroup(0, L.bgQkv); pass.dispatchWorkgroups(wgQkv, wgBTiles);
      pass.setPipeline(this.pRopeKv); pass.setBindGroup(0, L.bgRopeQs[stream]); pass.dispatchWorkgroups(nHeads + nKvHeads, B);
      pass.setPipeline(this.pAttn); pass.setBindGroup(0, L.bgAttns[stream]); pass.dispatchWorkgroups(nHeads, B);
      pass.setPipeline(this.pGemm); pass.setBindGroup(0, L.bgWo); pass.dispatchWorkgroups(wgGemmH, wgBTiles);
      if (hasConv) {
        pass.setPipeline(this.pDynResNorm); pass.setBindGroup(0, L.bgAttnDynResNorm!); pass.dispatchWorkgroups(B);
      } else {
        pass.setPipeline(this.pRmsNorm); pass.setBindGroup(0, L.bgPostNorm); pass.dispatchWorkgroups(B);
      }

      if (hasConv) {
        pass.setPipeline(this.pGemm); pass.setBindGroup(0, L.bgMlpDynProj!); pass.dispatchWorkgroups(wgDyn, wgBTiles);
        pass.setPipeline(this.pDynIn); pass.setBindGroup(0, L.bgMlpDynIn!); pass.dispatchWorkgroups(wgH, B);
      }
      pass.setPipeline(this.pFfnGlu); pass.setBindGroup(0, L.bgFfnGlu); pass.dispatchWorkgroups(wgFfn, wgBTiles);
      pass.setPipeline(this.pGemm); pass.setBindGroup(0, L.bgDown); pass.dispatchWorkgroups(wgGemmH, wgBTiles);
      if (hasConv) {
        pass.setPipeline(this.pDynResNorm); pass.setBindGroup(0, L.bgMlpDynResNorm!); pass.dispatchWorkgroups(B);
      }
    }

    if (!hasConv) {
      pass.setPipeline(this.pRmsNorm); pass.setBindGroup(0, this.bgOutNorm); pass.dispatchWorkgroups(B);
    }
    if (this.selector && this.bgSel && this.bgCvtSel) {
      pass.setPipeline(this.pGemm); pass.setBindGroup(0, this.bgSel); pass.dispatchWorkgroups(Math.ceil(selectorRank / 128), wgBTiles);
      pass.setPipeline(this.pF32ToF16); pass.setBindGroup(0, this.bgCvtSel); pass.dispatchWorkgroups(Math.ceil((B * selectorRank) / 64));
    }
    pass.end();

    enc.copyBufferToBuffer(this.xNormBuf, hidden * 2, this.hReadBuf, 0, (B - 1) * hidden * 2);
    if (this.selector && this.selF16Buf && this.selReadBuf) {
      enc.copyBufferToBuffer(this.selF16Buf, selectorRank * 2, this.selReadBuf, 0, (B - 1) * selectorRank * 2);
    }
    dev.queue.submit([enc.finish()]);

    if (this.selector && this.selReadBuf) {
      await Promise.all([this.hReadBuf.mapAsync(GPUMapMode.READ), this.selReadBuf.mapAsync(GPUMapMode.READ)]);
      const hiddenF16 = new Float16Array(this.hReadBuf.getMappedRange().slice(0, (B - 1) * hidden * 2));
      const selectorProjF16 = new Float16Array(this.selReadBuf.getMappedRange().slice(0, (B - 1) * selectorRank * 2));
      this.hReadBuf.unmap(); this.selReadBuf.unmap();
      return { hiddenF16, selectorProjF16, ms: performance.now() - t0 };
    }
    await this.hReadBuf.mapAsync(GPUMapMode.READ);
    const hiddenF16 = new Float16Array(this.hReadBuf.getMappedRange().slice(0, (B - 1) * hidden * 2));
    this.hReadBuf.unmap();
    return { hiddenF16, selectorProjF16: null, ms: performance.now() - t0 };
  }
}
