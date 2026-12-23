// Tsunami Generic WebGPU Executor Primitives (pure WGSL kernels & buffer helpers).
//
// Zero model or drafter architecture knowledge. Ports Magnitude's key kernel techniques:
//   - Unified Split-SOA quantized GEMV/GEMM across Q4_0, Q4_1 (lossless Q4_K!), and Q8_0
//   - Subgroup-shuffle block `sum_x` & `sum_abs_x` computed once in `sh_x` (zero `-8` weight ALU)
//   - 4-SIMDgroup (128-thread) zero-duplicate-weight-load tiled GEMM (arbitrary B via wid.y tiles)
//   - Optional `chromium-experimental-subgroup-matrix` 8x8x8 hardware tensor GEMM path
//   - Fused paired Gate+Up+Activation (`Silu`, `GeluTanh`, `Gelu`, `Relu2`) at ALL batch sizes
//   - Optional per-row bias + residual add in matmul epilogues (Qwen2/2.5, Phi, GPT-OSS)
//   - Magnitude-style Progressive Bit-Plane Exact LM Head (`ProgressiveTop` + certified refinement)
//   - GPU-side `draft_select_chain` for DFlash2 CandidateSelector (zero CPU sync)
//   - Generic RoPE frequency tables (standard, partial, Llama-3, YaRN)

import type { QuantFormat } from '../../core/gguf.ts';
import type { RopeScalingSpec } from '../../families/contracts.ts';

export const ACTIVATION_ID = Object.freeze({
  Silu: 0,
  GeluTanh: 1,
  Gelu: 2,
  Relu2: 3,
} as const);

export function createAlignedBuffer(
  device: GPUDevice,
  size: number,
  usage: GPUBufferUsageFlags,
  data: ArrayBufferView | null = null,
): GPUBuffer {
  const aligned = Math.max(16, Math.ceil(size / 16) * 16);
  const buf = device.createBuffer({ size: aligned, usage, mappedAtCreation: data !== null });
  if (data !== null) {
    new Uint8Array(buf.getMappedRange()).set(
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    );
    buf.unmap();
  }
  return buf;
}

export function createBindGroup(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  buffers: GPUBuffer[],
): GPUBindGroup {
  return device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
}

export function createBindGroupMap(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  pairs: Array<[number, GPUBuffer]>,
): GPUBindGroup {
  return device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
  });
}

/**
 * Builds precomputed RoPE inverse frequencies `invFreq[j]` for `j in 0..rotPairs`,
 * supporting standard RoPE, partial RoPE, and Llama-3 / YaRN frequency scaling.
 */
export function buildRopeInvFreqs(
  _headDim: number,
  rotPairs: number,
  theta: number,
  scaling: RopeScalingSpec | null = null,
): Float32Array {
  const out = new Float32Array(Math.max(1, rotPairs));
  const ropeDim = rotPairs * 2;
  for (let j = 0; j < rotPairs; j++) {
    let freq = Math.pow(theta, (-2.0 * j) / ropeDim);
    if (scaling) {
      if (scaling.type === 'linear' && scaling.factor > 0) {
        freq /= scaling.factor;
      } else if (scaling.type === 'llama3' && scaling.origContext > 0) {
        const wavelen = (2.0 * Math.PI) / freq;
        const lowWavelen = scaling.origContext / scaling.lowFreqFactor;
        const highWavelen = scaling.origContext / scaling.highFreqFactor;
        if (wavelen > lowWavelen) {
          freq /= scaling.factor;
        } else if (wavelen >= highWavelen) {
          const smooth = (scaling.origContext / wavelen - scaling.lowFreqFactor)
            / (scaling.highFreqFactor - scaling.lowFreqFactor);
          freq = (1.0 - smooth) * (freq / scaling.factor) + smooth * freq;
        }
      } else if (scaling.type === 'yarn' && scaling.factor > 1.0 && scaling.origContext > 0) {
        const wavelen = (2.0 * Math.PI) / freq;
        const lowWavelen = scaling.origContext / 1.0;
        const highWavelen = scaling.origContext / 32.0;
        if (wavelen > lowWavelen) {
          freq /= scaling.factor;
        } else if (wavelen >= highWavelen) {
          const smooth = (scaling.origContext / wavelen - 1.0) / 31.0;
          freq = (1.0 - smooth) * (freq / scaling.factor) + smooth * freq;
        }
      }
    }
    out[j] = freq;
  }
  return out;
}

const WGSL_COMMON_HELPERS = /* wgsl */ `
enable f16;
enable subgroups;

fn lo4(w: u32) -> vec4<f16> { return vec4<f16>(unpack4xU8(w & 0x0f0f0f0fu)); }
fn hi4(w: u32) -> vec4<f16> { return vec4<f16>(unpack4xU8((w >> 4u) & 0x0f0f0f0fu)); }

fn apply_act(g: f32, act_id: u32) -> f32 {
  if (act_id == 0u) {
    return g / (1.0 + exp(-g));
  }
  if (act_id == 1u) {
    // GeGLU (Gemma tanh-approximate GELU)
    let inner = 0.7978845608 * (g + 0.044715 * g * g * g);
    return 0.5 * g * (1.0 + tanh(clamp(inner, -10.0, 10.0)));
  }
  if (act_id == 2u) {
    let inner = 0.7978845608 * (g + 0.044715 * g * g * g);
    return 0.5 * g * (1.0 + tanh(clamp(inner, -10.0, 10.0)));
  }
  // Relu2
  let r = max(g, 0.0);
  return r * r;
}

fn lo4_f32(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xU8(w & 0x0f0f0f0fu)); }
fn hi4_f32(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xU8((w >> 4u) & 0x0f0f0f0fu)); }

fn clamp_f16(v: f32) -> f16 { return f16(clamp(v, -65504.0, 65504.0)); }

fn dot_u4_f16(
  q: vec4<u32>,
  x0: vec4<f16>, x1: vec4<f16>, x2: vec4<f16>, x3: vec4<f16>,
  x4: vec4<f16>, x5: vec4<f16>, x6: vec4<f16>, x7: vec4<f16>
) -> f32 {
  var a = lo4_f32(q.x) * vec4<f32>(x0);
  a = fma(lo4_f32(q.y), vec4<f32>(x1), a);
  a = fma(lo4_f32(q.z), vec4<f32>(x2), a);
  a = fma(lo4_f32(q.w), vec4<f32>(x3), a);
  a = fma(hi4_f32(q.x), vec4<f32>(x4), a);
  a = fma(hi4_f32(q.y), vec4<f32>(x5), a);
  a = fma(hi4_f32(q.z), vec4<f32>(x6), a);
  a = fma(hi4_f32(q.w), vec4<f32>(x7), a);
  return (a.x + a.y) + (a.z + a.w);
}

fn dot_i8_f16(
  qa: vec4<u32>, qb: vec4<u32>,
  x0: vec4<f16>, x1: vec4<f16>, x2: vec4<f16>, x3: vec4<f16>,
  x4: vec4<f16>, x5: vec4<f16>, x6: vec4<f16>, x7: vec4<f16>
) -> f32 {
  var a = vec4<f32>(unpack4xI8(qa.x)) * vec4<f32>(x0);
  a = fma(vec4<f32>(unpack4xI8(qa.y)), vec4<f32>(x1), a);
  a = fma(vec4<f32>(unpack4xI8(qa.z)), vec4<f32>(x2), a);
  a = fma(vec4<f32>(unpack4xI8(qa.w)), vec4<f32>(x3), a);
  a = fma(vec4<f32>(unpack4xI8(qb.x)), vec4<f32>(x4), a);
  a = fma(vec4<f32>(unpack4xI8(qb.y)), vec4<f32>(x5), a);
  a = fma(vec4<f32>(unpack4xI8(qb.z)), vec4<f32>(x6), a);
  a = fma(vec4<f32>(unpack4xI8(qb.w)), vec4<f32>(x7), a);
  return (a.x + a.y) + (a.z + a.w);
}
`;

// ============================================================================
// 1. Unified Quantized Linear Projection Kernels: Q4_0, Q4_1 (lossless Q4_K), Q8_0
//    - Supports optional bias (`has_bias`), residual add (`add_residual`),
//      arbitrary batch size `B` (wid.y tiles of 16 tokens), and dynamic `subgroup_size`!
// ============================================================================

function genLinearModule(fmt: QuantFormat): string {
  // fmt: 'q4_0' | 'q4_1' | 'q8_0'
  const isQ40 = fmt === 'q4_0';
  const isQ41 = fmt === 'q4_1';
  const isQ8 = fmt === 'q8_0';

  const loadWeightB1 = (r: number): string => {
    if (isQ40) {
      return `let d${r} = f32(scales[b${r} + blk]); s${r} += (dot_u4_f16(qs[b${r} + blk], x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * d${r};`;
    }
    if (isQ41) {
      return `let d${r} = f32(scales[b${r} + blk]); let m${r} = f32(mins[b${r} + blk]); s${r} += dot_u4_f16(qs[b${r} + blk], x0,x1,x2,x3,x4,x5,x6,x7) * d${r} + m${r} * sum_x;`;
    }
    return `let d${r} = f32(scales[b${r} + blk]); let i${r} = (b${r} + blk) * 2u; s${r} += dot_i8_f16(qs[i${r}], qs[i${r} + 1u], x0,x1,x2,x3,x4,x5,x6,x7) * d${r};`;
  };

  const genMultiGemv = (B: number): string => {
    const vars: string[] = [], body: string[] = [], adds: string[] = [], stores: string[] = [];
    for (let t = 0; t < B; t++) {
      vars.push(`var r0t${t}: f32 = 0.0; var r1t${t}: f32 = 0.0;`);
      const xb = `${t}u * in_v4 + k0`;
      body.push(`{
      let o = ${xb};
      let x0=x[o]; let x1=x[o+1u]; let x2=x[o+2u]; let x3=x[o+3u];
      let x4=x[o+4u]; let x5=x[o+5u]; let x6=x[o+6u]; let x7=x[o+7u];
      ${isQ8 ? '' : 'let sx = (vec4<f32>(x0)+vec4<f32>(x1))+(vec4<f32>(x2)+vec4<f32>(x3))+(vec4<f32>(x4)+vec4<f32>(x5))+(vec4<f32>(x6)+vec4<f32>(x7)); let sum_x = (sx.x+sx.y)+(sx.z+sx.w);'}
      ${isQ40 ? `r0t${t} += (dot_u4_f16(q0, x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * d0; if (has1) { r1t${t} += (dot_u4_f16(q1, x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * d1; }`
        : isQ41 ? `r0t${t} += dot_u4_f16(q0, x0,x1,x2,x3,x4,x5,x6,x7) * d0 + m0 * sum_x; if (has1) { r1t${t} += dot_u4_f16(q1, x0,x1,x2,x3,x4,x5,x6,x7) * d1 + m1 * sum_x; }`
          : `r0t${t} += dot_i8_f16(qa0, qb0, x0,x1,x2,x3,x4,x5,x6,x7) * d0; if (has1) { r1t${t} += dot_i8_f16(qa1, qb1, x0,x1,x2,x3,x4,x5,x6,x7) * d1; }`}
    }`);
      adds.push(`r0t${t} = subgroupAdd(r0t${t}); if (has1) { r1t${t} = subgroupAdd(r1t${t}); }`);
      stores.push(`{
      let v0 = r0t${t} + bias0;
      if (p.add_residual != 0u) { y[${t}u * od + row0] += v0; } else { y[${t}u * od + row0] = v0; }
      if (has1) {
        let v1 = r1t${t} + bias1;
        if (p.add_residual != 0u) { y[${t}u * od + row1] += v1; } else { y[${t}u * od + row1] = v1; }
      }
    }`);
    }
    const loadW = isQ40
      ? `let q0 = qs[b0 + blk]; let d0 = f32(scales[b0 + blk]); var q1 = vec4<u32>(0u); var d1: f32 = 0.0; if (has1) { q1 = qs[b1 + blk]; d1 = f32(scales[b1 + blk]); }`
      : isQ41
        ? `let q0 = qs[b0 + blk]; let d0 = f32(scales[b0 + blk]); let m0 = f32(mins[b0 + blk]); var q1 = vec4<u32>(0u); var d1: f32 = 0.0; var m1: f32 = 0.0; if (has1) { q1 = qs[b1 + blk]; d1 = f32(scales[b1 + blk]); m1 = f32(mins[b1 + blk]); }`
        : `let i0 = (b0 + blk) * 2u; let qa0 = qs[i0]; let qb0 = qs[i0+1u]; let d0 = f32(scales[b0 + blk]); var qa1 = vec4<u32>(0u); var qb1 = vec4<u32>(0u); var d1: f32 = 0.0; if (has1) { let i1 = (b1 + blk) * 2u; qa1 = qs[i1]; qb1 = qs[i1+1u]; d1 = f32(scales[b1 + blk]); }`;

    return /* wgsl */ `
@compute @workgroup_size(128)
fn gemm_${fmt}_b${B}(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 128u / sg_size;
  let row0 = (wid.x * n_sg + sg) * 2u;
  if (row0 >= p.out_dim) { return; }
  let row1 = row0 + 1u;
  let has1 = row1 < p.out_dim;
  let num_blocks = p.in_dim >> 5u;
  let in_v4 = p.in_dim >> 2u;
  let b0 = row0 * num_blocks;
  let b1 = b0 + num_blocks;
  ${vars.join('\n  ')}
  for (var blk = lane; blk < num_blocks; blk += sg_size) {
    ${loadW}
    let k0 = blk << 3u;
    ${body.join('\n    ')}
  }
  ${adds.join('\n  ')}
  if (lane == 0u) {
    let od = p.out_dim;
    let bias0 = select(0.0, bias[row0], p.has_bias != 0u);
    let bias1 = select(0.0, bias[row1], p.has_bias != 0u && has1);
    ${stores.join('\n    ')}
  }
}`;
  };

  // Upgraded 4-SIMDgroup (128-thread) 128-row/WG tiled GEMM:
  // - All 128 threads load 2 K-blocks (K=64) of 16 tokens into `sh_x` (2 vec4 loads/thread!)
  // - 3 subgroupShuffleXor ops compute exact `sh_sum` for all 16 tokens x 2 blocks (zero `-8` weight ALU!)
  // - Each thread owns 1 distinct weight row (ZERO duplicate weight loads or dequantization!)
  // - `wid.y` tiles arbitrary batch sizes (`tok_base = wid.y * 16u`)!
  const tiledBlockBody = (blkOffset: number, shBase: number, sumBase: number): string => {
    const unpack = isQ8
      ? `let idx = b_base + blk + ${blkOffset}u; let d = f32(scales[idx]);
         let qa = qs[idx * 2u]; let qb = qs[idx * 2u + 1u];
         let w0 = vec4<f16>(unpack4xI8(qa.x)); let w1 = vec4<f16>(unpack4xI8(qa.y));
         let w2 = vec4<f16>(unpack4xI8(qa.z)); let w3 = vec4<f16>(unpack4xI8(qa.w));
         let w4 = vec4<f16>(unpack4xI8(qb.x)); let w5 = vec4<f16>(unpack4xI8(qb.y));
         let w6 = vec4<f16>(unpack4xI8(qb.z)); let w7 = vec4<f16>(unpack4xI8(qb.w));`
      : `let idx = b_base + blk + ${blkOffset}u; let d = f32(scales[idx]);
         ${isQ41 ? 'let m = f32(mins[idx]);' : ''}
         let q = qs[idx];
         let w0 = lo4(q.x); let w1 = lo4(q.y); let w2 = lo4(q.z); let w3 = lo4(q.w);
         let w4 = hi4(q.x); let w5 = hi4(q.y); let w6 = hi4(q.z); let w7 = hi4(q.w);`;
    const accLines: string[] = [];
    for (let t = 0; t < 16; t++) {
      const tb = `${shBase}u + ${t * 8}u`;
      if (isQ40) {
        accLines.push(`c${t} = fma(vdot8(w0,w1,w2,w3,w4,w5,w6,w7,${tb}) - 8.0 * sh_sum[${sumBase + t}u], d, c${t});`);
      } else if (isQ41) {
        accLines.push(`c${t} = fma(vdot8(w0,w1,w2,w3,w4,w5,w6,w7,${tb}), d, fma(sh_sum[${sumBase + t}u], m, c${t}));`);
      } else {
        accLines.push(`c${t} = fma(vdot8(w0,w1,w2,w3,w4,w5,w6,w7,${tb}), d, c${t});`);
      }
    }
    return `{\n        ${unpack}\n        ${accLines.join('\n        ')}\n      }`;
  };

  const storeTiled: string[] = [];
  for (let t = 0; t < 16; t++) {
    storeTiled.push(`if (tok_base + ${t}u < p.batch) { let dst = (tok_base + ${t}u) * od + row; if (p.add_residual != 0u) { y[dst] += c${t} + bv; } else { y[dst] = c${t} + bv; } }`);
  }

  return WGSL_COMMON_HELPERS + /* wgsl */ `
struct MatParams {
  in_dim: u32, out_dim: u32, batch: u32, add_residual: u32,
  has_bias: u32, _p0: u32, _p1: u32, _p2: u32,
};
@group(0) @binding(0) var<uniform> p: MatParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f16>;
@group(0) @binding(4) var<storage, read> mins: array<f16>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(128)
fn gemv_${fmt}_b1(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 128u / sg_size;
  let row0 = (wid.x * n_sg + sg) * 4u;
  if (row0 >= p.out_dim) { return; }
  let num_blocks = p.in_dim >> 5u;
  let b0 = row0 * num_blocks; let b1 = b0 + num_blocks; let b2 = b1 + num_blocks; let b3 = b2 + num_blocks;
  var s0: f32 = 0.0; var s1: f32 = 0.0; var s2: f32 = 0.0; var s3: f32 = 0.0;
  for (var blk = lane; blk < num_blocks; blk += sg_size) {
    let xb = blk << 3u;
    let x0=x[xb]; let x1=x[xb+1u]; let x2=x[xb+2u]; let x3=x[xb+3u];
    let x4=x[xb+4u]; let x5=x[xb+5u]; let x6=x[xb+6u]; let x7=x[xb+7u];
    ${isQ8 ? '' : 'let sx = (vec4<f32>(x0)+vec4<f32>(x1))+(vec4<f32>(x2)+vec4<f32>(x3))+(vec4<f32>(x4)+vec4<f32>(x5))+(vec4<f32>(x6)+vec4<f32>(x7)); let sum_x = (sx.x+sx.y)+(sx.z+sx.w);'}
    ${loadWeightB1(0)}
    if (row0 + 1u < p.out_dim) { ${loadWeightB1(1)} }
    if (row0 + 2u < p.out_dim) { ${loadWeightB1(2)} }
    if (row0 + 3u < p.out_dim) { ${loadWeightB1(3)} }
  }
  s0 = subgroupAdd(s0); s1 = subgroupAdd(s1); s2 = subgroupAdd(s2); s3 = subgroupAdd(s3);
  if (lane == 0u) {
    let hb = p.has_bias != 0u;
    let v0 = s0 + select(0.0, bias[row0], hb);
    if (p.add_residual != 0u) { y[row0] += v0; } else { y[row0] = v0; }
    if (row0 + 1u < p.out_dim) {
      let v1 = s1 + select(0.0, bias[row0 + 1u], hb);
      if (p.add_residual != 0u) { y[row0 + 1u] += v1; } else { y[row0 + 1u] = v1; }
    }
    if (row0 + 2u < p.out_dim) {
      let v2 = s2 + select(0.0, bias[row0 + 2u], hb);
      if (p.add_residual != 0u) { y[row0 + 2u] += v2; } else { y[row0 + 2u] = v2; }
    }
    if (row0 + 3u < p.out_dim) {
      let v3 = s3 + select(0.0, bias[row0 + 3u], hb);
      if (p.add_residual != 0u) { y[row0 + 3u] += v3; } else { y[row0 + 3u] = v3; }
    }
  }
}
` + genMultiGemv(2) + genMultiGemv(4) + genMultiGemv(6) + genMultiGemv(8) + /* wgsl */ `

var<workgroup> sh_x: array<vec4<f16>, 256>;
var<workgroup> sh_sum: array<f32, 32>;

fn vdot8(
  w0: vec4<f16>, w1: vec4<f16>, w2: vec4<f16>, w3: vec4<f16>,
  w4: vec4<f16>, w5: vec4<f16>, w6: vec4<f16>, w7: vec4<f16>,
  tb: u32
) -> f32 {
  var a = vec4<f32>(w0) * vec4<f32>(sh_x[tb]);
  a = fma(vec4<f32>(w1), vec4<f32>(sh_x[tb + 1u]), a);
  a = fma(vec4<f32>(w2), vec4<f32>(sh_x[tb + 2u]), a);
  a = fma(vec4<f32>(w3), vec4<f32>(sh_x[tb + 3u]), a);
  a = fma(vec4<f32>(w4), vec4<f32>(sh_x[tb + 4u]), a);
  a = fma(vec4<f32>(w5), vec4<f32>(sh_x[tb + 5u]), a);
  a = fma(vec4<f32>(w6), vec4<f32>(sh_x[tb + 6u]), a);
  a = fma(vec4<f32>(w7), vec4<f32>(sh_x[tb + 7u]), a);
  return (a.x + a.y) + (a.z + a.w);
}

@compute @workgroup_size(128)
fn gemm_${fmt}_tiled(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x * 128u + lid.x;
  let tok_base = wid.y * 16u;
  let num_blocks = p.in_dim >> 5u;
  let in_v4 = p.in_dim >> 2u;
  let valid = row < p.out_dim;
  let b_base = row * num_blocks;

  var c0: f32=0.0; var c1: f32=0.0; var c2: f32=0.0; var c3: f32=0.0;
  var c4: f32=0.0; var c5: f32=0.0; var c6: f32=0.0; var c7: f32=0.0;
  var c8: f32=0.0; var c9: f32=0.0; var c10: f32=0.0; var c11: f32=0.0;
  var c12: f32=0.0; var c13: f32=0.0; var c14: f32=0.0; var c15: f32=0.0;

  let xt = lid.x >> 3u; // 0..15
  let xk = lid.x & 7u;  // 0..7
  let t_global = tok_base + xt;
  let t_ok = t_global < p.batch;
  let t_safe = min(t_global, p.batch - 1u);
  let even_blocks = num_blocks & 0xfffffffeu;

  for (var blk: u32 = 0u; blk < even_blocks; blk += 2u) {
    let kb0 = blk << 3u;
    let kb1 = kb0 + 8u;
    let v0 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb0 + xk], t_ok);
    let v1 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb1 + xk], t_ok);
    sh_x[lid.x] = v0;
    sh_x[128u + lid.x] = v1;
    ${isQ8 ? '' : `
    var s0 = f32((v0.x + v0.y) + (v0.z + v0.w));
    s0 += subgroupShuffleXor(s0, 1u); s0 += subgroupShuffleXor(s0, 2u); s0 += subgroupShuffleXor(s0, 4u);
    var s1 = f32((v1.x + v1.y) + (v1.z + v1.w));
    s1 += subgroupShuffleXor(s1, 1u); s1 += subgroupShuffleXor(s1, 2u); s1 += subgroupShuffleXor(s1, 4u);
    if (xk == 0u) { sh_sum[xt] = s0; sh_sum[16u + xt] = s1; }
    `}
    workgroupBarrier();
    if (valid) {
      ${tiledBlockBody(0, 0, 0)}
      ${tiledBlockBody(1, 128, 16)}
    }
    workgroupBarrier();
  }
  if (even_blocks < num_blocks) {
    let kb0 = even_blocks << 3u;
    let v0 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb0 + xk], t_ok);
    sh_x[lid.x] = v0;
    ${isQ8 ? '' : `
    var s0 = f32((v0.x + v0.y) + (v0.z + v0.w));
    s0 += subgroupShuffleXor(s0, 1u); s0 += subgroupShuffleXor(s0, 2u); s0 += subgroupShuffleXor(s0, 4u);
    if (xk == 0u) { sh_sum[xt] = s0; }
    `}
    workgroupBarrier();
    if (valid) {
      let blk = even_blocks;
      ${tiledBlockBody(0, 0, 0)}
    }
  }
  if (valid) {
    let od = p.out_dim;
    let bv = select(0.0, bias[row], p.has_bias != 0u);
    ${storeTiled.join('\n    ')}
  }
}
`;
}

export const WGSL_LINEAR_Q4_0 = genLinearModule('q4_0');
export const WGSL_LINEAR_Q4_1 = genLinearModule('q4_1');
export const WGSL_LINEAR_Q8_0 = genLinearModule('q8_0');

// ============================================================================
// 2. Fused Paired Gate+Up+Activation Kernels (`Silu`, `GeluTanh`, `Gelu`, `Relu2`)
//    Works at ALL batch sizes (B=1, 2, 4, 6, 8, AND tiled B=16+ with ZERO guBuf!)
// ============================================================================

function genFusedFfnModule(fmt: QuantFormat): string {
  const isQ40 = fmt === 'q4_0';
  const isQ41 = fmt === 'q4_1';
  const isQ8 = fmt === 'q8_0';

  const b1Acc = (r: number): string => {
    if (isQ40) {
      return `g${r} += (dot_u4_f16(gu_qs[b${r}+blk], x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * f32(gu_scales[b${r}+blk]);
              u${r} += (dot_u4_f16(gu_qs[b${r}+up_off+blk], x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * f32(gu_scales[b${r}+up_off+blk]);`;
    }
    if (isQ41) {
      return `g${r} += dot_u4_f16(gu_qs[b${r}+blk], x0,x1,x2,x3,x4,x5,x6,x7) * f32(gu_scales[b${r}+blk]) + f32(gu_mins[b${r}+blk]) * sum_x;
              u${r} += dot_u4_f16(gu_qs[b${r}+up_off+blk], x0,x1,x2,x3,x4,x5,x6,x7) * f32(gu_scales[b${r}+up_off+blk]) + f32(gu_mins[b${r}+up_off+blk]) * sum_x;`;
    }
    return `let ig${r} = (b${r}+blk)*2u; let iu${r} = (b${r}+up_off+blk)*2u;
            g${r} += dot_i8_f16(gu_qs[ig${r}], gu_qs[ig${r}+1u], x0,x1,x2,x3,x4,x5,x6,x7) * f32(gu_scales[b${r}+blk]);
            u${r} += dot_i8_f16(gu_qs[iu${r}], gu_qs[iu${r}+1u], x0,x1,x2,x3,x4,x5,x6,x7) * f32(gu_scales[b${r}+up_off+blk]);`;
  };

  const genMulti = (B: number): string => {
    const vars: string[] = [], body: string[] = [], adds: string[] = [], stores: string[] = [];
    for (let t = 0; t < B; t++) {
      vars.push(`var g${t}: f32 = 0.0; var u${t}: f32 = 0.0;`);
      body.push(`{
        let o = ${t}u * in_v4 + k0;
        let x0=x[o]; let x1=x[o+1u]; let x2=x[o+2u]; let x3=x[o+3u];
        let x4=x[o+4u]; let x5=x[o+5u]; let x6=x[o+6u]; let x7=x[o+7u];
        ${isQ8 ? '' : 'let sx = (vec4<f32>(x0)+vec4<f32>(x1))+(vec4<f32>(x2)+vec4<f32>(x3))+(vec4<f32>(x4)+vec4<f32>(x5))+(vec4<f32>(x6)+vec4<f32>(x7)); let sum_x = (sx.x+sx.y)+(sx.z+sx.w);'}
        ${isQ40 ? `g${t} += (dot_u4_f16(qg, x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * dg; u${t} += (dot_u4_f16(qu, x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * du;`
          : isQ41 ? `g${t} += dot_u4_f16(qg, x0,x1,x2,x3,x4,x5,x6,x7) * dg + mg * sum_x; u${t} += dot_u4_f16(qu, x0,x1,x2,x3,x4,x5,x6,x7) * du + mu * sum_x;`
            : `g${t} += dot_i8_f16(qga, qgb, x0,x1,x2,x3,x4,x5,x6,x7) * dg; u${t} += dot_i8_f16(qua, qub, x0,x1,x2,x3,x4,x5,x6,x7) * du;`}
      }`);
      adds.push(`g${t} = subgroupAdd(g${t}); u${t} = subgroupAdd(u${t});`);
      stores.push(`y[${t}u * od + row] = clamp_f16(apply_act(g${t} + bg, p.act_id) * (u${t} + bu));`);
    }
    const loadW = isQ40
      ? `let qg = gu_qs[idx]; let dg = f32(gu_scales[idx]); let qu = gu_qs[idx + up_off]; let du = f32(gu_scales[idx + up_off]);`
      : isQ41
        ? `let qg = gu_qs[idx]; let dg = f32(gu_scales[idx]); let mg = f32(gu_mins[idx]); let qu = gu_qs[idx + up_off]; let du = f32(gu_scales[idx + up_off]); let mu = f32(gu_mins[idx + up_off]);`
        : `let qga = gu_qs[idx*2u]; let qgb = gu_qs[idx*2u+1u]; let dg = f32(gu_scales[idx]); let qua = gu_qs[(idx+up_off)*2u]; let qub = gu_qs[(idx+up_off)*2u+1u]; let du = f32(gu_scales[idx + up_off]);`;
    return /* wgsl */ `
@compute @workgroup_size(128)
fn ffn_glu_${fmt}_b${B}(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 128u / sg_size;
  let row = wid.x * n_sg + sg;
  if (row >= p.out_dim) { return; }
  let num_blocks = p.in_dim >> 5u;
  let in_v4 = p.in_dim >> 2u;
  let base = row * num_blocks;
  let up_off = p.out_dim * num_blocks;
  ${vars.join('\n  ')}
  for (var blk = lane; blk < num_blocks; blk += sg_size) {
    let idx = base + blk;
    ${loadW}
    let k0 = blk << 3u;
    ${body.join('\n    ')}
  }
  ${adds.join('\n  ')}
  if (lane == 0u) {
    let od = p.out_dim;
    let bg = select(0.0, gu_bias[row], p.has_bias != 0u);
    let bu = select(0.0, gu_bias[od + row], p.has_bias != 0u);
    ${stores.join('\n    ')}
  }
}`;
  };

  // Fused B=16+ tiled Gate+Up+Act kernel (64 rows/WG, 2 threads/row: 8 tokens/thread => 16 f32 accs)
  // Eliminates writing `[B, 2*inter]` guBuf and the separate `silu_mul_f16` launch!
  const tiledPair = (blkOff: number, shBase: number, sumBase: number): string => {
    const step = (prefix: string, idxExpr: string): string => {
      const unpack = isQ8
        ? `let idx = ${idxExpr}; let d = f32(gu_scales[idx]);
           let qa = gu_qs[idx*2u]; let qb = gu_qs[idx*2u+1u];
           let w0 = vec4<f16>(unpack4xI8(qa.x)); let w1 = vec4<f16>(unpack4xI8(qa.y));
           let w2 = vec4<f16>(unpack4xI8(qa.z)); let w3 = vec4<f16>(unpack4xI8(qa.w));
           let w4 = vec4<f16>(unpack4xI8(qb.x)); let w5 = vec4<f16>(unpack4xI8(qb.y));
           let w6 = vec4<f16>(unpack4xI8(qb.z)); let w7 = vec4<f16>(unpack4xI8(qb.w));`
        : `let idx = ${idxExpr}; let d = f32(gu_scales[idx]); ${isQ41 ? 'let m = f32(gu_mins[idx]);' : ''}
           let q = gu_qs[idx];
           let w0 = lo4(q.x); let w1 = lo4(q.y); let w2 = lo4(q.z); let w3 = lo4(q.w);
           let w4 = hi4(q.x); let w5 = hi4(q.y); let w6 = hi4(q.z); let w7 = hi4(q.w);`;
      const lines: string[] = [];
      for (let t = 0; t < 8; t++) {
        const tb = `${shBase}u + tb0 + ${t * 8}u`;
        const sm = `sh_sum[${sumBase}u + t0 + ${t}u]`;
        if (isQ40) lines.push(`${prefix}${t} = fma(vdot8_g(w0,w1,w2,w3,w4,w5,w6,w7,${tb}) - 8.0 * ${sm}, d, ${prefix}${t});`);
        else if (isQ41) lines.push(`${prefix}${t} = fma(vdot8_g(w0,w1,w2,w3,w4,w5,w6,w7,${tb}), d, fma(${sm}, m, ${prefix}${t}));`);
        else lines.push(`${prefix}${t} = fma(vdot8_g(w0,w1,w2,w3,w4,w5,w6,w7,${tb}), d, ${prefix}${t});`);
      }
      return `{\n        ${unpack}\n        ${lines.join('\n        ')}\n      }`;
    };
    return step('g', `b_base + blk + ${blkOff}u`) + '\n      ' + step('u', `b_base + up_off + blk + ${blkOff}u`);
  };

  return WGSL_COMMON_HELPERS + /* wgsl */ `
struct FfnParams {
  in_dim: u32, out_dim: u32, batch: u32, act_id: u32,
  has_bias: u32, _p0: u32, _p1: u32, _p2: u32,
};
@group(0) @binding(0) var<uniform> p: FfnParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> gu_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> gu_scales: array<f16>;
@group(0) @binding(4) var<storage, read> gu_mins: array<f16>;
@group(0) @binding(5) var<storage, read> gu_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f16>;

@compute @workgroup_size(128)
fn ffn_glu_${fmt}_b1(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 128u / sg_size;
  let row0 = (wid.x * n_sg + sg) * 2u;
  if (row0 >= p.out_dim) { return; }
  let num_blocks = p.in_dim >> 5u;
  let b0 = row0 * num_blocks; let b1 = b0 + num_blocks;
  let up_off = p.out_dim * num_blocks;
  var g0: f32 = 0.0; var u0: f32 = 0.0; var g1: f32 = 0.0; var u1: f32 = 0.0;
  for (var blk = lane; blk < num_blocks; blk += sg_size) {
    let xb = blk << 3u;
    let x0=x[xb]; let x1=x[xb+1u]; let x2=x[xb+2u]; let x3=x[xb+3u];
    let x4=x[xb+4u]; let x5=x[xb+5u]; let x6=x[xb+6u]; let x7=x[xb+7u];
    ${isQ8 ? '' : 'let sx = (vec4<f32>(x0)+vec4<f32>(x1))+(vec4<f32>(x2)+vec4<f32>(x3))+(vec4<f32>(x4)+vec4<f32>(x5))+(vec4<f32>(x6)+vec4<f32>(x7)); let sum_x = (sx.x+sx.y)+(sx.z+sx.w);'}
    ${b1Acc(0)}
    if (row0 + 1u < p.out_dim) { ${b1Acc(1)} }
  }
  g0 = subgroupAdd(g0); u0 = subgroupAdd(u0); g1 = subgroupAdd(g1); u1 = subgroupAdd(u1);
  if (lane == 0u) {
    let od = p.out_dim;
    let hb = p.has_bias != 0u;
    y[row0] = clamp_f16(apply_act(g0 + select(0.0, gu_bias[row0], hb), p.act_id) * (u0 + select(0.0, gu_bias[od + row0], hb)));
    if (row0 + 1u < od) {
      y[row0 + 1u] = clamp_f16(apply_act(g1 + select(0.0, gu_bias[row0 + 1u], hb), p.act_id) * (u1 + select(0.0, gu_bias[od + row0 + 1u], hb)));
    }
  }
}
` + genMulti(2) + genMulti(4) + genMulti(6) + genMulti(8) + /* wgsl */ `

var<workgroup> sh_x: array<vec4<f16>, 256>;
var<workgroup> sh_sum: array<f32, 32>;

fn vdot8_g(
  w0: vec4<f16>, w1: vec4<f16>, w2: vec4<f16>, w3: vec4<f16>,
  w4: vec4<f16>, w5: vec4<f16>, w6: vec4<f16>, w7: vec4<f16>,
  tb: u32
) -> f32 {
  var a = vec4<f32>(w0) * vec4<f32>(sh_x[tb]);
  a = fma(vec4<f32>(w1), vec4<f32>(sh_x[tb + 1u]), a);
  a = fma(vec4<f32>(w2), vec4<f32>(sh_x[tb + 2u]), a);
  a = fma(vec4<f32>(w3), vec4<f32>(sh_x[tb + 3u]), a);
  a = fma(vec4<f32>(w4), vec4<f32>(sh_x[tb + 4u]), a);
  a = fma(vec4<f32>(w5), vec4<f32>(sh_x[tb + 5u]), a);
  a = fma(vec4<f32>(w6), vec4<f32>(sh_x[tb + 6u]), a);
  a = fma(vec4<f32>(w7), vec4<f32>(sh_x[tb + 7u]), a);
  return (a.x + a.y) + (a.z + a.w);
}

@compute @workgroup_size(128)
fn ffn_glu_${fmt}_tiled(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x * 64u + (lid.x >> 1u);
  let t0 = (lid.x & 1u) * 8u;
  let tok_base = wid.y * 16u;
  let num_blocks = p.in_dim >> 5u;
  let in_v4 = p.in_dim >> 2u;
  let valid = row < p.out_dim;
  let b_base = row * num_blocks;
  let up_off = p.out_dim * num_blocks;

  var g0: f32=0.0; var g1: f32=0.0; var g2: f32=0.0; var g3: f32=0.0;
  var g4: f32=0.0; var g5: f32=0.0; var g6: f32=0.0; var g7: f32=0.0;
  var u0: f32=0.0; var u1: f32=0.0; var u2: f32=0.0; var u3: f32=0.0;
  var u4: f32=0.0; var u5: f32=0.0; var u6: f32=0.0; var u7: f32=0.0;

  let xt = lid.x >> 3u; let xk = lid.x & 7u;
  let t_global = tok_base + xt;
  let t_ok = t_global < p.batch;
  let t_safe = min(t_global, p.batch - 1u);
  let tb0 = t0 << 3u;
  let even_blocks = num_blocks & 0xfffffffeu;

  for (var blk: u32 = 0u; blk < even_blocks; blk += 2u) {
    let kb0 = blk << 3u; let kb1 = kb0 + 8u;
    let v0 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb0 + xk], t_ok);
    let v1 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb1 + xk], t_ok);
    sh_x[lid.x] = v0; sh_x[128u + lid.x] = v1;
    ${isQ8 ? '' : `
    var s0 = f32((v0.x + v0.y) + (v0.z + v0.w));
    s0 += subgroupShuffleXor(s0, 1u); s0 += subgroupShuffleXor(s0, 2u); s0 += subgroupShuffleXor(s0, 4u);
    var s1 = f32((v1.x + v1.y) + (v1.z + v1.w));
    s1 += subgroupShuffleXor(s1, 1u); s1 += subgroupShuffleXor(s1, 2u); s1 += subgroupShuffleXor(s1, 4u);
    if (xk == 0u) { sh_sum[xt] = s0; sh_sum[16u + xt] = s1; }
    `}
    workgroupBarrier();
    if (valid) {
      ${tiledPair(0, 0, 0)}
      ${tiledPair(1, 128, 16)}
    }
    workgroupBarrier();
  }
  if (even_blocks < num_blocks) {
    let kb0 = even_blocks << 3u;
    let v0 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb0 + xk], t_ok);
    sh_x[lid.x] = v0;
    ${isQ8 ? '' : `
    var s0 = f32((v0.x + v0.y) + (v0.z + v0.w));
    s0 += subgroupShuffleXor(s0, 1u); s0 += subgroupShuffleXor(s0, 2u); s0 += subgroupShuffleXor(s0, 4u);
    if (xk == 0u) { sh_sum[xt] = s0; }
    `}
    workgroupBarrier();
    if (valid) {
      let blk = even_blocks;
      ${tiledPair(0, 0, 0)}
    }
  }
  if (valid) {
    let od = p.out_dim;
    let bg = select(0.0, gu_bias[row], p.has_bias != 0u);
    let bu = select(0.0, gu_bias[od + row], p.has_bias != 0u);
    if (tok_base + t0 + 0u < p.batch) { y[(tok_base + t0 + 0u) * od + row] = clamp_f16(apply_act(g0 + bg, p.act_id) * (u0 + bu)); }
    if (tok_base + t0 + 1u < p.batch) { y[(tok_base + t0 + 1u) * od + row] = clamp_f16(apply_act(g1 + bg, p.act_id) * (u1 + bu)); }
    if (tok_base + t0 + 2u < p.batch) { y[(tok_base + t0 + 2u) * od + row] = clamp_f16(apply_act(g2 + bg, p.act_id) * (u2 + bu)); }
    if (tok_base + t0 + 3u < p.batch) { y[(tok_base + t0 + 3u) * od + row] = clamp_f16(apply_act(g3 + bg, p.act_id) * (u3 + bu)); }
    if (tok_base + t0 + 4u < p.batch) { y[(tok_base + t0 + 4u) * od + row] = clamp_f16(apply_act(g4 + bg, p.act_id) * (u4 + bu)); }
    if (tok_base + t0 + 5u < p.batch) { y[(tok_base + t0 + 5u) * od + row] = clamp_f16(apply_act(g5 + bg, p.act_id) * (u5 + bu)); }
    if (tok_base + t0 + 6u < p.batch) { y[(tok_base + t0 + 6u) * od + row] = clamp_f16(apply_act(g6 + bg, p.act_id) * (u6 + bu)); }
    if (tok_base + t0 + 7u < p.batch) { y[(tok_base + t0 + 7u) * od + row] = clamp_f16(apply_act(g7 + bg, p.act_id) * (u7 + bu)); }
  }
}
`;
}

export const WGSL_FFN_GLU_Q4_0 = genFusedFfnModule('q4_0');
export const WGSL_FFN_GLU_Q4_1 = genFusedFfnModule('q4_1');
export const WGSL_FFN_GLU_Q8_0 = genFusedFfnModule('q8_0');

// ============================================================================
// 3. Magnitude-Style Progressive Bit-Plane Exact LM Head (`ProgressiveTop`)
//    Pass 1 (`prog_top4_b1` / `prog_top4_tiled`): 4-bit top-plane pass -> (coarse, radius)
//    Pass 2 (`prog_prune_collect`): certified bound pruning -> survivor list (<0.5% vocab)
//    Pass 3 (`prog_refine_exact`): exact Q8_0 refinement on survivors -> exact argmax / top-K!
// ============================================================================

export const WGSL_PROGRESSIVE_LM_HEAD = WGSL_COMMON_HELPERS + /* wgsl */ `
struct ProgParams {
  in_dim: u32, vocab: u32, batch: u32, top_k: u32,
  softcap: f32, _p0: u32, _p1: u32, _p2: u32,
};
@group(0) @binding(0) var<uniform> p: ProgParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> top_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> exact_qs: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> scales: array<f16>;
@group(0) @binding(5) var<storage, read_write> coarse_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> tok_meta: array<vec2<f32>>; // (thr, x_norm)
@group(0) @binding(7) var<storage, read> radii: array<f32>;

@compute @workgroup_size(128)
fn prog_top4_b1(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 128u / sg_size;
  let row0 = (wid.x * n_sg + sg) * 4u;
  if (row0 >= p.vocab) { return; }
  let num_blocks = p.in_dim >> 5u;
  let b0 = row0 * num_blocks; let b1 = b0 + num_blocks; let b2 = b1 + num_blocks; let b3 = b2 + num_blocks;
  var c0: f32 = 0.0; var c1: f32 = 0.0; var c2: f32 = 0.0; var c3: f32 = 0.0;
  for (var blk = lane; blk < num_blocks; blk += sg_size) {
    let xb = blk << 3u;
    let x0=x[xb]; let x1=x[xb+1u]; let x2=x[xb+2u]; let x3=x[xb+3u];
    let x4=x[xb+4u]; let x5=x[xb+5u]; let x6=x[xb+6u]; let x7=x[xb+7u];
    let sx = (vec4<f32>(x0)+vec4<f32>(x1))+(vec4<f32>(x2)+vec4<f32>(x3))+(vec4<f32>(x4)+vec4<f32>(x5))+(vec4<f32>(x6)+vec4<f32>(x7));
    let sum_x = (sx.x+sx.y)+(sx.z+sx.w);
    {
      let d = f32(scales[b0 + blk]);
      c0 += (dot_u4_f16(top_qs[b0 + blk], x0,x1,x2,x3,x4,x5,x6,x7) * 16.0 - 120.5 * sum_x) * d;
    }
    if (row0 + 1u < p.vocab) {
      let d = f32(scales[b1 + blk]);
      c1 += (dot_u4_f16(top_qs[b1 + blk], x0,x1,x2,x3,x4,x5,x6,x7) * 16.0 - 120.5 * sum_x) * d;
    }
    if (row0 + 2u < p.vocab) {
      let d = f32(scales[b2 + blk]);
      c2 += (dot_u4_f16(top_qs[b2 + blk], x0,x1,x2,x3,x4,x5,x6,x7) * 16.0 - 120.5 * sum_x) * d;
    }
    if (row0 + 3u < p.vocab) {
      let d = f32(scales[b3 + blk]);
      c3 += (dot_u4_f16(top_qs[b3 + blk], x0,x1,x2,x3,x4,x5,x6,x7) * 16.0 - 120.5 * sum_x) * d;
    }
  }
  c0 = subgroupAdd(c0); c1 = subgroupAdd(c1); c2 = subgroupAdd(c2); c3 = subgroupAdd(c3);
  if (lane == 0u) {
    coarse_out[row0] = c0;
    if (row0 + 1u < p.vocab) { coarse_out[row0 + 1u] = c1; }
    if (row0 + 2u < p.vocab) { coarse_out[row0 + 2u] = c2; }
    if (row0 + 3u < p.vocab) { coarse_out[row0 + 3u] = c3; }
  }
}

var<workgroup> sh_px: array<vec4<f16>, 256>;
var<workgroup> sh_psum: array<f32, 32>;

fn vdot8_p(
  w0: vec4<f16>, w1: vec4<f16>, w2: vec4<f16>, w3: vec4<f16>,
  w4: vec4<f16>, w5: vec4<f16>, w6: vec4<f16>, w7: vec4<f16>,
  tb: u32
) -> f32 {
  var a = vec4<f32>(w0) * vec4<f32>(sh_px[tb]);
  a = fma(vec4<f32>(w1), vec4<f32>(sh_px[tb + 1u]), a);
  a = fma(vec4<f32>(w2), vec4<f32>(sh_px[tb + 2u]), a);
  a = fma(vec4<f32>(w3), vec4<f32>(sh_px[tb + 3u]), a);
  a = fma(vec4<f32>(w4), vec4<f32>(sh_px[tb + 4u]), a);
  a = fma(vec4<f32>(w5), vec4<f32>(sh_px[tb + 5u]), a);
  a = fma(vec4<f32>(w6), vec4<f32>(sh_px[tb + 6u]), a);
  a = fma(vec4<f32>(w7), vec4<f32>(sh_px[tb + 7u]), a);
  return (a.x + a.y) + (a.z + a.w);
}

// 128 rows/WG, 1 thread/row (16 tokens/thread -> zero duplicate weight loads!)
@compute @workgroup_size(128)
fn prog_top4_tiled(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x * 64u + (lid.x >> 1u);
  let t0 = (lid.x & 1u) * 8u;
  let tok_base = wid.y * 16u;
  let num_blocks = p.in_dim >> 5u;
  let in_v4 = p.in_dim >> 2u;
  let valid = row < p.vocab;
  let b_base = row * num_blocks;

  var c0: f32=0.0; var c1: f32=0.0; var c2: f32=0.0; var c3: f32=0.0;
  var c4: f32=0.0; var c5: f32=0.0; var c6: f32=0.0; var c7: f32=0.0;

  let xt = lid.x >> 3u; let xk = lid.x & 7u;
  let t_global = tok_base + xt;
  let t_ok = t_global < p.batch;
  let t_safe = min(t_global, p.batch - 1u);
  let tb0 = t0 << 3u;
  let even_blocks = num_blocks & 0xfffffffeu;

  for (var blk: u32 = 0u; blk < even_blocks; blk += 2u) {
    let kb0 = blk << 3u; let kb1 = kb0 + 8u;
    let v0 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb0 + xk], t_ok);
    let v1 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb1 + xk], t_ok);
    sh_px[lid.x] = v0; sh_px[128u + lid.x] = v1;

    let vf0 = vec4<f32>(v0);
    var s0 = (vf0.x + vf0.y) + (vf0.z + vf0.w);
    s0 += subgroupShuffleXor(s0, 1u); s0 += subgroupShuffleXor(s0, 2u); s0 += subgroupShuffleXor(s0, 4u);
    let vf1 = vec4<f32>(v1);
    var s1 = (vf1.x + vf1.y) + (vf1.z + vf1.w);
    s1 += subgroupShuffleXor(s1, 1u); s1 += subgroupShuffleXor(s1, 2u); s1 += subgroupShuffleXor(s1, 4u);

    if (xk == 0u) { sh_psum[xt] = s0; sh_psum[16u + xt] = s1; }
    workgroupBarrier();
    if (valid) {
      {
        let idx = b_base + blk; let d = f32(scales[idx]); let q = top_qs[idx];
        let w0 = lo4(q.x); let w1 = lo4(q.y); let w2 = lo4(q.z); let w3 = lo4(q.w);
        let w4 = hi4(q.x); let w5 = hi4(q.y); let w6 = hi4(q.z); let w7 = hi4(q.w);
        c0 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+0u)*16.0 - 120.5*sh_psum[t0+0u], d, c0);
        c1 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+8u)*16.0 - 120.5*sh_psum[t0+1u], d, c1);
        c2 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+16u)*16.0 - 120.5*sh_psum[t0+2u], d, c2);
        c3 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+24u)*16.0 - 120.5*sh_psum[t0+3u], d, c3);
        c4 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+32u)*16.0 - 120.5*sh_psum[t0+4u], d, c4);
        c5 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+40u)*16.0 - 120.5*sh_psum[t0+5u], d, c5);
        c6 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+48u)*16.0 - 120.5*sh_psum[t0+6u], d, c6);
        c7 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+56u)*16.0 - 120.5*sh_psum[t0+7u], d, c7);
      }
      {
        let idx = b_base + blk + 1u; let d = f32(scales[idx]); let q = top_qs[idx];
        let w0 = lo4(q.x); let w1 = lo4(q.y); let w2 = lo4(q.z); let w3 = lo4(q.w);
        let w4 = hi4(q.x); let w5 = hi4(q.y); let w6 = hi4(q.z); let w7 = hi4(q.w);
        let b1 = 128u + tb0;
        c0 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+0u)*16.0 - 120.5*sh_psum[16u+t0+0u], d, c0);
        c1 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+8u)*16.0 - 120.5*sh_psum[16u+t0+1u], d, c1);
        c2 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+16u)*16.0 - 120.5*sh_psum[16u+t0+2u], d, c2);
        c3 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+24u)*16.0 - 120.5*sh_psum[16u+t0+3u], d, c3);
        c4 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+32u)*16.0 - 120.5*sh_psum[16u+t0+4u], d, c4);
        c5 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+40u)*16.0 - 120.5*sh_psum[16u+t0+5u], d, c5);
        c6 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+48u)*16.0 - 120.5*sh_psum[16u+t0+6u], d, c6);
        c7 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,b1+56u)*16.0 - 120.5*sh_psum[16u+t0+7u], d, c7);
      }
    }
    workgroupBarrier();
  }
  if (even_blocks < num_blocks) {
    let kb0 = even_blocks << 3u;
    let v0 = select(vec4<f16>(0.0), x[t_safe * in_v4 + kb0 + xk], t_ok);
    sh_px[lid.x] = v0;
    let vf0 = vec4<f32>(v0);
    var s0 = (vf0.x + vf0.y) + (vf0.z + vf0.w);
    s0 += subgroupShuffleXor(s0, 1u); s0 += subgroupShuffleXor(s0, 2u); s0 += subgroupShuffleXor(s0, 4u);
    if (xk == 0u) { sh_psum[xt] = s0; }
    workgroupBarrier();
    if (valid) {
      let idx = b_base + even_blocks; let d = f32(scales[idx]); let q = top_qs[idx];
      let w0 = lo4(q.x); let w1 = lo4(q.y); let w2 = lo4(q.z); let w3 = lo4(q.w);
      let w4 = hi4(q.x); let w5 = hi4(q.y); let w6 = hi4(q.z); let w7 = hi4(q.w);
      c0 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+0u)*16.0 - 120.5*sh_psum[t0+0u], d, c0);
      c1 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+8u)*16.0 - 120.5*sh_psum[t0+1u], d, c1);
      c2 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+16u)*16.0 - 120.5*sh_psum[t0+2u], d, c2);
      c3 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+24u)*16.0 - 120.5*sh_psum[t0+3u], d, c3);
      c4 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+32u)*16.0 - 120.5*sh_psum[t0+4u], d, c4);
      c5 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+40u)*16.0 - 120.5*sh_psum[t0+5u], d, c5);
      c6 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+48u)*16.0 - 120.5*sh_psum[t0+6u], d, c6);
      c7 = fma(vdot8_p(w0,w1,w2,w3,w4,w5,w6,w7,tb0+56u)*16.0 - 120.5*sh_psum[t0+7u], d, c7);
    }
  }
  if (valid) {
    let V = p.vocab;
    if (tok_base + t0 + 0u < p.batch) { coarse_out[(tok_base + t0 + 0u) * V + row] = c0; }
    if (tok_base + t0 + 1u < p.batch) { coarse_out[(tok_base + t0 + 1u) * V + row] = c1; }
    if (tok_base + t0 + 2u < p.batch) { coarse_out[(tok_base + t0 + 2u) * V + row] = c2; }
    if (tok_base + t0 + 3u < p.batch) { coarse_out[(tok_base + t0 + 3u) * V + row] = c3; }
    if (tok_base + t0 + 4u < p.batch) { coarse_out[(tok_base + t0 + 4u) * V + row] = c4; }
    if (tok_base + t0 + 5u < p.batch) { coarse_out[(tok_base + t0 + 5u) * V + row] = c5; }
    if (tok_base + t0 + 6u < p.batch) { coarse_out[(tok_base + t0 + 6u) * V + row] = c6; }
    if (tok_base + t0 + 7u < p.batch) { coarse_out[(tok_base + t0 + 7u) * V + row] = c7; }
  }
}

var<workgroup> sh_lb: array<f32, 32>;
var<workgroup> sh_li: array<u32, 32>;
var<workgroup> sh_thresh: f32;
var<workgroup> sh_xnorm: f32;
var<workgroup> sh_win_sg: u32;

// Pass 2: Compute ||x||_2 once per token and find certified K-th lower-bound threshold
// using exact Cauchy-Schwarz L2 radius (radii[v] * ||x||_2).
@compute @workgroup_size(256)
fn prog_find_thresh(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.x;
  if (t >= p.batch) { return; }
  let V = p.vocab;
  let base = t * V;
  let n_sg = 256u / sg_size;

  // Exact ||x[t]||_2 over rounded f16 activations
  let in_v4 = p.in_dim >> 2u;
  let x_base = t * in_v4;
  var x_sq: f32 = 0.0;
  for (var i = lid.x; i < in_v4; i += 256u) {
    let xv = vec4<f32>(x[x_base + i]);
    x_sq += dot(xv, xv);
  }
  x_sq = subgroupAdd(x_sq);
  if (lane == 0u) { sh_lb[sg] = x_sq; }
  workgroupBarrier();
  if (lid.x == 0u) {
    var tot: f32 = 0.0;
    for (var s: u32 = 0u; s < n_sg; s++) { tot += sh_lb[s]; }
    sh_xnorm = sqrt(tot);
  }
  workgroupBarrier();
  let x_norm = sh_xnorm;

  // Find K-th largest lower bound: coarse - radii[v] * ||x||_2
  if (p.top_k <= 1u) {
    var lmax: f32 = -1e30;
    for (var v = lid.x; v < V; v += 256u) {
      let c = coarse_out[base + v];
      let reach = radii[v] * x_norm + 1e-4;
      lmax = max(lmax, c - reach);
    }
    lmax = subgroupMax(lmax);
    if (lane == 0u) { sh_lb[sg] = lmax; }
    workgroupBarrier();
    if (lid.x == 0u) {
      var m = sh_lb[0];
      for (var s: u32 = 1u; s < n_sg; s++) { m = max(m, sh_lb[s]); }
      tok_meta[t] = vec2<f32>(m, x_norm);
    }
  } else {
    var v0: f32 = -1e30; var i0: u32 = 0u;
    var v1: f32 = -1e30; var i1: u32 = 0u;
    for (var v = lid.x; v < V; v += 256u) {
      let c = coarse_out[base + v];
      let reach = radii[v] * x_norm + 1e-4;
      let lb = c - reach;
      if (lb > v0) { v1 = v0; i1 = i0; v0 = lb; i0 = v; }
      else if (lb > v1) { v1 = lb; i1 = v; }
    }
    for (var k: u32 = 0u; k < p.top_k; k++) {
      let smax = subgroupMax(v0);
      let wlane = subgroupMin(select(sg_size, lane, v0 == smax));
      let wid_sg = subgroupShuffle(i0, wlane);
      if (lane == 0u) { sh_lb[sg] = smax; sh_li[sg] = wid_sg; }
      workgroupBarrier();
      if (lid.x == 0u) {
        var bv = sh_lb[0]; var bsg: u32 = 0u;
        for (var s: u32 = 1u; s < n_sg; s++) {
          if (sh_lb[s] > bv) { bv = sh_lb[s]; bsg = s; }
        }
        sh_thresh = bv;
        sh_win_sg = bsg;
      }
      workgroupBarrier();
      if (sg == sh_win_sg && lane == wlane) { v0 = v1; i0 = i1; v1 = -1e30; }
    }
    if (lid.x == 0u) {
      tok_meta[t] = vec2<f32>(sh_thresh, x_norm);
    }
  }
}

var<workgroup> sh_wg_cnt: atomic<u32>;
var<workgroup> sh_wg_n: u32;
var<workgroup> sh_wg_surv: array<u32, 128>;

// Pass 3: Magnitude-style zero-truncation refinement directly in-place on coarse_out (logitsBuf).
// Each 128-thread WG checks 128 consecutive vocab rows; pruned rows are masked to -1e30;
// surviving rows are compacted into workgroup-local sh_wg_surv[0..127] (impossible to overflow!)
// and load-balanced across all subgroups in exact Q8_0 with 100% workgroup-uniform control flow.
@compute @workgroup_size(128)
fn prog_refine_ballot(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let t = wid.y;
  if (t >= p.batch) { return; }
  if (lid.x == 0u) { atomicStore(&sh_wg_cnt, 0u); }
  workgroupBarrier();

  let V = p.vocab;
  let base = t * V;
  let tmeta = tok_meta[t];
  let thr = tmeta.x;
  let x_norm = tmeta.y;
  let v = wid.x * 128u + lid.x;
  if (v < V) {
    let c = coarse_out[base + v];
    let reach = radii[v] * x_norm + 1e-4;
    if (c + reach >= thr) {
      let slot = atomicAdd(&sh_wg_cnt, 1u);
      sh_wg_surv[slot] = v;
    } else {
      coarse_out[base + v] = -1e30;
    }
  }
  workgroupBarrier();
  if (lid.x == 0u) { sh_wg_n = atomicLoad(&sh_wg_cnt); }
  let n_surv = workgroupUniformLoad(&sh_wg_n);
  if (n_surv == 0u) { return; }

  let n_sg = 128u / sg_size;
  let rounds = (n_surv + n_sg - 1u) / n_sg;
  let num_blocks = p.in_dim >> 5u;
  let in_v4 = p.in_dim >> 2u;
  let x_base = t * in_v4;

  for (var r: u32 = 0u; r < rounds; r++) {
    let s = r * n_sg + sg;
    let v_surv = sh_wg_surv[min(s, n_surv - 1u)];
    let b0 = v_surv * num_blocks;
    var acc: f32 = 0.0;
    for (var blk = lane; blk < num_blocks; blk += sg_size) {
      let o = x_base + (blk << 3u);
      let x0=x[o]; let x1=x[o+1u]; let x2=x[o+2u]; let x3=x[o+3u];
      let x4=x[o+4u]; let x5=x[o+5u]; let x6=x[o+6u]; let x7=x[o+7u];
      let idx = (b0 + blk) * 2u;
      let d = f32(scales[b0 + blk]);
      acc += dot_i8_f16(exact_qs[idx], exact_qs[idx + 1u], x0,x1,x2,x3,x4,x5,x6,x7) * d;
    }
    acc = subgroupAdd(acc);
    if (lane == 0u && s < n_surv) { coarse_out[base + v_surv] = acc; }
  }
}
`;

// ============================================================================
// 4. GPU-Side `draft_select_chain` (ported from Magnitude `draft_select_chain.metal`)
//    Runs ALL `n_draft` sequential steps of DFlash2 CandidateSelector in 1 GPU launch!
// ============================================================================

export const WGSL_DRAFT_SELECT_CHAIN = /* wgsl */ `
enable f16;
enable subgroups;

struct SelChainParams {
  n_draft: u32, top_k: u32, rank: u32, anchor_id: u32,
};
@group(0) @binding(0) var<uniform> p: SelChainParams;
@group(0) @binding(1) var<storage, read> top_ids: array<u32>;
@group(0) @binding(2) var<storage, read> top_vals: array<f32>;
@group(0) @binding(3) var<storage, read> hidden_proj: array<f16>;
@group(0) @binding(4) var<storage, read> pred_tbl: array<f16>;
@group(0) @binding(5) var<storage, read> succ_tbl: array<f16>;
@group(0) @binding(6) var<storage, read_write> out_verify_ids: array<u32>;

var<workgroup> sh_joint: array<f32, 1024>;
var<workgroup> sh_best_v: array<f32, 32>;
var<workgroup> sh_best_i: array<u32, 32>;
var<workgroup> sh_prev: u32;

@compute @workgroup_size(256)
fn draft_select_chain(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 256u / sg_size;
  let R = p.rank;
  let K = p.top_k;
  if (lid.x == 0u) {
    sh_prev = p.anchor_id;
    out_verify_ids[0] = p.anchor_id;
  }
  workgroupBarrier();

  for (var s: u32 = 0u; s < p.n_draft; s++) {
    let prev = sh_prev;
    let p_off = prev * R;
    let h_off = s * R;
    for (var r = lid.x; r < R; r += 256u) {
      sh_joint[r] = f32(pred_tbl[p_off + r]) * f32(hidden_proj[h_off + r]);
    }
    workgroupBarrier();

    var best_score: f32 = -1e30;
    var best_tok: u32 = 0u;
    let c_base = s * K;
    for (var k = sg; k < K; k += n_sg) {
      let cand = top_ids[c_base + k];
      let s_off = cand * R;
      var dot_acc: f32 = 0.0;
      for (var r = lane; r < R; r += sg_size) {
        dot_acc = fma(sh_joint[r], f32(succ_tbl[s_off + r]), dot_acc);
      }
      let score = subgroupAdd(dot_acc) + top_vals[c_base + k];
      if (score > best_score) {
        best_score = score;
        best_tok = cand;
      }
    }
    if (lane == 0u) {
      sh_best_v[sg] = best_score;
      sh_best_i[sg] = best_tok;
    }
    workgroupBarrier();

    if (lid.x == 0u) {
      var bv: f32 = sh_best_v[0];
      var bt: u32 = sh_best_i[0];
      let active_sgs = min(n_sg, K);
      for (var w: u32 = 1u; w < active_sgs; w++) {
        if (sh_best_v[w] > bv) { bv = sh_best_v[w]; bt = sh_best_i[w]; }
      }
      out_verify_ids[s + 1u] = bt;
      sh_prev = bt;
    }
    workgroupBarrier();
  }
}
`;

// ============================================================================
// 5. GPU-Side Indexed MoE Routed Expert FFN (`moe_gate_up_*` + `moe_down_accum_*`)
//    Zero CPU sync, operates directly on stacked 3D expert tensors indexed by
//    router `moe_ids[t * top_k + k]` and weighted by `moe_weights[t * top_k + k]`.
// ============================================================================

function genMoeExpertsModule(fmt: QuantFormat): string {
  const isQ8 = fmt === 'q8_0';
  const isQ41 = fmt === 'q4_1';
  const qAcc = (qsName: string, scName: string, minName: string, idxExpr: string, accVar: string): string => {
    if (isQ8) {
      return `{ let q2 = (${idxExpr}) * 2u; let d = f32(${scName}[${idxExpr}]); ${accVar} += dot_i8_f16(${qsName}[q2], ${qsName}[q2 + 1u], x0,x1,x2,x3,x4,x5,x6,x7) * d; }`;
    }
    if (isQ41) {
      return `{ let d = f32(${scName}[${idxExpr}]); let m = f32(${minName}[${idxExpr}]); ${accVar} += dot_u4_f16(${qsName}[${idxExpr}], x0,x1,x2,x3,x4,x5,x6,x7) * d + m * sum_x; }`;
    }
    return `{ let d = f32(${scName}[${idxExpr}]); ${accVar} += (dot_u4_f16(${qsName}[${idxExpr}], x0,x1,x2,x3,x4,x5,x6,x7) - 8.0 * sum_x) * d; }`;
  };

  return WGSL_COMMON_HELPERS + /* wgsl */ `
struct MoeParams {
  hidden: u32, inter: u32, batch: u32, top_k: u32,
  act_id: u32, add_residual: u32, num_experts: u32, _p0: u32,
};
@group(0) @binding(0) var<uniform> mp: MoeParams;
@group(0) @binding(1) var<storage, read> x_in: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> moe_ids: array<u32>;
@group(0) @binding(3) var<storage, read> moe_wts: array<f32>;
@group(0) @binding(4) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> w_sc: array<f16>;
@group(0) @binding(6) var<storage, read> w_mn: array<f16>;
@group(0) @binding(7) var<storage, read_write> mid_out: array<f16>;
@group(0) @binding(8) var<storage, read_write> y_out: array<f32>;

// Grid: (ceil(inter / n_sg), batch * top_k)
// w_qs/w_sc/w_mn hold concatenated [gate_exps (num_experts * inter), up_exps (num_experts * inter)]
@compute @workgroup_size(128)
fn moe_gate_up_${fmt}(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 128u / sg_size;
  let row = wid.x * n_sg + sg;
  let slot = wid.y;
  if (row >= mp.inter || slot >= mp.batch * mp.top_k) { return; }
  let t = slot / mp.top_k;
  let eid = moe_ids[slot];
  let num_blocks = mp.hidden >> 5u;
  let in_v4 = mp.hidden >> 2u;
  let x_base = t * in_v4;
  let g_base = (eid * mp.inter + row) * num_blocks;
  let u_base = ((mp.num_experts + eid) * mp.inter + row) * num_blocks;
  var gv: f32 = 0.0;
  var uv: f32 = 0.0;
  for (var blk = lane; blk < num_blocks; blk += sg_size) {
    let xb = x_base + (blk << 3u);
    let x0=x_in[xb]; let x1=x_in[xb+1u]; let x2=x_in[xb+2u]; let x3=x_in[xb+3u];
    let x4=x_in[xb+4u]; let x5=x_in[xb+5u]; let x6=x_in[xb+6u]; let x7=x_in[xb+7u];
    ${isQ8 ? '' : 'let sx = (vec4<f32>(x0)+vec4<f32>(x1))+(vec4<f32>(x2)+vec4<f32>(x3))+(vec4<f32>(x4)+vec4<f32>(x5))+(vec4<f32>(x6)+vec4<f32>(x7)); let sum_x = (sx.x+sx.y)+(sx.z+sx.w);'}
    ${qAcc('w_qs', 'w_sc', 'w_mn', 'g_base + blk', 'gv')}
    ${qAcc('w_qs', 'w_sc', 'w_mn', 'u_base + blk', 'uv')}
  }
  gv = subgroupAdd(gv);
  uv = subgroupAdd(uv);
  if (lane == 0u) {
    mid_out[slot * mp.inter + row] = clamp_f16(apply_act(gv, mp.act_id) * uv);
  }
}

// Grid: (ceil(hidden / n_sg), batch)
@compute @workgroup_size(128)
fn moe_down_accum_${fmt}(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let n_sg = 128u / sg_size;
  let row = wid.x * n_sg + sg;
  let t = wid.y;
  if (row >= mp.hidden || t >= mp.batch) { return; }
  let num_blocks = mp.inter >> 5u;
  let in_v4 = mp.inter >> 2u;
  var total: f32 = 0.0;
  for (var k: u32 = 0u; k < mp.top_k; k++) {
    let slot = t * mp.top_k + k;
    let eid = moe_ids[slot];
    let wt = moe_wts[slot];
    let x_base = slot * in_v4;
    let b_base = (eid * mp.hidden + row) * num_blocks;
    var acc: f32 = 0.0;
    for (var blk = lane; blk < num_blocks; blk += sg_size) {
      let xb = x_base + (blk << 3u);
      let x0=x_in[xb]; let x1=x_in[xb+1u]; let x2=x_in[xb+2u]; let x3=x_in[xb+3u];
      let x4=x_in[xb+4u]; let x5=x_in[xb+5u]; let x6=x_in[xb+6u]; let x7=x_in[xb+7u];
      ${isQ8 ? '' : 'let sx = (vec4<f32>(x0)+vec4<f32>(x1))+(vec4<f32>(x2)+vec4<f32>(x3))+(vec4<f32>(x4)+vec4<f32>(x5))+(vec4<f32>(x6)+vec4<f32>(x7)); let sum_x = (sx.x+sx.y)+(sx.z+sx.w);'}
      ${qAcc('w_qs', 'w_sc', 'w_mn', 'b_base + blk', 'acc')}
    }
    total += wt * subgroupAdd(acc);
  }
  if (lane == 0u) {
    let dst = t * mp.hidden + row;
    if (mp.add_residual != 0u) { y_out[dst] += total; } else { y_out[dst] = total; }
  }
}
`;
}

export const WGSL_MOE_EXPERTS_Q4_0 = genMoeExpertsModule('q4_0');
export const WGSL_MOE_EXPERTS_Q4_1 = genMoeExpertsModule('q4_1');
export const WGSL_MOE_EXPERTS_Q8_0 = genMoeExpertsModule('q8_0');

// Backwards-compatible alias for drafter Q8_0 tiled GEMM
export const WGSL_GEMM_Q8_TILED16 = WGSL_LINEAR_Q8_0;
