// Tsunami WebNN Executor Primitives (Core ML / Apple Neural Engine friendly).
// Pure backend ops — zero model or drafter architecture knowledge.

import { ActivationKind, type ActivationKindType, type RopeScalingSpec } from '../../families/contracts.ts';
import { buildRopeInvFreqs } from '../webgpu/ops.ts';

export function f32ToF16Array(f32Arr: Float32Array): Float16Array {
  const f16 = new Float16Array(f32Arr.length);
  for (let i = 0; i < f32Arr.length; i++) f16[i] = f32Arr[i];
  return f16;
}

export function buildRopeCosSinTables(
  headDim: number,
  rotPairs: number,
  theta: number,
  maxPos: number,
  scaling: RopeScalingSpec | null = null,
): { cos: Float32Array; sin: Float32Array } {
  const freqs = buildRopeInvFreqs(headDim, rotPairs, theta, scaling);
  const cos = new Float32Array(maxPos * rotPairs);
  const sin = new Float32Array(maxPos * rotPairs);
  for (let p = 0; p < maxPos; p++) {
    const base = p * rotPairs;
    for (let j = 0; j < rotPairs; j++) {
      const a = p * freqs[j];
      cos[base + j] = Math.cos(a);
      sin[base + j] = Math.sin(a);
    }
  }
  return { cos, sin };
}

export type WebNnQuantizeMode = 'fp16' | 'int8' | 'int4' | 'int4-mlp';

export interface WebNnCapabilities {
  isCoreML: boolean;
  supportsInt4: boolean;
  supportsInt8: boolean;
}

export interface BuildConvWeightOptions {
  quantize?: WebNnQuantizeMode;
  allowInt4?: boolean;
  minInt4Elements?: number;
  weightScale?: number;
}

export interface PersistentTensorAllocator {
  alloc(shape: number[], rw?: boolean): Promise<MLTensor>;
  state: { usingIoSurface: boolean };
}

interface OpLimitsLike {
  scatterElements?: { input?: { dataTypes?: string[] } };
  dequantizeLinear?: { input?: { dataTypes?: string[] } };
}

/**
 * Checks WebNN context capabilities relevant to Core ML / ANE execution.
 */
export function probeWebNnCapabilities(mlContext: MLContext): WebNnCapabilities {
  const limits = (mlContext.opSupportLimits?.() ?? {}) as OpLimitsLike;
  return {
    isCoreML: !limits.scatterElements?.input?.dataTypes?.includes('int64'),
    supportsInt4: !!limits.dequantizeLinear?.input?.dataTypes?.includes('int4'),
    supportsInt8: !!limits.dequantizeLinear?.input?.dataTypes?.includes('int8'),
  };
}

/**
 * Builds a 4D NCHW `[outC, inC, 1, 1]` constant weight tensor for `conv2d` 1x1 linear
 * projections on ANE, supporting per-channel symmetric `int4` (`[-7, 7]`, `zp=0`, hits
 * Apple M4/M5 hardware W4A16 decompression), per-channel `int8` (`[-127, 127]`), or `fp16`.
 */
export function buildConvWeight(
  b: MLGraphBuilder,
  f16: Float16Array,
  outC: number,
  inC: number,
  {
    quantize = 'int8',
    allowInt4 = true,
    minInt4Elements = 1024 * 1024,
    weightScale = 1.0,
  }: BuildConvWeightOptions = {},
): MLOperand {
  const useInt4 = (quantize === 'int4' || (quantize === 'int4-mlp' && allowInt4))
    && (outC * inC >= minInt4Elements)
    && ((inC & 1) === 0);

  if (useInt4) {
    const packed = new Uint8Array((outC * inC) >>> 1);
    const s = new Float16Array(outC);
    const z = new Uint8Array(Math.ceil(outC / 2));
    for (let o = 0; o < outC; o++) {
      const base = o * inC;
      let maxAbs = 0;
      for (let i = 0; i < inC; i++) {
        const a = Math.abs(f16[base + i]);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs > 0 ? (maxAbs / 7.0) * weightScale : 1.0;
      const inv = maxAbs > 0 ? 7.0 / maxAbs : 0.0;
      s[o] = scale;
      const pBase = base >>> 1;
      for (let i = 0; i < inC; i += 2) {
        const q0 = Math.max(-7, Math.min(7, Math.round(f16[base + i] * inv))) & 0x0f;
        const q1 = Math.max(-7, Math.min(7, Math.round(f16[base + i + 1] * inv))) & 0x0f;
        packed[pBase + (i >>> 1)] = q0 | (q1 << 4);
      }
    }
    return b.dequantizeLinear(
      b.constant({ dataType: 'int4', shape: [outC, inC, 1, 1] }, packed),
      b.constant({ dataType: 'float16', shape: [outC, 1, 1, 1] }, s),
      b.constant({ dataType: 'int4', shape: [outC, 1, 1, 1] }, z),
    );
  }

  if (quantize !== 'int8' && quantize !== 'int4' && quantize !== 'int4-mlp') {
    if (weightScale === 1.0) {
      return b.constant({ dataType: 'float16', shape: [outC, inC, 1, 1] }, f16);
    }
    const scaled = new Float16Array(f16.length);
    for (let i = 0; i < f16.length; i++) scaled[i] = f16[i] * weightScale;
    return b.constant({ dataType: 'float16', shape: [outC, inC, 1, 1] }, scaled);
  }

  const q = new Int8Array(outC * inC);
  const s = new Float16Array(outC);
  const z = new Int8Array(outC);
  for (let o = 0; o < outC; o++) {
    const base = o * inC;
    let maxAbs = 0;
    for (let i = 0; i < inC; i++) {
      const a = Math.abs(f16[base + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 0 ? (maxAbs / 127.0) * weightScale : 1.0;
    const inv = maxAbs > 0 ? 127.0 / maxAbs : 0.0;
    s[o] = scale;
    for (let i = 0; i < inC; i++) {
      q[base + i] = Math.max(-127, Math.min(127, Math.round(f16[base + i] * inv)));
    }
  }
  return b.dequantizeLinear(
    b.constant({ dataType: 'int8', shape: [outC, inC, 1, 1] }, q),
    b.constant({ dataType: 'float16', shape: [outC, 1, 1, 1] }, s),
    b.constant({ dataType: 'int8', shape: [outC, 1, 1, 1] }, z),
  );
}

/**
 * Applies `Silu`, `GeluTanh` (Gemma), `Gelu`, or `Relu2` purely in FP16 WebNN ops.
 */
export function applyActivationWebNn(
  b: MLGraphBuilder,
  g: MLOperand,
  activation: ActivationKindType = ActivationKind.Silu,
): MLOperand {
  if (activation === ActivationKind.GeluTanh || activation === ActivationKind.Gelu) {
    if (typeof b.gelu === 'function') return b.gelu(g);
    const half = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([0.5]));
    const one = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([1.0]));
    const c1 = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([0.79788456]));
    const c2 = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([0.044715]));
    const g3 = b.mul(b.mul(g, g), g);
    const inner = b.mul(c1, b.add(g, b.mul(c2, g3)));
    return b.mul(b.mul(half, g), b.add(one, b.tanh(inner)));
  }
  if (activation === ActivationKind.Relu2) {
    const r = b.relu(g);
    return b.mul(r, r);
  }
  return b.mul(g, b.sigmoid(g));
}

/**
 * Dynamic max-abs pure float16 RMSNorm: normalizes `xs = x / (max(|x|) + tiny)` so
 * `|xs| <= 1.0` everywhere — immune to FP16 overflow up to +/-65504 AND immune to FP16
 * subnormal underflow (`mean(xs^2) >= 1/H`), staying 100% fused on Apple Neural Engine.
 */
export function rmsNormF16(
  b: MLGraphBuilder,
  x: MLOperand,
  axis: number,
  wShape: number[],
  wF16: Float16Array,
  _epsC16: MLOperand | null,
  negHalfC16: MLOperand,
  _scaleDownC16?: MLOperand | null,
): MLOperand {
  const w = b.constant({ dataType: 'float16', shape: wShape }, wF16);
  const tiny = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([6.2e-5]));
  const mAbs = b.add(b.reduceMax(b.abs(x), { axes: [axis], keepDimensions: true }), tiny);
  const xs = b.div(x, mAbs);
  const m = b.reduceMean(b.mul(xs, xs), { axes: [axis], keepDimensions: true });
  const inv = b.pow(b.add(m, tiny), negHalfC16);
  return b.mul(b.mul(xs, inv), w);
}

/**
 * Float32-accumulated RMSNorm for inputs with extreme dynamic range.
 */
export function rmsNormF32(
  b: MLGraphBuilder,
  x: MLOperand,
  axis: number,
  wShape: number[],
  wF16: Float16Array,
  epsC32: MLOperand,
  negHalfC32: MLOperand,
): MLOperand {
  const w = b.constant({ dataType: 'float16', shape: wShape }, wF16);
  const x32 = b.cast(x, 'float32');
  const m32 = b.reduceMean(b.mul(x32, x32), { axes: [axis], keepDimensions: true });
  const inv32 = b.pow(b.add(m32, epsC32), negHalfC32);
  return b.mul(b.cast(b.mul(x32, inv32), 'float16'), w);
}

/**
 * Pure 4D Interleaved RoPE (supports arbitrary partial or full `rotPairs`) — zero 5D tensors.
 */
export function ropeInterleaved4d(
  b: MLGraphBuilder,
  x4: MLOperand,
  nH: number,
  seq: number,
  headDim: number,
  cosIn: MLOperand,
  sinIn: MLOperand,
  rotPairs = headDim >> 1,
): MLOperand {
  const rotDim = rotPairs * 2;
  const xWork = rotDim === headDim ? x4 : b.slice(x4, [0, 0, 0, 0], [1, nH, seq, rotDim]);
  const pairs = b.reshape(xWork, [nH, seq, rotPairs, 2]);
  const [x0, x1] = b.split(pairs, 2, { axis: 3 });
  const c4 = b.reshape(cosIn, [1, seq, rotPairs, 1]);
  const s4 = b.reshape(sinIn, [1, seq, rotPairs, 1]);
  const r0 = b.sub(b.mul(x0, c4), b.mul(x1, s4));
  const r1 = b.add(b.mul(x1, c4), b.mul(x0, s4));
  const rot = b.reshape(b.concat([r0, r1], 3), [1, nH, seq, rotDim]);
  if (rotDim === headDim) return rot;
  const pass = b.slice(x4, [0, 0, 0, rotDim], [1, nH, seq, headDim - rotDim]);
  return b.concat([rot, pass], 3);
}

/**
 * Pure 4D partial or full NEOX RoPE for `x4: [1, nH, seq, headDim]`.
 * Uses exact `slice` for arbitrary `rotPairs` (handles 25%, 50%, 75%, 100% partial RoPE!).
 */
export function ropeNeox4d(
  b: MLGraphBuilder,
  x4: MLOperand,
  rotPairs: number,
  cosIn: MLOperand,
  sinIn: MLOperand,
): MLOperand {
  const [n0, nH, seq, headDim] = x4.shape;
  const halfD = headDim >> 1;
  const [a, c] = b.split(x4, 2, { axis: 3 });
  if (rotPairs >= halfD) {
    const r0 = b.sub(b.mul(a, cosIn), b.mul(c, sinIn));
    const r1 = b.add(b.mul(c, cosIn), b.mul(a, sinIn));
    return b.concat([r0, r1], 3);
  }
  const passD = halfD - rotPairs;
  const aRot = b.slice(a, [0, 0, 0, 0], [n0, nH, seq, rotPairs]);
  const aPass = b.slice(a, [0, 0, 0, rotPairs], [n0, nH, seq, passD]);
  const cRot = b.slice(c, [0, 0, 0, 0], [n0, nH, seq, rotPairs]);
  const cPass = b.slice(c, [0, 0, 0, rotPairs], [n0, nH, seq, passD]);
  const r0 = b.sub(b.mul(aRot, cosIn), b.mul(cRot, sinIn));
  const r1 = b.add(b.mul(cRot, cosIn), b.mul(aRot, sinIn));
  return b.concat([r0, aPass, r1, cPass], 3);
}

/**
 * Allocates persistent float16 tensors ONCE at init (zero per-step alloc/leak), opting into
 * `exportableToGPU: true` (IOSurface-backed) when supported by Core ML WebNN.
 */
export function createPersistentTensorAllocator(
  mlContext: MLContext,
  { useIoSurface = true }: { useIoSurface?: boolean } = {},
): PersistentTensorAllocator {
  const state = { usingIoSurface: useIoSurface };
  const alloc = async (shape: number[], rw = true): Promise<MLTensor> => {
    if (state.usingIoSurface) {
      try {
        return await mlContext.createTensor({
          dataType: 'float16',
          shape,
          readable: rw,
          writable: rw,
          exportableToGPU: true,
        });
      } catch {
        state.usingIoSurface = false;
      }
    }
    return await mlContext.createTensor({
      dataType: 'float16',
      shape,
      readable: rw,
      writable: rw,
    });
  };
  return { alloc, state };
}
