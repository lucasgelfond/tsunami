// Tsunami Generic WebNN (Apple Neural Engine / Core ML) Draft Executor.
//
// Interprets ANY Magnitude-aligned `DraftDefinition` contract (`families/contracts.js`)
// with zero model-family hardcoding:
//   - Supports BOTH `.safetensors` and `.gguf` draft artifacts
//   - Supports BOTH `DraftVariant.DFlash` and `DraftVariant.DFlash2` (arbitrary conv kernel K,
//     optional `CandidateSelector`, optional QK-norm, per-layer `blockAttention[l]`)
//   - Single-dispatch fused `stepAndDraft`, per-stream ping-pong IOSurface KV cache, and
//     dynamic max-abs pure-FP16 RMSNorm (zero overflow, zero subnormal underflow, 100% ANE).

import {
  readF32Tensor,
  readSafetensorAsF16,
  repackAnyToQ8SplitSOA,
  type GgufArtifact,
  type Q8SplitSoa,
  type SafetensorsArtifact,
} from '../../core/gguf.ts';
import { CandidateSelector, topKOfParts, type DraftArtifact } from '../../core/draft-method.ts';
import type { DraftExecutor, DraftStepResult } from '../../core/speculative-runner.ts';
import {
  BlockAttention,
  DraftVariant,
  RotaryLayout,
  validateDraftDefinition,
  type AttentionOperator,
  type DecoderContract,
  type DenseFfnOperator,
  type DraftDefinition,
  type RotaryLayoutType,
} from '../../families/contracts.ts';
import {
  applyActivationWebNn,
  buildConvWeight,
  buildRopeCosSinTables,
  createPersistentTensorAllocator,
  f32ToF16Array,
  probeWebNnCapabilities,
  rmsNormF16,
  ropeInterleaved4d,
  ropeNeox4d,
  type WebNnQuantizeMode,
} from './ops.ts';

/** The Neural Engine takes at most 16,384 channels at once, so the vocabulary is scored in parts. */
const HEAD_PART = 16000;

export interface WebNnDraftOptions {
  /** The target's output head. With it the drafter scores the vocabulary itself, which leaves the GPU free. */
  lmHead?: Q8SplitSoa | null;
  maxCtxSeq?: number;
  quantize?: WebNnQuantizeMode;
  numStreams?: number;
  useIoSurface?: boolean;
}

interface WebNnDraftStream {
  ctxLen: number;
  kvPing: number;
  validMask: Uint8Array;
  kPack: [MLTensor, MLTensor] | null;
  vPack: [MLTensor, MLTensor] | null;
}

/** The target's output head, for `WebNnDraftOptions.lmHead`. None where its scores are capped, which only the GPU's readout does. */
export function outputHead(gguf: GgufArtifact, { entry, exit }: DecoderContract): Q8SplitSoa | null {
  return exit.softcap ? null : repackAnyToQ8SplitSOA(gguf, exit.tiedEmbedding ? entry.embedding : exit.projection);
}

function headRowsF16(head: Q8SplitSoa, first: number, count: number): Float16Array {
  const { inDim, qsI8 } = head;
  const scales = new Float16Array(head.scales.buffer, head.scales.byteOffset);
  const blocks = inDim >>> 5;
  const out = new Float16Array(count * inDim);
  for (let i = 0; i < out.length; i++) {
    const at = first * inDim + i;
    out[i] = qsI8[at] * scales[first * blocks + (i >>> 5)];
  }
  return out;
}

export class WebNnDraftExecutor implements DraftExecutor {
  readonly backend = 'webnn' as const;
  readonly ctx: MLContext;
  readonly artifact: DraftArtifact;
  readonly isGguf: boolean;
  readonly definition: DraftDefinition;
  readonly maxCtxSeq: number;
  quantize: WebNnQuantizeMode;
  readonly numStreams: number;
  readonly useIoSurface: boolean;
  ctxLen: number;
  readonly selector: CandidateSelector | null;
  readonly rotaryLayout: RotaryLayoutType;
  readonly ropeTheta: number;
  readonly hasCausalLayer: boolean;
  readonly hasBidirLayer: boolean;
  private readonly _streams: WebNnDraftStream[];
  readonly cosTable: Float32Array;
  readonly sinTable: Float32Array;

  isCoreML = false;
  supportsInt4 = false;
  usingIoSurface = false;
  buildMs = 0;

  private ctxIngestGraph!: MLGraph;
  private stepGraph!: MLGraph;
  private tTaps!: MLTensor;
  private tCosC!: MLTensor;
  private tSinC!: MLTensor;
  private tX!: MLTensor;
  private tMaskBidir: MLTensor | null = null;
  private tMaskCausal: MLTensor | null = null;
  private tCosQ!: MLTensor;
  private tSinQ!: MLTensor;
  private tHOut!: MLTensor;
  private tSelOut: MLTensor | null = null;
  private lmHead: Q8SplitSoa | null;
  private readonly headParts: number[] = [];
  private tLogits: MLTensor[] = [];
  private _tapsNchw!: Float16Array;
  private _cosBuf!: Float16Array;
  private _sinBuf!: Float16Array;
  private _maskBidirBuf: Float16Array | null = null;
  private _maskCausalBuf: Float16Array | null = null;

  constructor(
    mlContext: MLContext,
    artifact: DraftArtifact,
    draftDef: DraftDefinition,
    {
      maxCtxSeq = 512,
      quantize = 'int8',
      numStreams = 2,
      useIoSurface = true,
      lmHead = null,
    }: WebNnDraftOptions = {},
  ) {
    this.ctx = mlContext;
    this.artifact = artifact;
    this.isGguf = 'version' in artifact && 'meta' in artifact;
    this.definition = validateDraftDefinition(draftDef);
    this.maxCtxSeq = maxCtxSeq;
    this.quantize = quantize;
    this.numStreams = Math.max(1, numStreams);
    this.useIoSurface = useIoSurface;
    this.ctxLen = 0;
    this.lmHead = lmHead;

    this.selector = draftDef.method.variant === DraftVariant.DFlash2 && draftDef.method.selector
      ? new CandidateSelector(artifact, draftDef.method.selector)
      : null;

    const firstAttn = draftDef.blocks[0].sublayers[0].operator as AttentionOperator;
    this.rotaryLayout = firstAttn.rotary.layout;
    this.ropeTheta = firstAttn.rotary.theta;
    this.hasCausalLayer = draftDef.blockAttention.some((a) => a === BlockAttention.Causal);
    this.hasBidirLayer = draftDef.blockAttention.some((a) => a === BlockAttention.Bidirectional);

    this._streams = Array.from({ length: this.numStreams }, () => ({
      ctxLen: 0,
      kvPing: 0,
      validMask: new Uint8Array(maxCtxSeq),
      kPack: null,
      vPack: null,
    }));

    const { headDim } = draftDef.dimensions;
    const maxPos = maxCtxSeq + draftDef.blockSize + 64;
    const halfD = headDim >> 1;
    const ropeTbl = buildRopeCosSinTables(headDim, halfD, this.ropeTheta, maxPos, firstAttn.rotary.scaling ?? null);
    this.cosTable = ropeTbl.cos;
    this.sinTable = ropeTbl.sin;
  }

  _readTensorF16(name: string): Float16Array {
    if (!this.isGguf) return readSafetensorAsF16(this.artifact as SafetensorsArtifact, name);
    const gguf = this.artifact as GgufArtifact;
    const t = gguf.tensors.get(name)!;
    if (t.dims.length === 1) {
      return f32ToF16Array(readF32Tensor(gguf, name));
    }
    const q8 = repackAnyToQ8SplitSOA(gguf, name);
    const out = new Float16Array(q8.inDim * q8.outDim);
    const sc = new Float16Array(q8.scales.buffer);
    const bpr = q8.inDim >>> 5;
    for (let r = 0; r < q8.outDim; r++) {
      for (let blk = 0; blk < bpr; blk++) {
        const d = sc[r * bpr + blk];
        const base = r * q8.inDim + (blk << 5);
        for (let k = 0; k < 32; k++) out[base + k] = q8.qsI8[base + k] * d;
      }
    }
    return out;
  }

  async init(): Promise<this> {
    const t0 = performance.now();
    const caps = probeWebNnCapabilities(this.ctx);
    this.isCoreML = caps.isCoreML;
    this.supportsInt4 = caps.supportsInt4;
    if ((this.quantize === 'int4' || this.quantize === 'int4-mlp') && !this.supportsInt4) {
      this.quantize = 'int8';
    }

    await this._buildCtxIngestGraph();
    await this._buildStepAndDraftGraph();
    await this._allocTensors();

    const { hidden } = this.definition.dimensions;
    const inCh = this.definition.taps.length * hidden;
    await this.ingestContext(new Float16Array(inCh), 1, 0);
    await this.stepAndDraft(
      new Float16Array(inCh), 1, 0,
      new Float16Array(hidden * this.definition.blockSize), 1,
    );
    this.reset();
    this.buildMs = performance.now() - t0;
    return this;
  }

  _convWeight(
    b: MLGraphBuilder,
    outC: number,
    inC: number,
    names: string | string[],
    { allowInt4 = true, weightScale = 1.0 }: { allowInt4?: boolean; weightScale?: number } = {},
  ): MLOperand {
    let f16: Float16Array;
    if (typeof names === 'string') {
      f16 = this._readTensorF16(names);
    } else {
      const parts = names.map((n) => this._readTensorF16(n));
      f16 = new Float16Array(parts.reduce((a, p) => a + p.length, 0));
      let off = 0;
      for (const p of parts) { f16.set(p, off); off += p.length; }
    }
    return buildConvWeight(b, f16, outC, inC, { quantize: this.quantize, allowInt4, weightScale });
  }

  _applyRope(
    b: MLGraphBuilder,
    x4: MLOperand,
    nH: number,
    seq: number,
    headDim: number,
    rotPairs: number,
    layout: RotaryLayoutType,
    cosIn: MLOperand,
    sinIn: MLOperand,
  ): MLOperand {
    return layout === RotaryLayout.Interleaved
      ? ropeInterleaved4d(b, x4, nH, seq, headDim, cosIn, sinIn, rotPairs)
      : ropeNeox4d(b, x4, rotPairs, cosIn, sinIn);
  }

  _prepDynamicConv(
    b: MLGraphBuilder,
    xn: MLOperand,
    convSpec: { base: string; projection: string },
    B: number,
    H: number,
    G: number,
    C: number,
    K: number,
    zeroCol: MLOperand,
  ): { xConv: MLOperand; applyResidual: (res: MLOperand, out: MLOperand) => MLOperand } {
    const baseAll = this._readTensorF16(convSpec.base);
    const mkBase = (half: number, tap: number): MLOperand => {
      const off = (half * K + tap) * H;
      return b.constant({ dataType: 'float16', shape: [1, H, 1, 1] }, baseAll.slice(off, off + H));
    };
    const dynRaw = b.conv2d(xn, this._convWeight(b, 2 * K * G, H, convSpec.projection));
    const parts = b.split(dynRaw, 2 * K, { axis: 1 });
    const expandG = (p: MLOperand): MLOperand => b.reshape(
      b.expand(b.reshape(p, [1, G, 1, B]), [1, G, C, B]),
      [1, H, 1, B],
    );

    const c0: MLOperand[] = [], c1: MLOperand[] = [];
    for (let o = 0; o < K; o++) {
      c0.push(b.add(mkBase(0, o), expandG(parts[o])));
      c1.push(b.add(mkBase(1, o), expandG(parts[K + o])));
    }
    const shiftBy = (t: MLOperand, o: number): MLOperand => {
      if (o === 0) return t;
      const pads = Array.from({ length: o }, () => zeroCol);
      return b.concat([...pads, b.slice(t, [0, 0, 0, 0], [1, H, 1, B - o])], 3);
    };

    let xConv = b.mul(c0[0], xn);
    for (let o = 1; o < K; o++) xConv = b.add(xConv, b.mul(c0[o], shiftBy(xn, o)));

    const applyResidual = (res: MLOperand, out: MLOperand): MLOperand => {
      let acc = b.mul(c1[0], out);
      for (let o = 1; o < K; o++) acc = b.add(acc, b.mul(c1[o], shiftBy(out, o)));
      return b.add(res, acc);
    };
    return { xConv, applyResidual };
  }

  _emitIngest(
    b: MLGraphBuilder,
    tapsIn: MLOperand,
    cosIn: MLOperand,
    sinIn: MLOperand,
    kPrev: MLOperand,
    vPrev: MLOperand,
    negHalfC16: MLOperand,
  ): { kNext: MLOperand; vNext: MLOperand } {
    const def = this.definition;
    const { hidden, nKvHeads, headDim } = def.dimensions;
    const nLayers = def.blocks.length;
    const C = def.blockSize;
    const S = this.maxCtxSeq;
    const inCh = def.taps.length * hidden;
    const kvCh = nKvHeads * headDim;

    const wFc = this._convWeight(b, hidden, inCh, def.fusion.projection);
    const hNormW = this._readTensorF16(def.fusion.norm.weight);
    // Pre-normalize taps per token by max(|taps|) before the wide 15k-channel FP16 `fc` conv2d:
    // mathematically invariant because `fc` is bias-free linear followed immediately by `rmsNorm`,
    // and completely prevents FP16 accumulation overflow on deep/looped models like Nanbeige4.3-3B!
    const tinyTaps = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([6.2e-5]));
    const tapsMax = b.add(b.reduceMax(b.abs(tapsIn), { axes: [1], keepDimensions: true }), tinyTaps);
    const tapsSafe = b.div(tapsIn, tapsMax);
    const targetHidden = rmsNormF16(b, b.conv2d(tapsSafe, wFc), 1, [1, hidden, 1, 1], hNormW, null, negHalfC16, null);

    const kNewList: MLOperand[] = [], vNewList: MLOperand[] = [];
    for (const blk of def.blocks) {
      const attn = blk.sublayers[0].operator as AttentionOperator;
      const kvRaw = b.conv2d(
        targetHidden,
        this._convWeight(b, 2 * kvCh, hidden, [attn.weights.k, attn.weights.v], { allowInt4: false }),
      );
      const [kRaw, vRaw] = b.split(kvRaw, 2, { axis: 1 });
      let k4 = b.transpose(b.reshape(kRaw, [1, nKvHeads, headDim, C]), { permutation: [0, 1, 3, 2] });
      if (attn.kNorm) {
        k4 = rmsNormF16(b, k4, 3, [1, 1, 1, headDim], this._readTensorF16(attn.kNorm.weight), null, negHalfC16, null);
      }
      const kRot = this._applyRope(b, k4, nKvHeads, C, headDim, attn.rotary.rotPairs, attn.rotary.layout, cosIn, sinIn);
      kNewList.push(b.transpose(kRot, { permutation: [0, 1, 3, 2] }));
      vNewList.push(b.transpose(b.reshape(vRaw, [1, nKvHeads, headDim, C]), { permutation: [0, 1, 3, 2] }));
    }

    const kNewAll = b.concat(kNewList, 0);
    const vNewAll = b.concat(vNewList, 0);
    const kNext = b.concat([b.slice(kPrev, [0, 0, 0, C], [nLayers, nKvHeads, headDim, S - C]), kNewAll], 3);
    const vNext = b.concat([b.slice(vPrev, [0, 0, C, 0], [nLayers, nKvHeads, S - C, headDim]), vNewAll], 2);
    return { kNext, vNext };
  }

  async _buildCtxIngestGraph() {
    const def = this.definition;
    const { hidden, nKvHeads, headDim } = def.dimensions;
    const nLayers = def.blocks.length;
    const C = def.blockSize;
    const S = this.maxCtxSeq;
    const inCh = def.taps.length * hidden;
    const b = new MLGraphBuilder(this.ctx);

    const negHalfC16 = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([-0.5]));
    const tapsIn = b.input('taps', { dataType: 'float16', shape: [1, inCh, 1, C] });
    const cosIn = b.input('cos', { dataType: 'float16', shape: [1, 1, C, headDim >> 1] });
    const sinIn = b.input('sin', { dataType: 'float16', shape: [1, 1, C, headDim >> 1] });
    const kPrev = b.input('kPrev', { dataType: 'float16', shape: [nLayers, nKvHeads, headDim, S] });
    const vPrev = b.input('vPrev', { dataType: 'float16', shape: [nLayers, nKvHeads, S, headDim] });

    const { kNext, vNext } = this._emitIngest(b, tapsIn, cosIn, sinIn, kPrev, vPrev, negHalfC16);
    this.ctxIngestGraph = await b.build({ kNext, vNext });
  }

  async _buildStepAndDraftGraph() {
    const def = this.definition;
    const { hidden, inter, nHeads, nKvHeads, headDim } = def.dimensions;
    const nLayers = def.blocks.length;
    const B = def.blockSize;
    const S = this.maxCtxSeq;
    const inCh = def.taps.length * hidden;
    const qCh = nHeads * headDim;
    const kvCh = nKvHeads * headDim;
    const gqa = nHeads / nKvHeads;
    const hasConv = !!def.convolutions;
    const convK = def.convolutions ? def.convolutions.kernel : 2;
    const convGroup = def.convolutions ? def.convolutions.group : 0;
    const G = hasConv ? Math.round(hidden / convGroup) : 0;
    const b = new MLGraphBuilder(this.ctx);

    const negHalfC16 = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([-0.5]));
    const scaleC = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([1.0 / Math.sqrt(headDim)]));
    const zeroCol = hasConv ? b.constant({ dataType: 'float16', shape: [1, hidden, 1, 1] }, new Float16Array(hidden)) : null;

    const tapsIn = b.input('taps', { dataType: 'float16', shape: [1, inCh, 1, B] });
    const cosC = b.input('cosC', { dataType: 'float16', shape: [1, 1, B, headDim >> 1] });
    const sinC = b.input('sinC', { dataType: 'float16', shape: [1, 1, B, headDim >> 1] });
    const kPrev = b.input('kPrev', { dataType: 'float16', shape: [nLayers, nKvHeads, headDim, S] });
    const vPrev = b.input('vPrev', { dataType: 'float16', shape: [nLayers, nKvHeads, S, headDim] });

    const xIn = b.input('x', { dataType: 'float16', shape: [1, hidden, 1, B] });
    const maskBidir = this.hasBidirLayer ? b.input('maskBidir', { dataType: 'float16', shape: [1, 1, B, S + B] }) : null;
    const maskCausal = this.hasCausalLayer ? b.input('maskCausal', { dataType: 'float16', shape: [1, 1, B, S + B] }) : null;
    const cosQ = b.input('cosQ', { dataType: 'float16', shape: [1, 1, B, headDim >> 1] });
    const sinQ = b.input('sinQ', { dataType: 'float16', shape: [1, 1, B, headDim >> 1] });

    const { kNext, vNext } = this._emitIngest(b, tapsIn, cosC, sinC, kPrev, vPrev, negHalfC16);
    const kIns = nLayers > 1 ? b.split(kNext, nLayers, { axis: 0 }) : [kNext];
    const vIns = nLayers > 1 ? b.split(vNext, nLayers, { axis: 0 }) : [vNext];

    const conv = (
      x: MLOperand,
      outC: number,
      inC: number,
      names: string | string[],
      opts?: { allowInt4?: boolean; weightScale?: number },
    ): MLOperand => b.conv2d(x, this._convWeight(b, outC, inC, names, opts));

    // Exact power-of-2 residual stream scaling (1/64) for wide BF16-trained drafters
    // (e.g. Nanbeige4.3-3B-Dflash2 where dynamic-conv residuals exceed FP16's 65,504 ceiling).
    // Every sublayer begins with scale-invariant RMSNorm and ends with outputNorm, so scaling
    // xIn, o_proj, and down_proj by 1/64 is mathematically exact and keeps 100% FP16 on ANE.
    const resScale = hasConv && hidden >= 3072 ? (1.0 / 64.0) : 1.0;
    let h = resScale === 1.0
      ? xIn
      : b.mul(xIn, b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([resScale])));
    for (let l = 0; l < nLayers; l++) {
      const blk = def.blocks[l];
      const attnSub = blk.sublayers[0];
      const ffnSub = blk.sublayers[1];
      const attn = attnSub.operator as AttentionOperator;
      const ffn = ffnSub.operator as DenseFfnOperator;
      const isCausal = def.blockAttention[l] === BlockAttention.Causal;

      const xn = rmsNormF16(b, h, 1, [1, hidden, 1, 1], this._readTensorF16(attnSub.norm.weight), null, negHalfC16, null);
      const attnConv = hasConv && def.convolutions
        ? this._prepDynamicConv(b, xn, def.convolutions.layers[l].attention, B, hidden, G, convGroup, convK, zeroCol!)
        : null;
      const attnInput = attnConv ? attnConv.xConv : xn;

      const qkv = conv(attnInput, qCh + 2 * kvCh, hidden, [attn.weights.q, attn.weights.k, attn.weights.v], { allowInt4: false });
      const [qRaw, kRaw, vRaw] = b.split(qkv, [qCh, kvCh, kvCh], { axis: 1 });

      let q4 = b.transpose(b.reshape(qRaw, [1, nHeads, headDim, B]), { permutation: [0, 1, 3, 2] });
      if (attn.qNorm) {
        q4 = rmsNormF16(b, q4, 3, [1, 1, 1, headDim], this._readTensorF16(attn.qNorm.weight), null, negHalfC16, null);
      }
      const qRot = this._applyRope(b, q4, nHeads, B, headDim, attn.rotary.rotPairs, attn.rotary.layout, cosQ, sinQ);

      let k4 = b.transpose(b.reshape(kRaw, [1, nKvHeads, headDim, B]), { permutation: [0, 1, 3, 2] });
      if (attn.kNorm) {
        k4 = rmsNormF16(b, k4, 3, [1, 1, 1, headDim], this._readTensorF16(attn.kNorm.weight), null, negHalfC16, null);
      }
      const kRot = this._applyRope(b, k4, nKvHeads, B, headDim, attn.rotary.rotPairs, attn.rotary.layout, cosQ, sinQ);
      const kNoiseT = b.transpose(kRot, { permutation: [0, 1, 3, 2] });
      const vNoise = b.transpose(b.reshape(vRaw, [1, nKvHeads, headDim, B]), { permutation: [0, 1, 3, 2] });

      const kFull = b.concat([kIns[l], kNoiseT], 3);
      const vFull = b.concat([vIns[l], vNoise], 2);

      const q3 = b.reshape(qRot, [nKvHeads, gqa * B, headDim]);
      const k3 = b.reshape(kFull, [nKvHeads, headDim, S + B]);
      const v3 = b.reshape(vFull, [nKvHeads, S + B, headDim]);
      const sc4 = b.reshape(b.mul(b.matmul(q3, k3), scaleC), [nKvHeads, gqa, B, S + B]);
      const probs = b.softmax(b.add(sc4, (isCausal ? maskCausal : maskBidir)!), 3);
      const ao = b.reshape(b.matmul(b.reshape(probs, [nKvHeads, gqa * B, S + B]), v3), [1, nHeads, B, headDim]);

      const aoFlat = b.reshape(b.transpose(ao, { permutation: [0, 1, 3, 2] }), [1, qCh, 1, B]);
      const attnProj = conv(aoFlat, hidden, qCh, attn.weights.output, { allowInt4: false, weightScale: resScale });
      h = attnConv ? attnConv.applyResidual(h, attnProj) : b.add(h, attnProj);

      const fn = rmsNormF16(b, h, 1, [1, hidden, 1, 1], this._readTensorF16(ffnSub.norm.weight), null, negHalfC16, null);
      const mlpConv = hasConv && def.convolutions
        ? this._prepDynamicConv(b, fn, def.convolutions.layers[l].feedForward, B, hidden, G, convGroup, convK, zeroCol!)
        : null;
      const ffnInput = mlpConv ? mlpConv.xConv : fn;

      // Apple Neural Engine caps conv2d output channels at 16,384: fuse gate+up when
      // 2*inter <= 16384 (e.g. LFM3), and emit separate gate/up conv2ds for wider MLPs (e.g. Nanbeige 21,504).
      let g: MLOperand, u: MLOperand;
      if (2 * inter <= 16384) {
        const gu = conv(ffnInput, 2 * inter, hidden, [ffn.weights.gate!, ffn.weights.up]);
        [g, u] = b.split(gu, 2, { axis: 1 });
      } else {
        g = conv(ffnInput, inter, hidden, ffn.weights.gate!);
        u = conv(ffnInput, inter, hidden, ffn.weights.up);
      }
      const act = b.mul(applyActivationWebNn(b, g, ffn.activation), u);
      const ffnProj = conv(act, hidden, inter, ffn.weights.down, { weightScale: resScale });
      h = mlpConv ? mlpConv.applyResidual(h, ffnProj) : b.add(h, ffnProj);
    }

    const hFinal = rmsNormF16(b, h, 1, [1, hidden, 1, 1], this._readTensorF16(def.outputNorm.weight), null, negHalfC16, null);
    const hDraftNchw = b.slice(hFinal, [0, 0, 0, 1], [1, hidden, 1, B - 1]);
    const hDraftRowMajor = b.transpose(b.reshape(hDraftNchw, [hidden, B - 1]), { permutation: [1, 0] });

    const outputs: Record<string, MLOperand> = { h: hDraftRowMajor, kNext, vNext };
    if (this.selector && def.method.selector) {
      const selDef = def.method.selector;
      const selNchw = b.conv2d(hDraftNchw, this._convWeight(b, selDef.rank, hidden, selDef.hidden));
      outputs.sel = b.transpose(b.reshape(selNchw, [selDef.rank, B - 1]), { permutation: [1, 0] });
    }

    const head = this.lmHead;
    for (let first = 0; head && first < head.outDim; first += HEAD_PART) {
      const width = Math.min(HEAD_PART, head.outDim - first);
      const scores = b.conv2d(hDraftNchw, buildConvWeight(b, headRowsF16(head, first, width), width, hidden, { quantize: 'int8' }));
      outputs[`logits${this.headParts.length}`] = b.transpose(b.reshape(scores, [width, B - 1]), { permutation: [1, 0] });
      this.headParts.push(width);
    }
    this.lmHead = null;

    this.stepGraph = await b.build(outputs);
  }

  async _allocTensors(): Promise<void> {
    const def = this.definition;
    const { hidden, nKvHeads, headDim } = def.dimensions;
    const nLayers = def.blocks.length;
    const B = def.blockSize;
    const S = this.maxCtxSeq;
    const inCh = def.taps.length * hidden;
    const { alloc: mk, state: ioState } = createPersistentTensorAllocator(this.ctx, { useIoSurface: this.useIoSurface });

    this.tTaps = await mk([1, inCh, 1, B]);
    this.tCosC = await mk([1, 1, B, headDim >> 1]);
    this.tSinC = await mk([1, 1, B, headDim >> 1]);
    for (const st of this._streams) {
      st.kPack = [await mk([nLayers, nKvHeads, headDim, S], false), await mk([nLayers, nKvHeads, headDim, S], false)];
      st.vPack = [await mk([nLayers, nKvHeads, S, headDim], false), await mk([nLayers, nKvHeads, S, headDim], false)];
    }
    this.usingIoSurface = ioState.usingIoSurface;

    this.tX = await mk([1, hidden, 1, B]);
    this.tMaskBidir = this.hasBidirLayer ? await mk([1, 1, B, S + B]) : null;
    this.tMaskCausal = this.hasCausalLayer ? await mk([1, 1, B, S + B]) : null;
    this.tCosQ = await mk([1, 1, B, headDim >> 1]);
    this.tSinQ = await mk([1, 1, B, headDim >> 1]);
    this.tHOut = await mk([B - 1, hidden]);
    this.tSelOut = this.selector && def.method.selector ? await mk([B - 1, def.method.selector.rank]) : null;

    this.tLogits = [];
    for (const width of this.headParts) this.tLogits.push(await mk([B - 1, width]));

    this._tapsNchw = new Float16Array(inCh * B);
    this._cosBuf = new Float16Array(B * (headDim >> 1));
    this._sinBuf = new Float16Array(B * (headDim >> 1));
    this._maskBidirBuf = this.hasBidirLayer ? new Float16Array(B * (S + B)) : null;
    this._maskCausalBuf = this.hasCausalLayer ? new Float16Array(B * (S + B)) : null;
  }

  reset(stream = 0): void {
    const st = this._streams[stream];
    st.ctxLen = 0;
    st.kvPing = 0;
    st.validMask.fill(0);
    if (stream === 0) this.ctxLen = 0;
  }

  _fillRope(startPos: number, count: number): void {
    const halfD = this.definition.dimensions.headDim >> 1;
    const B = this.definition.blockSize;
    for (let t = 0; t < B; t++) {
      const pos = startPos + Math.min(t, count - 1);
      const src = pos * halfD, dst = t * halfD;
      for (let j = 0; j < halfD; j++) {
        this._cosBuf[dst + j] = this.cosTable[src + j];
        this._sinBuf[dst + j] = this.sinTable[src + j];
      }
    }
  }

  _packTapsNchw(tapsRowMajor: Float16Array, offset: number, cnt: number): void {
    const { hidden } = this.definition.dimensions;
    const B = this.definition.blockSize;
    const inCh = this.definition.taps.length * hidden;
    const dst = this._tapsNchw;
    for (let t = 0; t < cnt; t++) {
      const srcOff = (offset + t) * inCh;
      let maxAbs = 0;
      for (let c = 0; c < inCh; c++) {
        const v = tapsRowMajor[srcOff + c];
        const a = v < 0 ? -v : v;
        if (a > maxAbs) maxAbs = a;
      }
      if (maxAbs > 16.0) {
        const scale = 8.0 / maxAbs;
        for (let c = 0; c < inCh; c++) dst[c * B + t] = tapsRowMajor[srcOff + c] * scale;
      } else {
        for (let c = 0; c < inCh; c++) dst[c * B + t] = tapsRowMajor[srcOff + c];
      }
    }
    if (cnt < B) {
      for (let c = 0; c < inCh; c++) {
        const base = c * B;
        for (let t = cnt; t < B; t++) dst[base + t] = 0;
      }
    }
  }

  async ingestContext(tapsRowMajor: Float16Array, nTokens: number, startPos: number, stream = 0): Promise<number> {
    const t0 = performance.now();
    const B = this.definition.blockSize;
    const S = this.maxCtxSeq;
    const st = this._streams[stream];

    for (let offset = 0; offset < nTokens; offset += B) {
      const cnt = Math.min(B, nTokens - offset);
      this._packTapsNchw(tapsRowMajor, offset, cnt);
      this._fillRope(startPos + offset, cnt);
      this.ctx.writeTensor(this.tTaps, this._tapsNchw);
      this.ctx.writeTensor(this.tCosC, this._cosBuf);
      this.ctx.writeTensor(this.tSinC, this._sinBuf);
      const srcIdx = st.kvPing, dstIdx = 1 - srcIdx;
      this.ctx.dispatch(
        this.ctxIngestGraph,
        { taps: this.tTaps, cos: this.tCosC, sin: this.tSinC, kPrev: st.kPack![srcIdx], vPrev: st.vPack![srcIdx] },
        { kNext: st.kPack![dstIdx], vNext: st.vPack![dstIdx] },
      );
      st.kvPing = dstIdx;

      st.validMask.copyWithin(0, B);
      const tail = S - B;
      for (let i = 0; i < B; i++) st.validMask[tail + i] = i < cnt ? 1 : 0;
      st.ctxLen = startPos + offset + cnt;
      if (stream === 0) this.ctxLen = st.ctxLen;
    }
    return performance.now() - t0;
  }

  async draftBlock(noiseEmbNchwF16: Float16Array, draftStartPos: number, stream = 0): Promise<DraftStepResult> {
    const { hidden } = this.definition.dimensions;
    const inCh = this.definition.taps.length * hidden;
    return this.stepAndDraft(new Float16Array(inCh), 0, this._streams[stream].ctxLen, noiseEmbNchwF16, draftStartPos, stream);
  }

  async stepAndDraft(
    tapsInput: Float16Array,
    nTapTokens: number,
    tapStartPos: number,
    noiseEmbNchwF16: Float16Array,
    draftStartPos: number,
    stream = 0,
    { prepackedNchw = false }: { prepackedNchw?: boolean } = {},
  ): Promise<DraftStepResult> {
    const t0 = performance.now();
    const B = this.definition.blockSize;
    const S = this.maxCtxSeq;
    const stride = S + B;
    const st = this._streams[stream];

    if (prepackedNchw) {
      this.ctx.writeTensor(this.tTaps, tapsInput);
    } else {
      this._packTapsNchw(tapsInput, 0, nTapTokens);
      this.ctx.writeTensor(this.tTaps, this._tapsNchw);
    }
    this._fillRope(tapStartPos, Math.max(1, nTapTokens));
    this.ctx.writeTensor(this.tCosC, this._cosBuf);
    this.ctx.writeTensor(this.tSinC, this._sinBuf);

    st.validMask.copyWithin(0, B);
    const tail = S - B;
    for (let i = 0; i < B; i++) st.validMask[tail + i] = i < nTapTokens ? 1 : 0;
    st.ctxLen = tapStartPos + nTapTokens;
    if (stream === 0) this.ctxLen = st.ctxLen;

    const vm = st.validMask;
    if (this.tMaskBidir && this._maskBidirBuf) {
      const m = this._maskBidirBuf;
      for (let q = 0; q < B; q++) {
        const row = q * stride;
        for (let k = 0; k < S; k++) m[row + k] = vm[k] ? 0.0 : -10000.0;
        for (let k = 0; k < B; k++) m[row + S + k] = 0.0;
      }
      this.ctx.writeTensor(this.tMaskBidir, m);
    }
    if (this.tMaskCausal && this._maskCausalBuf) {
      const m = this._maskCausalBuf;
      for (let q = 0; q < B; q++) {
        const row = q * stride;
        for (let k = 0; k < S; k++) m[row + k] = vm[k] ? 0.0 : -10000.0;
        for (let k = 0; k < B; k++) m[row + S + k] = k <= q ? 0.0 : -10000.0;
      }
      this.ctx.writeTensor(this.tMaskCausal, m);
    }

    this._fillRope(draftStartPos, B);
    this.ctx.writeTensor(this.tX, noiseEmbNchwF16);
    this.ctx.writeTensor(this.tCosQ, this._cosBuf);
    this.ctx.writeTensor(this.tSinQ, this._sinBuf);

    const srcIdx = st.kvPing, dstIdx = 1 - srcIdx;
    const inputs: Record<string, MLTensor> = {
      taps: this.tTaps, cosC: this.tCosC, sinC: this.tSinC,
      kPrev: st.kPack![srcIdx], vPrev: st.vPack![srcIdx],
      x: this.tX, cosQ: this.tCosQ, sinQ: this.tSinQ,
    };
    if (this.tMaskBidir) inputs.maskBidir = this.tMaskBidir;
    if (this.tMaskCausal) inputs.maskCausal = this.tMaskCausal;

    const outs: Record<string, MLTensor> = { h: this.tHOut, kNext: st.kPack![dstIdx], vNext: st.vPack![dstIdx] };
    if (this.tSelOut) outs.sel = this.tSelOut;
    this.tLogits.forEach((tensor, n) => { outs[`logits${n}`] = tensor; });

    this.ctx.dispatch(this.stepGraph, inputs, outs);
    st.kvPing = dstIdx;

    const read = async (tensor: MLTensor) => new Float16Array(await this.ctx.readTensor(tensor));
    const [hiddenF16, selectorProjF16, ...logits] = await Promise.all([read(this.tHOut), this.tSelOut && read(this.tSelOut), ...this.tLogits.map(read)]);
    const top = logits.length ? topKOfParts(logits as Float16Array[], B - 1, this.selector?.topK ?? 1) : null;
    return { hiddenF16: hiddenF16!, selectorProjF16, top, ms: performance.now() - t0 };
  }
}
