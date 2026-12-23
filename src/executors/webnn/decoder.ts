// Tsunami Generic WebNN (Apple Neural Engine / Core ML) Decoder Executor.
//
// Interprets ANY Magnitude-aligned `Decoder` contract (`families/contracts.js`)
// 100% on WebNN Core ML with zero WebGPU dependency and zero model hardcoding:
//   - Walks `decoderDef.blocks` -> `sublayers` -> `OperatorKind.{Attention, ShortConv, DenseFfn}`
//   - Supports ANY embedding & linear quant (Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16),
//     tied OR untied LM head, NEOX OR Interleaved full/partial RoPE (+ scaling), optional QKV/O/FFN
//     biases, Silu/GeluTanh/Relu2, embedding scale, exit softcap, and on-ANE argMax.

import { readF32Tensor, repackAnyToQ8SplitSOA, repackQ4ToWebNnInt4, type GgufArtifact } from '../../core/gguf.ts';
import type { TokenizerLike } from '../../core/magnitude-wasm.ts';
import {
  AttentionGateKind,
  OperatorKind,
  OutputFormKind,
  RotaryLayout,
  validateDecoder,
  type DecoderContract,
  type RopeScalingSpec,
} from '../../families/contracts.ts';
import {
  applyActivationWebNn,
  buildRopeCosSinTables,
  f32ToF16Array,
  rmsNormF16,
  ropeInterleaved4d,
  ropeNeox4d,
} from './ops.ts';

export interface WebNnDecoderOptions {
  maxSeq?: number;
  chunkLayers?: number;
}

interface CompiledWebNnChunk {
  graph: MLGraph;
  chunkConv: number;
  chunkAttn: number;
  hasFull: boolean;
  hasSwa: boolean;
  convW: number;
}

interface WebNnChunkState {
  conv: [MLTensor, MLTensor] | null;
  k: [MLTensor, MLTensor] | null;
  v: [MLTensor, MLTensor] | null;
}

export class WebNnDecoderExecutor {
  readonly backend = 'webnn' as const;
  readonly ctx: MLContext;
  gguf: GgufArtifact | null;
  readonly definition: DecoderContract;
  readonly maxSeq: number;
  readonly chunkLayers: number;
  pos: number;
  private _ping: number;
  slidingWindow: number;
  fullRotPairs: number;
  swaRotPairs: number;
  cosFull: Float32Array;
  sinFull: Float32Array;
  cosSwa: Float32Array;
  sinSwa: Float32Array;
  embQsCpu!: Int8Array;
  embScalesCpu!: Float16Array;
  lmQsCpu!: Int8Array;
  lmScalesCpu!: Float16Array;
  chunks: CompiledWebNnChunk[] = [];
  chunkStates: WebNnChunkState[] = [];
  lmHeadGraph!: MLGraph;
  buildMs = 0;

  private tX!: MLTensor;
  private tMid!: MLTensor;
  private tHOut!: MLTensor;
  private tNextTok!: MLTensor;
  private tMaskFull!: MLTensor;
  private tMaskSwa!: MLTensor;
  private tCosFull!: MLTensor;
  private tSinFull!: MLTensor;
  private tCosSwa!: MLTensor;
  private tSinSwa!: MLTensor;
  private _embBuf!: Float16Array;
  private _maskFullBuf!: Float16Array;
  private _maskSwaBuf!: Float16Array;
  private _cosFullBuf!: Float16Array;
  private _sinFullBuf!: Float16Array;
  private _cosSwaBuf!: Float16Array;
  private _sinSwaBuf!: Float16Array;

  constructor(
    mlContext: MLContext,
    gguf: GgufArtifact,
    decoderDef: DecoderContract,
    { maxSeq = 256, chunkLayers = 12 }: WebNnDecoderOptions = {},
  ) {
    this.ctx = mlContext;
    this.gguf = gguf;
    this.definition = validateDecoder(decoderDef);
    this.maxSeq = maxSeq;
    this.chunkLayers = chunkLayers;
    this.pos = 0;
    this._ping = 0;

    const { headDim } = this.definition.dimensions;
    let fullTheta = 1e6, swaTheta = 1e4, fullPairs = headDim >> 1, swaPairs = headDim >> 1;
    let fullScaling: RopeScalingSpec | null = null;
    this.slidingWindow = 256;
    for (const blk of this.definition.blocks) {
      for (const sub of blk.sublayers) {
        if (sub.operator.kind !== OperatorKind.Attention) continue;
        if (sub.operator.window > 0) {
          swaTheta = sub.operator.rotary.theta;
          swaPairs = sub.operator.rotary.rotPairs;
          this.slidingWindow = sub.operator.window;
        } else {
          fullTheta = sub.operator.rotary.theta;
          fullPairs = sub.operator.rotary.rotPairs;
          fullScaling = sub.operator.rotary.scaling || null;
        }
      }
    }
    this.fullRotPairs = fullPairs;
    this.swaRotPairs = swaPairs;

    const maxPos = maxSeq + 32;
    const fullTbl = buildRopeCosSinTables(headDim, fullPairs, fullTheta, maxPos, fullScaling);
    const swaTbl = buildRopeCosSinTables(headDim, swaPairs, swaTheta, maxPos, null);
    this.cosFull = fullTbl.cos;
    this.sinFull = fullTbl.sin;
    this.cosSwa = swaTbl.cos;
    this.sinSwa = swaTbl.sin;
  }

  async init(onProgress: ((msg: string) => void) | null = null): Promise<this> {
    const t0 = performance.now();
    const gguf = this.gguf!;
    const embQ8 = repackAnyToQ8SplitSOA(gguf, this.definition.entry.embedding);
    this.embQsCpu = embQ8.qsI8;
    this.embScalesCpu = new Float16Array(embQ8.scales.buffer);

    const lmQ8 = this.definition.exit.tiedEmbedding
      ? embQ8
      : repackAnyToQ8SplitSOA(gguf, this.definition.exit.projection);
    this.lmQsCpu = lmQ8.qsI8;
    this.lmScalesCpu = new Float16Array(lmQ8.scales.buffer);

    if (onProgress) onProgress(`Compiling ${this.definition.blocks.length}-layer decoder on Apple Neural Engine...`);
    await this._buildBackboneGraphs();

    if (onProgress) onProgress('Compiling INT8 LM head on Apple Neural Engine...');
    await this._buildLmHeadGraph();

    await this._allocTensors();
    this.gguf = null;

    await this.stepToken(1);
    this.reset();
    this.buildMs = performance.now() - t0;
    return this;
  }

  _f16Arr(f32Arr: Float32Array): Float16Array {
    return f32ToF16Array(f32Arr);
  }

  _q4ConvWeight(b: MLGraphBuilder, names: string | string[]): MLOperand {
    const gguf = this.gguf!;
    const parts = (Array.isArray(names) ? names : [names]).map((n) => repackQ4ToWebNnInt4(gguf, n));
    const inDim = parts[0].inDim, bpr = parts[0].blocksPerRow;
    let outDim = 0;
    for (const p of parts) outDim += p.outDim;
    let packed: Uint8Array, scales: Float16Array;
    if (parts.length === 1) {
      packed = parts[0].packed; scales = parts[0].scales;
    } else {
      packed = new Uint8Array((outDim * inDim) / 2);
      scales = new Float16Array(outDim * bpr);
      let op = 0, os = 0;
      for (const p of parts) { packed.set(p.packed, op); op += p.packed.length; scales.set(p.scales, os); os += p.scales.length; }
    }
    const zps = new Uint8Array(Math.ceil((outDim * bpr) / 2));
    return b.dequantizeLinear(
      b.constant({ dataType: 'int4', shape: [outDim, inDim, 1, 1] }, packed),
      b.constant({ dataType: 'float16', shape: [outDim, bpr, 1, 1] }, scales),
      b.constant({ dataType: 'int4', shape: [outDim, bpr, 1, 1] }, zps),
    );
  }

  _addBiasNchw(b: MLGraphBuilder, x: MLOperand, biasF32: Float32Array | null): MLOperand {
    if (!biasF32) return x;
    const c = b.constant({ dataType: 'float16', shape: [1, biasF32.length, 1, 1] }, this._f16Arr(biasF32));
    return b.add(x, c);
  }

  async _buildBackboneGraphs(): Promise<void> {
    const gguf = this.gguf!;
    const def = this.definition;
    const { hidden, maxKvHeads: nKvHeads, headDim } = def.dimensions;
    const nLayers = def.blocks.length;
    const S = this.maxSeq;

    this.chunks = [];
    for (let startL = 0; startL < nLayers; startL += this.chunkLayers) {
      const endL = Math.min(nLayers, startL + this.chunkLayers);
      const isLastChunk = endL === nLayers;
      let chunkConv = 0, chunkAttn = 0, hasFull = false, hasSwa = false, convW = 7;
      for (let l = startL; l < endL; l++) {
        for (const sub of def.blocks[l].sublayers) {
          if (sub.operator.kind === OperatorKind.Attention) {
            chunkAttn++;
            if (sub.operator.window > 0) hasSwa = true; else hasFull = true;
          } else if (sub.operator.kind === OperatorKind.ShortConv) {
            chunkConv++;
            convW = sub.operator.kernelWidth;
          }
        }
      }

      const b = new MLGraphBuilder(this.ctx);
      const negHalfC16 = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([-0.5]));

      const xIn = b.input('x', { dataType: 'float16', shape: [1, hidden, 1, 1] });
      const convPrev = chunkConv > 0 ? b.input('convPrev', { dataType: 'float16', shape: [chunkConv, hidden, 1, convW - 1] }) : null;
      const kPrev = chunkAttn > 0 ? b.input('kPrev', { dataType: 'float16', shape: [chunkAttn, nKvHeads, headDim, S] }) : null;
      const vPrev = chunkAttn > 0 ? b.input('vPrev', { dataType: 'float16', shape: [chunkAttn, nKvHeads, S, headDim] }) : null;
      const maskFull = hasFull ? b.input('maskFull', { dataType: 'float16', shape: [1, 1, 1, S + 1] }) : null;
      const maskSwa = hasSwa ? b.input('maskSwa', { dataType: 'float16', shape: [1, 1, 1, S + 1] }) : null;
      const cosFull = hasFull ? b.input('cosFull', { dataType: 'float16', shape: [1, 1, 1, this.fullRotPairs] }) : null;
      const sinFull = hasFull ? b.input('sinFull', { dataType: 'float16', shape: [1, 1, 1, this.fullRotPairs] }) : null;
      const cosSwa = hasSwa ? b.input('cosSwa', { dataType: 'float16', shape: [1, 1, 1, this.swaRotPairs] }) : null;
      const sinSwa = hasSwa ? b.input('sinSwa', { dataType: 'float16', shape: [1, 1, 1, this.swaRotPairs] }) : null;

      const convIns = chunkConv > 1 ? b.split(convPrev!, chunkConv, { axis: 0 }) : (convPrev ? [convPrev] : []);
      const kIns = chunkAttn > 1 ? b.split(kPrev!, chunkAttn, { axis: 0 }) : (kPrev ? [kPrev] : []);
      const vIns = chunkAttn > 1 ? b.split(vPrev!, chunkAttn, { axis: 0 }) : (vPrev ? [vPrev] : []);
      const convOuts: MLOperand[] = [], kOuts: MLOperand[] = [], vOuts: MLOperand[] = [];

      let ci = 0, ai = 0;
      let h = xIn;
      for (let l = startL; l < endL; l++) {
        for (const sub of def.blocks[l].sublayers) {
          const xn = rmsNormF16(b, h, 1, [1, hidden, 1, 1], this._f16Arr(readF32Tensor(gguf, sub.norm.weight)), null, negHalfC16, null);
          const op = sub.operator;
          let branch: MLOperand | null = null;

          if (op.kind === OperatorKind.Attention) {
            const lH = op.heads, lKv = op.kvHeads, lD = op.headDim;
            const qCh = lH * lD, kvCh = lKv * lD, gqa = lH / lKv;
            const isSwa = op.window > 0;
            const hasGate = op.gate === AttentionGateKind.PerHeadSigmoid && !!op.weights.gate;
            const wNames = [op.weights.q, op.weights.k, op.weights.v];
            const splitSizes = [qCh, kvCh, kvCh];
            if (hasGate && op.weights.gate) { wNames.push(op.weights.gate); splitSizes.push(lH); }
            let qkvOut = b.conv2d(xn, this._q4ConvWeight(b, wNames));
            if (op.bias && (op.bias.q || op.bias.k || op.bias.v)) {
              const totalCh = splitSizes.reduce((a, c) => a + c, 0);
              const qkvBias = new Float32Array(totalCh);
              if (op.bias.q) qkvBias.set(readF32Tensor(gguf, op.bias.q), 0);
              if (op.bias.k) qkvBias.set(readF32Tensor(gguf, op.bias.k), qCh);
              if (op.bias.v) qkvBias.set(readF32Tensor(gguf, op.bias.v), qCh + kvCh);
              qkvOut = this._addBiasNchw(b, qkvOut, qkvBias);
            }
            const qkvParts = b.split(qkvOut, splitSizes, { axis: 1 });
            const [qRaw, kRaw, vRaw] = qkvParts;

            const isInterleaved = op.rotary.layout === RotaryLayout.Interleaved;
            const cIn = (isSwa ? cosSwa : cosFull)!;
            const sIn = (isSwa ? sinSwa : sinFull)!;

            let q4 = b.reshape(qRaw, [1, lH, 1, lD]);
            if (op.qNorm) q4 = rmsNormF16(b, q4, 3, [1, 1, 1, lD], this._f16Arr(readF32Tensor(gguf, op.qNorm.weight)), null, negHalfC16, null);
            const qRot = isInterleaved
              ? ropeInterleaved4d(b, q4, lH, 1, lD, cIn, sIn, op.rotary.rotPairs)
              : ropeNeox4d(b, q4, op.rotary.rotPairs, cIn, sIn);

            let k4 = b.reshape(kRaw, [1, lKv, 1, lD]);
            if (op.kNorm) k4 = rmsNormF16(b, k4, 3, [1, 1, 1, lD], this._f16Arr(readF32Tensor(gguf, op.kNorm.weight)), null, negHalfC16, null);
            const kRot = isInterleaved
              ? ropeInterleaved4d(b, k4, lKv, 1, lD, cIn, sIn, op.rotary.rotPairs)
              : ropeNeox4d(b, k4, op.rotary.rotPairs, cIn, sIn);

            const kFull = b.concat([kIns[ai], b.reshape(kRot, [1, lKv, lD, 1])], 3);
            const vFull = b.concat([vIns[ai], b.reshape(vRaw, [1, lKv, 1, lD])], 2);
            kOuts.push(b.slice(kFull, [0, 0, 0, 1], [1, lKv, lD, S]));
            vOuts.push(b.slice(vFull, [0, 0, 1, 0], [1, lKv, S, lD]));

            const scaleC = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([op.scale || (1.0 / Math.sqrt(lD))]));
            let sc4 = b.reshape(
              b.mul(b.matmul(b.reshape(qRot, [lKv, gqa, lD]), b.reshape(kFull, [lKv, lD, S + 1])), scaleC),
              [lKv, gqa, 1, S + 1],
            );
            if ((op.softcap ?? 0) > 0) {
              const sc = op.softcap!;
              const cap = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([sc]));
              const invCap = b.constant({ dataType: 'float16', shape: [1] }, new Float16Array([1.0 / sc]));
              sc4 = b.mul(cap, b.tanh(b.mul(sc4, invCap)));
            }
            const probs = b.softmax(b.add(sc4, (isSwa ? maskSwa : maskFull)!), 3);
            let ao4 = b.reshape(b.matmul(b.reshape(probs, [lKv, gqa, S + 1]), b.reshape(vFull, [lKv, S + 1, lD])), [1, lH, 1, lD]);
            if (hasGate) ao4 = b.mul(ao4, b.sigmoid(b.reshape(qkvParts[3], [1, lH, 1, 1])));
            branch = b.conv2d(b.reshape(ao4, [1, qCh, 1, 1]), this._q4ConvWeight(b, op.weights.output));
            if (op.bias?.output) branch = this._addBiasNchw(b, branch, readF32Tensor(gguf, op.bias.output));
            ai++;
          } else if (op.kind === OperatorKind.ShortConv) {
            const [bPart, cPart, xPart] = b.split(b.conv2d(xn, this._q4ConvWeight(b, op.weights.inProj)), 3, { axis: 1 });
            const win = b.concat([convIns[ci], b.mul(bPart, xPart)], 3);
            convOuts.push(b.slice(win, [0, 0, 0, 1], [1, hidden, 1, op.kernelWidth - 1]));
            const cw = b.constant({ dataType: 'float16', shape: [hidden, 1, 1, op.kernelWidth] }, this._f16Arr(readF32Tensor(gguf, op.weights.conv)));
            branch = b.conv2d(b.mul(cPart, b.conv2d(win, cw, { groups: hidden })), this._q4ConvWeight(b, op.weights.outProj));
            ci++;
          } else if (op.kind === OperatorKind.DenseFfn) {
            if (op.gated !== false && op.weights.gate) {
              const [g, u] = b.split(b.conv2d(xn, this._q4ConvWeight(b, [op.weights.gate, op.weights.up])), 2, { axis: 1 });
              branch = b.conv2d(b.mul(applyActivationWebNn(b, g, op.activation), u), this._q4ConvWeight(b, op.weights.down));
            } else {
              const u = b.conv2d(xn, this._q4ConvWeight(b, op.weights.up));
              branch = b.conv2d(applyActivationWebNn(b, u, op.activation), this._q4ConvWeight(b, op.weights.down));
            }
            if (op.bias?.down) branch = this._addBiasNchw(b, branch, readF32Tensor(gguf, op.bias.down));
          }

          if (!branch) throw new Error(`Unsupported WebNN Decoder operator: ${op.kind}`);
          h = sub.output.kind === OutputFormKind.PostNormAddResidual && sub.output.norm
            ? b.add(h, rmsNormF16(b, branch, 1, [1, hidden, 1, 1], this._f16Arr(readF32Tensor(gguf, sub.output.norm.weight)), null, negHalfC16, null))
            : b.add(h, branch);
        }
      }

      const hOut = isLastChunk
        ? rmsNormF16(b, h, 1, [1, hidden, 1, 1], this._f16Arr(readF32Tensor(gguf, def.exit.norm.weight)), null, negHalfC16, null)
        : h;
      const outs: Record<string, MLOperand> = { y: hOut };
      if (chunkConv > 0) outs.convNext = chunkConv > 1 ? b.concat(convOuts, 0) : convOuts[0];
      if (chunkAttn > 0) {
        outs.kNext = chunkAttn > 1 ? b.concat(kOuts, 0) : kOuts[0];
        outs.vNext = chunkAttn > 1 ? b.concat(vOuts, 0) : vOuts[0];
      }
      this.chunks.push({ graph: await b.build(outs), chunkConv, chunkAttn, hasFull, hasSwa, convW });
    }
  }

  async _buildLmHeadGraph(): Promise<void> {
    const { hidden, vocab } = this.definition.dimensions;
    const chunkV = 16000, nChunks = Math.ceil(vocab / chunkV);
    const b = new MLGraphBuilder(this.ctx);
    const hIn = b.input('h', { dataType: 'float16', shape: [1, hidden, 1, 1] });
    const qs = this.lmQsCpu, sc = this.lmScalesCpu, bpr = hidden >>> 5;
    const logitParts: MLOperand[] = [];
    for (let ci = 0; ci < nChunks; ci++) {
      const r0 = ci * chunkV, rows = Math.min(chunkV, vocab - r0);
      const q = new Int8Array(rows * hidden), s = new Float16Array(rows), z = new Int8Array(rows);
      for (let r = 0; r < rows; r++) {
        const gid = r0 + r, sBase = gid * bpr;
        let maxAbs = 0;
        for (let blk = 0; blk < bpr; blk++) { const d = Math.abs(sc[sBase + blk]) * 127.0; if (d > maxAbs) maxAbs = d; }
        const scale = maxAbs > 0 ? maxAbs / 127.0 : 1.0, inv = maxAbs > 0 ? 127.0 / maxAbs : 0.0;
        s[r] = scale;
        const qSrc = gid * hidden, qDst = r * hidden;
        for (let blk = 0; blk < bpr; blk++) {
          const d = sc[sBase + blk], c0 = blk << 5;
          for (let k = 0; k < 32; k++) q[qDst + c0 + k] = Math.max(-127, Math.min(127, Math.round(qs[qSrc + c0 + k] * d * inv)));
        }
      }
      const w = b.dequantizeLinear(
        b.constant({ dataType: 'int8', shape: [rows, hidden, 1, 1] }, q),
        b.constant({ dataType: 'float16', shape: [rows, 1, 1, 1] }, s),
        b.constant({ dataType: 'int8', shape: [rows, 1, 1, 1] }, z),
      );
      logitParts.push(b.reshape(b.conv2d(hIn, w), [rows]));
    }
    const nextTok = b.argMax(b.concat(logitParts, 0), 0, { outputDataType: 'int32' });
    this.lmHeadGraph = await b.build({ nextTok });
  }

  async _allocTensors(): Promise<void> {
    const { hidden, maxKvHeads: nKvHeads, headDim } = this.definition.dimensions;
    const S = this.maxSeq;
    const mk = (shape: number[], rw = true, dt: MLOperandDataType = 'float16') =>
      this.ctx.createTensor({ dataType: dt, shape, readable: rw, writable: rw });

    this.tX = await mk([1, hidden, 1, 1]);
    this.tMid = await mk([1, hidden, 1, 1], false);
    this.tHOut = await mk([1, hidden, 1, 1], false);
    this.tNextTok = await mk([], true, 'int32');
    this.tMaskFull = await mk([1, 1, 1, S + 1]);
    this.tMaskSwa = await mk([1, 1, 1, S + 1]);
    this.tCosFull = await mk([1, 1, 1, this.fullRotPairs]);
    this.tSinFull = await mk([1, 1, 1, this.fullRotPairs]);
    this.tCosSwa = await mk([1, 1, 1, this.swaRotPairs]);
    this.tSinSwa = await mk([1, 1, 1, this.swaRotPairs]);

    this.chunkStates = [];
    for (const ch of this.chunks) {
      this.chunkStates.push({
        conv: ch.chunkConv > 0 ? [await mk([ch.chunkConv, hidden, 1, ch.convW - 1], true), await mk([ch.chunkConv, hidden, 1, ch.convW - 1], true)] : null,
        k: ch.chunkAttn > 0 ? [await mk([ch.chunkAttn, nKvHeads, headDim, S], false), await mk([ch.chunkAttn, nKvHeads, headDim, S], false)] : null,
        v: ch.chunkAttn > 0 ? [await mk([ch.chunkAttn, nKvHeads, S, headDim], false), await mk([ch.chunkAttn, nKvHeads, S, headDim], false)] : null,
      });
    }

    this._embBuf = new Float16Array(hidden);
    this._maskFullBuf = new Float16Array(S + 1);
    this._maskSwaBuf = new Float16Array(S + 1);
    this._cosFullBuf = new Float16Array(this.fullRotPairs);
    this._sinFullBuf = new Float16Array(this.fullRotPairs);
    this._cosSwaBuf = new Float16Array(this.swaRotPairs);
    this._sinSwaBuf = new Float16Array(this.swaRotPairs);
  }

  reset(): void {
    this.pos = 0; this._ping = 0;
    const H = this.definition.dimensions.hidden;
    for (let i = 0; i < this.chunks.length; i++) {
      const conv = this.chunkStates[i].conv;
      if (conv) {
        const z = new Float16Array(this.chunks[i].chunkConv * H * (this.chunks[i].convW - 1));
        this.ctx.writeTensor(conv[0], z);
        this.ctx.writeTensor(conv[1], z);
      }
    }
  }

  _embedToken(tid: number): void {
    const H = this.definition.dimensions.hidden, bpr = H >>> 5;
    const scale = this.definition.entry.scale || 1.0;
    const qBase = tid * H, sBase = tid * bpr;
    for (let blk = 0; blk < bpr; blk++) {
      const d = this.embScalesCpu[sBase + blk] * scale, c0 = blk << 5;
      for (let k = 0; k < 32; k++) this._embBuf[c0 + k] = this.embQsCpu[qBase + c0 + k] * d;
    }
  }

  async stepToken(tokenId: number, { readOutput = true }: { readOutput?: boolean } = {}): Promise<{ nextToken: number; ms: number }> {
    const t0 = performance.now();
    const S = this.maxSeq, p = this.pos, win = this.slidingWindow;
    this._embedToken(tokenId);
    const startValid = S - Math.min(p, S), swaStart = Math.max(startValid, S - (win - 1));
    for (let k = 0; k < S; k++) {
      this._maskFullBuf[k] = k >= startValid ? 0.0 : -10000.0;
      this._maskSwaBuf[k] = k >= swaStart ? 0.0 : -10000.0;
    }
    this._maskFullBuf[S] = 0.0; this._maskSwaBuf[S] = 0.0;
    for (let j = 0; j < this.fullRotPairs; j++) { this._cosFullBuf[j] = this.cosFull[p * this.fullRotPairs + j]; this._sinFullBuf[j] = this.sinFull[p * this.fullRotPairs + j]; }
    for (let j = 0; j < this.swaRotPairs; j++) { this._cosSwaBuf[j] = this.cosSwa[p * this.swaRotPairs + j]; this._sinSwaBuf[j] = this.sinSwa[p * this.swaRotPairs + j]; }

    this.ctx.writeTensor(this.tX, this._embBuf);
    this.ctx.writeTensor(this.tMaskFull, this._maskFullBuf); this.ctx.writeTensor(this.tMaskSwa, this._maskSwaBuf);
    this.ctx.writeTensor(this.tCosFull, this._cosFullBuf); this.ctx.writeTensor(this.tSinFull, this._sinFullBuf);
    this.ctx.writeTensor(this.tCosSwa, this._cosSwaBuf); this.ctx.writeTensor(this.tSinSwa, this._sinSwaBuf);

    const src = this._ping, dst = 1 - src;
    for (let i = 0; i < this.chunks.length; i++) {
      const ch = this.chunks[i], st = this.chunkStates[i];
      const inp: Record<string, MLTensor> = { x: i === 0 ? this.tX : this.tMid };
      const out: Record<string, MLTensor> = { y: i === this.chunks.length - 1 ? this.tHOut : this.tMid };
      if (st.conv) { inp.convPrev = st.conv[src]; out.convNext = st.conv[dst]; }
      if (st.k && st.v) { inp.kPrev = st.k[src]; inp.vPrev = st.v[src]; out.kNext = st.k[dst]; out.vNext = st.v[dst]; }
      if (ch.hasFull) { inp.maskFull = this.tMaskFull; inp.cosFull = this.tCosFull; inp.sinFull = this.tSinFull; }
      if (ch.hasSwa) { inp.maskSwa = this.tMaskSwa; inp.cosSwa = this.tCosSwa; inp.sinSwa = this.tSinSwa; }
      this.ctx.dispatch(ch.graph, inp, out);
    }
    this._ping = dst; this.pos = p + 1;
    if (!readOutput) return { nextToken: 0, ms: performance.now() - t0 };
    this.ctx.dispatch(this.lmHeadGraph, { h: this.tHOut }, { nextTok: this.tNextTok });
    const nextToken = new Int32Array(await this.ctx.readTensor(this.tNextTok))[0];
    return { nextToken, ms: performance.now() - t0 };
  }

  async generate(
    promptIds: number[],
    tokenizer: TokenizerLike,
    { maxNewTokens = 128, onToken = null }: { maxNewTokens?: number; onToken?: ((ev: { token: number; text: string }) => void) | null } = {},
  ): Promise<{ tokens: number[]; text: string; prefillMs: number; decodeMs: number; tokPerSec: number; msPerTok: number }> {
    this.reset();
    const tPre0 = performance.now();
    let nextTok = 0;
    for (let i = 0; i < promptIds.length; i++) {
      const isLast = i === promptIds.length - 1;
      const r = await this.stepToken(promptIds[i], { readOutput: isLast });
      if (isLast) nextTok = r.nextToken;
    }
    const prefillMs = performance.now() - tPre0;
    const tokens = [nextTok];
    if (onToken) onToken({ token: nextTok, text: tokenizer.decode([nextTok]) });
    const tDec0 = performance.now();
    while (tokens.length < maxNewTokens && !tokenizer.eosIds.has(nextTok) && this.pos < this.maxSeq - 1) {
      const r = await this.stepToken(nextTok, { readOutput: true });
      nextTok = r.nextToken;
      tokens.push(nextTok);
      if (onToken) onToken({ token: nextTok, text: tokenizer.decode([nextTok]) });
    }
    const decodeMs = performance.now() - tDec0;
    const decToks = Math.max(1, tokens.length - 1);
    return { tokens, text: tokenizer.decode(tokens), prefillMs, decodeMs, tokPerSec: (decToks * 1000) / decodeMs, msPerTok: decodeMs / decToks };
  }
}
