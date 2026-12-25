// Streaming GGUF v2/v3 parser + universal Split-SOA GPU repackers (Q4_0, Q4_1, Q4_K, Q5_0, Q5_1,
// Q5_K, Q6_K, Q8_0, Q2_K, Q3_K, IQ4_NL, IQ4_XS, F16, BF16, F32) + Progressive Bit-Plane LM head
// + WebNN Core ML int4/f16 repackers.

export const GGML_TYPE = {
  F32: 0,
  F16: 1,
  Q4_0: 2,
  Q4_1: 3,
  Q5_0: 6,
  Q5_1: 7,
  Q8_0: 8,
  Q8_1: 9,
  Q2_K: 10,
  Q3_K: 11,
  Q4_K: 12,
  Q5_K: 13,
  Q6_K: 14,
  IQ4_NL: 20,
  IQ4_XS: 23,
  BF16: 30,
} as const;

export type GgmlTypeId = (typeof GGML_TYPE)[keyof typeof GGML_TYPE];
export type QuantFormat = 'q4_0' | 'q4_1' | 'q8_0';

export interface GgufTensorInfo {
  name: string;
  dims: number[];
  type: number;
  offset: number;
}

export interface GgufMetaArrayDesc {
  elemType: number;
  count: number;
  offset: number;
}

export interface GgufByteView {
  u8: Uint8Array;
  dv: DataView;
  buffer: ArrayBuffer;
  offset: number;
}

export interface GgufConfig {
  arch: string;
  nLayers: number;
  hidden: number;
  inter: number;
  interPerLayer: number[] | null;
  nHeads: number;
  nKvHeads: number;
  nKvHeadsPerLayer: number[] | null;
  slidingWindowPattern: boolean[] | number[] | number | null;
  slidingWindow: number;
  ropeThetaSwa: number;
  shortconvLCache: number;
  headDim: number;
  valueHeadDim: number;
  rmsEps: number;
  ropeTheta: number;
  bosId: number;
  eosId: number;
  vocabSize: number;
}

export interface GgufArtifact {
  version: number;
  meta: Record<string, unknown>;
  metaArrays: Map<string, GgufMetaArrayDesc>;
  config: GgufConfig;
  tensors: Map<string, GgufTensorInfo>;
  dataOffset: number;
  buffer: ArrayBuffer;
  u8: Uint8Array;
  dv: DataView;
  totalBytes?: number;
  chunks?: Uint8Array[];
  readMetaArray(key: string): string[] | Uint32Array | Int32Array | Float32Array | unknown[] | null;
  getBytes(absOff: number, byteLen: number): GgufByteView;
}

export interface LinearWeightRepack {
  type: QuantFormat;
  inDim: number;
  outDim: number;
  qs: Uint32Array;
  qsI8?: Int8Array | null;
  scales: Uint16Array;
  mins: Uint16Array | null;
}

export interface Q8SplitSoa extends LinearWeightRepack {
  type: 'q8_0';
  qsI8: Int8Array;
  mins: null;
}

export interface ProgressivePlanes {
  inDim: number;
  outDim: number;
  topQs: Uint32Array;
  lowQs: Uint32Array;
  scales: Uint16Array;
  radii: Float32Array;
}

export interface SafetensorInfo {
  name: string;
  dtype: string;
  shape: number[];
  start: number;
  end: number;
}

export interface SafetensorsArtifact {
  buffer: ArrayBuffer;
  tensors: Map<string, SafetensorInfo>;
  metadata: Record<string, unknown>;
}

export interface WebNnInt4Weight {
  inDim: number;
  outDim: number;
  blocksPerRow: number;
  packed: Uint8Array;
  scales: Float16Array;
}

export interface LoadGgufOptions {
  chunkSize?: number;
  onProgress?: ((loaded: number, total: number) => void) | null;
}

const KVALUES_IQ4NL = new Int8Array([
  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
]);

// Fast IEEE-754 float16 -> float32 lookup table (65536 entries, built once in ~1 ms)
const F16_TO_F32 = new Float32Array(65536);
(function initF16Table() {
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  for (let h = 0; h < 65536; h++) {
    const s = (h >> 15) & 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    if (e === 0) {
      if (f === 0) {
        u32[0] = s << 31;
      } else {
        let m = f;
        let exp = 127 - 14;
        while ((m & 0x400) === 0) {
          m <<= 1;
          exp--;
        }
        u32[0] = (s << 31) | (exp << 23) | ((m & 0x3ff) << 13);
      }
    } else if (e === 31) {
      u32[0] = (s << 31) | (0xff << 23) | (f << 13);
    } else {
      u32[0] = (s << 31) | ((e + 112) << 23) | (f << 13);
    }
    F16_TO_F32[h] = f32[0];
  }
})();

export function f16ToF32(bits: number): number {
  return F16_TO_F32[bits & 0xffff];
}

// Fast BF16 -> Float32 lookup table (65536 entries, built lazily)
let _bf16ToF32: Float32Array | null = null;
export function getBf16Table(): Float32Array {
  if (_bf16ToF32) return _bf16ToF32;
  const tbl = new Float32Array(65536);
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  for (let i = 0; i < 65536; i++) {
    u32[0] = i << 16;
    tbl[i] = f32[0];
  }
  _bf16ToF32 = tbl;
  return tbl;
}

// Fast float32 -> float16 bits converter
const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);
export function f32ToF16Bits(val: number): number {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 112;
  let frac = (x >>> 13) & 0x3ff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    frac = (frac | 0x400) >>> (1 - exp);
    return sign | frac;
  }
  if (exp >= 31) return sign | 0x7bff; // clamp to finite max f16
  return sign | (exp << 10) | frac;
}

const FIXED_VAL_SIZES: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

export function parseGguf(arrayBuffer: ArrayBuffer): GgufArtifact {
  const dv = new DataView(arrayBuffer);
  const u8 = new Uint8Array(arrayBuffer);
  const dec = new TextDecoder('utf-8');
  let off = 0;

  const magic = dec.decode(u8.subarray(0, 4));
  if (magic !== 'GGUF') throw new Error(`Invalid GGUF magic: ${magic}`);
  off = 4;

  const version = dv.getUint32(off, true); off += 4;
  const nTensors = Number(dv.getBigUint64(off, true)); off += 8;
  const nKv = Number(dv.getBigUint64(off, true)); off += 8;

  const readStr = (): string => {
    const len = Number(dv.getBigUint64(off, true)); off += 8;
    const s = dec.decode(u8.subarray(off, off + len));
    off += len;
    return s;
  };

  const skipVal = (vt: number): void => {
    if (FIXED_VAL_SIZES[vt]) { off += FIXED_VAL_SIZES[vt]; return; }
    if (vt === 8) { const len = Number(dv.getBigUint64(off, true)); off += 8 + len; return; }
    if (vt === 9) {
      const et = dv.getUint32(off, true); off += 4;
      const cnt = Number(dv.getBigUint64(off, true)); off += 8;
      if (FIXED_VAL_SIZES[et]) { off += FIXED_VAL_SIZES[et] * cnt; return; }
      for (let i = 0; i < cnt; i++) skipVal(et);
      return;
    }
    throw new Error(`Unknown GGUF value type ${vt}`);
  };

  const meta: Record<string, unknown> = {};
  const metaArrays = new Map<string, GgufMetaArrayDesc>();

  for (let i = 0; i < nKv; i++) {
    const key = readStr();
    const vt = dv.getUint32(off, true); off += 4;
    if (vt === 8) meta[key] = readStr();
    else if (vt === 0) { meta[key] = u8[off]; off += 1; }
    else if (vt === 1) { meta[key] = dv.getInt8(off); off += 1; }
    else if (vt === 2) { meta[key] = dv.getUint16(off, true); off += 2; }
    else if (vt === 3) { meta[key] = dv.getInt16(off, true); off += 2; }
    else if (vt === 4) { meta[key] = dv.getUint32(off, true); off += 4; }
    else if (vt === 5) { meta[key] = dv.getInt32(off, true); off += 4; }
    else if (vt === 6) { meta[key] = dv.getFloat32(off, true); off += 4; }
    else if (vt === 7) { meta[key] = u8[off] !== 0; off += 1; }
    else if (vt === 10) { meta[key] = Number(dv.getBigUint64(off, true)); off += 8; }
    else if (vt === 11) { meta[key] = Number(dv.getBigInt64(off, true)); off += 8; }
    else if (vt === 12) { meta[key] = dv.getFloat64(off, true); off += 8; }
    else if (vt === 9) {
      const et = dv.getUint32(off, true); off += 4;
      const cnt = Number(dv.getBigUint64(off, true)); off += 8;
      const dataStart = off;
      metaArrays.set(key, { elemType: et, count: cnt, offset: dataStart });
      // Eagerly decode per-layer / config arrays up to 2048 elements (supports >64-layer models!)
      if (cnt <= 2048 && (et === 0 || et === 1 || et === 2 || et === 3 || et === 4 || et === 5 || et === 6 || et === 7 || et === 10 || et === 11 || et === 12)) {
        const arr = new Array(cnt);
        for (let k = 0; k < cnt; k++) {
          if (et === 0) { arr[k] = u8[off]; off += 1; }
          else if (et === 1) { arr[k] = dv.getInt8(off); off += 1; }
          else if (et === 2) { arr[k] = dv.getUint16(off, true); off += 2; }
          else if (et === 3) { arr[k] = dv.getInt16(off, true); off += 2; }
          else if (et === 4) { arr[k] = dv.getUint32(off, true); off += 4; }
          else if (et === 5) { arr[k] = dv.getInt32(off, true); off += 4; }
          else if (et === 6) { arr[k] = dv.getFloat32(off, true); off += 4; }
          else if (et === 7) { arr[k] = u8[off] !== 0; off += 1; }
          else if (et === 10) { arr[k] = Number(dv.getBigUint64(off, true)); off += 8; }
          else if (et === 11) { arr[k] = Number(dv.getBigInt64(off, true)); off += 8; }
          else if (et === 12) { arr[k] = dv.getFloat64(off, true); off += 8; }
        }
        meta[key] = arr;
      } else if (FIXED_VAL_SIZES[et]) {
        off += FIXED_VAL_SIZES[et] * cnt;
      } else {
        for (let k = 0; k < cnt; k++) skipVal(et);
      }
    } else skipVal(vt);
  }

  const tensors = new Map<string, GgufTensorInfo>();
  for (let i = 0; i < nTensors; i++) {
    const name = readStr();
    const nd = dv.getUint32(off, true); off += 4;
    const dims: number[] = [];
    for (let d = 0; d < nd; d++) {
      dims.push(Number(dv.getBigUint64(off, true))); off += 8;
    }
    const type = dv.getUint32(off, true); off += 4;
    const relOff = Number(dv.getBigUint64(off, true)); off += 8;
    tensors.set(name, { name, dims, type, offset: relOff });
  }

  const alignment = Number(meta['general.alignment'] || 32);
  const dataOffset = Math.ceil(off / alignment) * alignment;

  const arch = String(meta['general.architecture'] || 'llama');
  const rawKv = meta[`${arch}.attention.head_count_kv`] as number | number[] | undefined;
  const rawInter = meta[`${arch}.feed_forward_length`] as number | number[] | undefined;
  const hidden = Number(meta[`${arch}.embedding_length`] || 0);
  const nHeads = Number(meta[`${arch}.attention.head_count`] || 0);
  const embTensor = tensors.get('token_embd.weight');
  // Note: key_length is the true headDim; never fall back to rope.dimension_count since partial-RoPE models have rope_dim < headDim!
  const headDim = Number(meta[`${arch}.attention.key_length`] || (hidden && nHeads ? Math.floor(hidden / nHeads) : 128));

  const config: GgufConfig = {
    arch,
    nLayers: Number(meta[`${arch}.block_count`] || 0),
    hidden,
    inter: Array.isArray(rawInter) ? Math.max(...rawInter) : Number(rawInter || 0),
    interPerLayer: Array.isArray(rawInter) ? rawInter : null,
    nHeads,
    nKvHeads: Array.isArray(rawKv) ? Math.max(...rawKv) : Number(rawKv || nHeads),
    nKvHeadsPerLayer: Array.isArray(rawKv) ? rawKv : null,
    slidingWindowPattern: (meta[`${arch}.attention.sliding_window_pattern`] as GgufConfig['slidingWindowPattern']) || null,
    slidingWindow: Number(meta[`${arch}.attention.sliding_window`] || 0),
    ropeThetaSwa: Number(meta[`${arch}.rope.freq_base_swa`] || meta[`${arch}.rope.local_freq_base`] || 10000.0),
    shortconvLCache: Number(meta[`${arch}.shortconv.l_cache`] || 0),
    headDim,
    valueHeadDim: Number(meta[`${arch}.attention.value_length`] || headDim),
    rmsEps: Number(meta[`${arch}.attention.layer_norm_rms_epsilon`] || 1e-5),
    ropeTheta: Number(meta[`${arch}.rope.freq_base`] || 10000.0),
    bosId: Number(meta['tokenizer.ggml.bos_token_id'] ?? 1),
    eosId: Number(meta['tokenizer.ggml.eos_token_id'] ?? 2),
    vocabSize: embTensor ? embTensor.dims[1] : Number(meta[`${arch}.vocab_size`] || 0),
  };

  function readMetaArray(key: string): string[] | Uint32Array | Int32Array | Float32Array | unknown[] | null {
    const desc = metaArrays.get(key);
    if (!desc) return null;
    if (meta[key] !== undefined) return meta[key] as unknown[];
    let p = desc.offset;
    const { elemType: et, count: cnt } = desc;
    if (et === 8) {
      const out: string[] = new Array(cnt);
      for (let i = 0; i < cnt; i++) {
        const len = Number(dv.getBigUint64(p, true)); p += 8;
        out[i] = dec.decode(u8.subarray(p, p + len));
        p += len;
      }
      return out;
    }
    if (et === 4) { const out = new Uint32Array(cnt); for (let i = 0; i < cnt; i++) { out[i] = dv.getUint32(p, true); p += 4; } return out; }
    if (et === 5) { const out = new Int32Array(cnt); for (let i = 0; i < cnt; i++) { out[i] = dv.getInt32(p, true); p += 4; } return out; }
    if (et === 6) { const out = new Float32Array(cnt); for (let i = 0; i < cnt; i++) { out[i] = dv.getFloat32(p, true); p += 4; } return out; }
    return null;
  }

  return {
    version, meta, metaArrays, config, tensors, dataOffset, buffer: arrayBuffer, u8, dv,
    readMetaArray,
    getBytes(absOff: number, byteLen: number): GgufByteView {
      return { u8: new Uint8Array(arrayBuffer, absOff, byteLen), dv: new DataView(arrayBuffer, absOff, byteLen), buffer: arrayBuffer, offset: absOff };
    },
  };
}

/**
 * Loads ANY GGUF file (even >2GB like Qwen3-4B / 8B) via HTTP Range chunks (<= 256MB each)
 * so Chrome V8 never hits the 2GiB single-ArrayBuffer limit!
 */
export async function loadGgufFromUrl(
  url: string,
  { chunkSize = 256 * 1024 * 1024, onProgress = null }: LoadGgufOptions = {},
): Promise<GgufArtifact> {
  const head = await fetch(url, { method: 'HEAD' });
  if (!head.ok) throw new Error(`HEAD ${url} failed: ${head.status}`);
  const totalBytes = Number(head.headers.get('content-length'));
  if (!totalBytes || totalBytes <= 1024 * 1024 * 1024) {
    const resp = await fetch(url);
    const buf = await resp.arrayBuffer();
    if (onProgress) onProgress(buf.byteLength, buf.byteLength);
    return parseGguf(buf);
  }

  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (let start = 0; start < totalBytes; start += chunkSize) {
    const end = Math.min(start + chunkSize - 1, totalBytes - 1);
    const resp = await fetch(url, { headers: { Range: `bytes=${start}-${end}` } });
    if (!resp.ok) throw new Error(`Range fetch ${start}-${end} failed: ${resp.status}`);
    const ab = await resp.arrayBuffer();
    chunks.push(new Uint8Array(ab));
    loaded += ab.byteLength;
    if (onProgress) onProgress(loaded, totalBytes);
  }

  const parsed = parseGguf(chunks[0].buffer as ArrayBuffer);

  function getBytes(absOff: number, byteLen: number): GgufByteView {
    const cIdx = Math.floor(absOff / chunkSize);
    const cOff = absOff - cIdx * chunkSize;
    if (cOff + byteLen <= chunks[cIdx].byteLength) {
      const c = chunks[cIdx];
      return {
        u8: new Uint8Array(c.buffer, c.byteOffset + cOff, byteLen),
        dv: new DataView(c.buffer, c.byteOffset + cOff, byteLen),
        buffer: c.buffer as ArrayBuffer,
        offset: c.byteOffset + cOff,
      };
    }
    const merged = new Uint8Array(byteLen);
    let dst = 0;
    let cur = absOff;
    while (dst < byteLen) {
      const ci = Math.floor(cur / chunkSize);
      const co = cur - ci * chunkSize;
      const take = Math.min(byteLen - dst, chunks[ci].byteLength - co);
      merged.set(chunks[ci].subarray(co, co + take), dst);
      dst += take;
      cur += take;
    }
    return { u8: merged, dv: new DataView(merged.buffer), buffer: merged.buffer, offset: 0 };
  }

  return { ...parsed, totalBytes, chunks, getBytes };
}

/**
 * Reads any 1D/small tensor (F32, F16, BF16, Q8_0) as Float32Array.
 */
export function readF32Tensor(gguf: GgufArtifact, name: string): Float32Array {
  const t = gguf.tensors.get(name);
  if (!t) throw new Error(`Missing tensor ${name}`);
  const count = t.dims.reduce((a, b) => a * b, 1);
  const start = gguf.dataOffset + t.offset;
  if (t.type === GGML_TYPE.F32) {
    const view = gguf.getBytes(start, count * 4);
    return new Float32Array(view.buffer.slice(view.offset, view.offset + count * 4));
  }
  if (t.type === GGML_TYPE.F16) {
    const view = gguf.getBytes(start, count * 2);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = F16_TO_F32[view.dv.getUint16(i * 2, true)];
    return out;
  }
  if (t.type === GGML_TYPE.BF16) {
    const view = gguf.getBytes(start, count * 2);
    const out = new Float32Array(count);
    const tbl = getBf16Table();
    for (let i = 0; i < count; i++) out[i] = tbl[view.dv.getUint16(i * 2, true)];
    return out;
  }
  if (t.type === GGML_TYPE.Q8_0) {
    const blocks = count >>> 5;
    const view = gguf.getBytes(start, blocks * 34);
    const out = new Float32Array(count);
    for (let b = 0; b < blocks; b++) {
      const sOff = b * 34;
      const d = F16_TO_F32[view.dv.getUint16(sOff, true)];
      for (let i = 0; i < 32; i++) {
        out[b * 32 + i] = ((view.u8[sOff + 2 + i] << 24) >> 24) * d;
      }
    }
    return out;
  }
  throw new Error(`readF32Tensor: unsupported type ${t.type} for ${name}`);
}

function getScaleMinK4(j: number, u8: Uint8Array, scOff: number): [number, number] {
  if (j < 4) {
    return [u8[scOff + j] & 63, u8[scOff + j + 4] & 63];
  }
  const d = (u8[scOff + j + 4] & 0x0f) | ((u8[scOff + j - 4] >> 6) << 4);
  const m = (u8[scOff + j + 4] >> 4) | ((u8[scOff + j] >> 6) << 4);
  return [d, m];
}

function packF32BlockToQ8(
  tmp: Float32Array,
  tmpOff: number,
  qsI8: Int8Array,
  elemDst: number,
  scales: Uint16Array,
  blkDst: number,
): void {
  let amax = 0;
  for (let i = 0; i < 32; i++) {
    const a = Math.abs(tmp[tmpOff + i]);
    if (a > amax) amax = a;
  }
  const sc = amax > 0 ? amax / 127.0 : 0;
  const inv = sc > 0 ? 1.0 / sc : 0;
  scales[blkDst] = f32ToF16Bits(sc);
  for (let i = 0; i < 32; i++) {
    qsI8[elemDst + i] = Math.max(-127, Math.min(127, Math.round(tmp[tmpOff + i] * inv)));
  }
}

/**
 * Repacks GGUF Q4_0 / Q4_1 / Q4_K into Split-SOA 16-byte-aligned layout:
 *   - Q4_0 -> { type: 'q4_0', qs, scales, mins: null }
 *   - Q4_1 -> { type: 'q4_1', qs, scales, mins }
 *   - Q4_K -> lossless 1:1 unpack of its 8x32 subblocks into { type: 'q4_1', qs, scales, mins }!
 */
export function repackQ4SplitSOA(gguf: GgufArtifact, name: string): LinearWeightRepack {
  const t = gguf.tensors.get(name);
  if (!t) throw new Error(`Missing tensor ${name}`);
  const inDim = t.dims[0];
  const outDim = t.dims.slice(1).reduce((a, b) => a * b, 1);
  const blocksPerRow = inDim >>> 5;
  const totalBlocks = outDim * blocksPerRow;
  const start = gguf.dataOffset + t.offset;

  if (t.type === GGML_TYPE.Q4_0) {
    const { u8, dv } = gguf.getBytes(start, totalBlocks * 18);
    const qs = new Uint32Array(totalBlocks * 4);
    const qsU8 = new Uint8Array(qs.buffer);
    const scales = new Uint16Array(totalBlocks);
    let src = 0;
    for (let b = 0; b < totalBlocks; b++) {
      scales[b] = dv.getUint16(src, true);
      qsU8.set(u8.subarray(src + 2, src + 18), b * 16);
      src += 18;
    }
    return { type: 'q4_0', inDim, outDim, qs, scales, mins: null };
  }

  if (t.type === GGML_TYPE.Q4_1) {
    const { u8, dv } = gguf.getBytes(start, totalBlocks * 20);
    const qs = new Uint32Array(totalBlocks * 4);
    const qsU8 = new Uint8Array(qs.buffer);
    const scales = new Uint16Array(totalBlocks);
    const mins = new Uint16Array(totalBlocks);
    let src = 0;
    for (let b = 0; b < totalBlocks; b++) {
      scales[b] = dv.getUint16(src, true);
      mins[b] = dv.getUint16(src + 2, true);
      qsU8.set(u8.subarray(src + 4, src + 20), b * 16);
      src += 20;
    }
    return { type: 'q4_1', inDim, outDim, qs, scales, mins };
  }

  if (t.type === GGML_TYPE.Q4_K) {
    // Lossless conversion: every 256-weight Q4_K superblock = 8 exact Q4_1 32-weight subblocks
    // where w = (d * sc) * q + (-(dmin * m)), preserving all 4-bit nibbles bit-for-bit!
    const kBlocksPerRow = inDim >>> 8;
    const totalKBlocks = outDim * kBlocksPerRow;
    const { u8, dv } = gguf.getBytes(start, totalKBlocks * 144);
    const qs = new Uint32Array(totalBlocks * 4);
    const qsU8 = new Uint8Array(qs.buffer);
    const scales = new Uint16Array(totalBlocks);
    const mins = new Uint16Array(totalBlocks);

    let src = 0;
    let dstBlk = 0;
    for (let kb = 0; kb < totalKBlocks; kb++) {
      const d = F16_TO_F32[dv.getUint16(src, true)];
      const dmin = F16_TO_F32[dv.getUint16(src + 2, true)];
      const scOff = src + 4;
      let qOff = src + 16;

      for (let j = 0; j < 8; j += 2) {
        const [sc1, m1] = getScaleMinK4(j, u8, scOff);
        const [sc2, m2] = getScaleMinK4(j + 1, u8, scOff);

        // Subblock j (32 weights from low nibbles of 32 bytes -> 16 bytes in Q4_1 lo=0..15/hi=16..31 order)
        scales[dstBlk] = f32ToF16Bits(d * sc1);
        mins[dstBlk] = f32ToF16Bits(-(dmin * m1));
        const d0 = dstBlk * 16;
        for (let l = 0; l < 16; l++) {
          qsU8[d0 + l] = (u8[qOff + l] & 0x0f) | ((u8[qOff + l + 16] & 0x0f) << 4);
        }
        dstBlk++;

        // Subblock j+1 (32 weights from high nibbles of the same 32 bytes)
        scales[dstBlk] = f32ToF16Bits(d * sc2);
        mins[dstBlk] = f32ToF16Bits(-(dmin * m2));
        const d1 = dstBlk * 16;
        for (let l = 0; l < 16; l++) {
          qsU8[d1 + l] = (u8[qOff + l] >> 4) | ((u8[qOff + l + 16] >> 4) << 4);
        }
        dstBlk++;

        qOff += 32;
      }
      src += 144;
    }
    return { type: 'q4_1', inDim, outDim, qs, scales, mins };
  }

  throw new Error(`repackQ4SplitSOA: unsupported type ${t.type} for ${name}`);
}

/**
 * Repacks Q6_K -> Q8_0 Split-SOA (`qs`, `scales`).
 */
export function repackQ6KToQ8SplitSOA(gguf: GgufArtifact, name: string): Q8SplitSoa {
  const t = gguf.tensors.get(name);
  if (!t || t.type !== GGML_TYPE.Q6_K) throw new Error(`Expected Q6_K for ${name}`);
  const inDim = t.dims[0];
  const outDim = t.dims.slice(1).reduce((a, b) => a * b, 1);
  const start = gguf.dataOffset + t.offset;
  const kBlocksPerRow = inDim >>> 8;
  const q8BlocksPerRow = inDim >>> 5;
  const totalQ8Blocks = outDim * q8BlocksPerRow;
  const { u8, dv } = gguf.getBytes(start, outDim * kBlocksPerRow * 210);

  const qsI8 = new Int8Array(outDim * inDim);
  const scales = new Uint16Array(totalQ8Blocks);
  const tmp256 = new Float32Array(256);

  let src = 0;
  for (let r = 0; r < outDim; r++) {
    const rowBase = r * inDim;
    const scaleRowBase = r * q8BlocksPerRow;
    for (let kb = 0; kb < kBlocksPerRow; kb++) {
      const qlOff = src;
      const qhOff = src + 128;
      const scOff = src + 192;
      const d = F16_TO_F32[dv.getUint16(src + 208, true)];

      for (let n = 0; n < 256; n += 128) {
        const qlBase = qlOff + (n >> 1);
        const qhBase = qhOff + (n >> 2);
        const scBase = scOff + (n >> 4);
        for (let l = 0; l < 32; l++) {
          const is = l >> 4;
          const q1 = ((u8[qlBase + l] & 0x0f) | (((u8[qhBase + l] >> 0) & 3) << 4)) - 32;
          const q2 = ((u8[qlBase + l + 32] & 0x0f) | (((u8[qhBase + l] >> 2) & 3) << 4)) - 32;
          const q3 = ((u8[qlBase + l] >> 4) | (((u8[qhBase + l] >> 4) & 3) << 4)) - 32;
          const q4 = ((u8[qlBase + l + 32] >> 4) | (((u8[qhBase + l] >> 6) & 3) << 4)) - 32;

          const s0 = (u8[scBase + is + 0] << 24) >> 24;
          const s2 = (u8[scBase + is + 2] << 24) >> 24;
          const s4 = (u8[scBase + is + 4] << 24) >> 24;
          const s6 = (u8[scBase + is + 6] << 24) >> 24;

          tmp256[n + l + 0] = d * s0 * q1;
          tmp256[n + l + 32] = d * s2 * q2;
          tmp256[n + l + 64] = d * s4 * q3;
          tmp256[n + l + 96] = d * s6 * q4;
        }
      }

      const baseElem = rowBase + kb * 256;
      const baseBlk = scaleRowBase + kb * 8;
      for (let sb = 0; sb < 8; sb++) {
        packF32BlockToQ8(tmp256, sb * 32, qsI8, baseElem + sb * 32, scales, baseBlk + sb);
      }
      src += 210;
    }
  }

  return { type: 'q8_0', inDim, outDim, qs: new Uint32Array(qsI8.buffer), qsI8, scales, mins: null };
}

/**
 * Repacks Q5_K -> Q8_0 Split-SOA (exact ggml block_q5_K: 176 bytes / 256 weights).
 */
export function repackQ5KToQ8SplitSOA(gguf: GgufArtifact, name: string): Q8SplitSoa {
  const t = gguf.tensors.get(name);
  if (!t || t.type !== GGML_TYPE.Q5_K) throw new Error(`Expected Q5_K for ${name}`);
  const inDim = t.dims[0];
  const outDim = t.dims.slice(1).reduce((a, b) => a * b, 1);
  const start = gguf.dataOffset + t.offset;
  const kBlocksPerRow = inDim >>> 8;
  const q8BlocksPerRow = inDim >>> 5;
  const { u8, dv } = gguf.getBytes(start, outDim * kBlocksPerRow * 176);

  const qsI8 = new Int8Array(outDim * inDim);
  const scales = new Uint16Array(outDim * q8BlocksPerRow);
  const tmp32 = new Float32Array(32);

  let src = 0;
  let dstBlk = 0;
  for (let r = 0; r < outDim; r++) {
    for (let kb = 0; kb < kBlocksPerRow; kb++) {
      const d = F16_TO_F32[dv.getUint16(src, true)];
      const dmin = F16_TO_F32[dv.getUint16(src + 2, true)];
      const scOff = src + 4;
      const qhOff = src + 16;
      let qlOff = src + 48;
      let u1 = 1;
      let u2 = 2;

      for (let j = 0; j < 8; j += 2) {
        const [sc1, m1] = getScaleMinK4(j, u8, scOff);
        const [sc2, m2] = getScaleMinK4(j + 1, u8, scOff);
        const d1 = d * sc1, min1 = dmin * m1;
        const d2 = d * sc2, min2 = dmin * m2;

        for (let l = 0; l < 32; l++) {
          const q = (u8[qlOff + l] & 0x0f) + ((u8[qhOff + l] & u1) ? 16 : 0);
          tmp32[l] = d1 * q - min1;
        }
        packF32BlockToQ8(tmp32, 0, qsI8, dstBlk * 32, scales, dstBlk);
        dstBlk++;

        for (let l = 0; l < 32; l++) {
          const q = (u8[qlOff + l] >> 4) + ((u8[qhOff + l] & u2) ? 16 : 0);
          tmp32[l] = d2 * q - min2;
        }
        packF32BlockToQ8(tmp32, 0, qsI8, dstBlk * 32, scales, dstBlk);
        dstBlk++;

        qlOff += 32;
        u1 <<= 2;
        u2 <<= 2;
      }
      src += 176;
    }
  }

  return { type: 'q8_0', inDim, outDim, qs: new Uint32Array(qsI8.buffer), qsI8, scales, mins: null };
}

/**
 * Repacks ANY GGUF 2D/3D tensor into Q8_0 Split-SOA (`{ type: 'q8_0', inDim, outDim, qs, qsI8, scales }`).
 * Supports Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, IQ4_XS, F16, BF16, F32.
 */
export function repackAnyToQ8SplitSOA(gguf: GgufArtifact, name: string): Q8SplitSoa {
  const t = gguf.tensors.get(name);
  if (!t) throw new Error(`Missing tensor ${name}`);
  if (t.type === GGML_TYPE.Q6_K) return repackQ6KToQ8SplitSOA(gguf, name);
  if (t.type === GGML_TYPE.Q5_K) return repackQ5KToQ8SplitSOA(gguf, name);

  const inDim = t.dims[0];
  const outDim = t.dims.slice(1).reduce((a, b) => a * b, 1);
  const bpr = inDim >>> 5;
  const totalBlocks = outDim * bpr;
  const start = gguf.dataOffset + t.offset;

  if (t.type === GGML_TYPE.Q8_0) {
    const raw = gguf.getBytes(start, totalBlocks * 34);
    const qs = new Uint32Array(totalBlocks * 8);
    const qsI8 = new Int8Array(qs.buffer);
    const qsU8 = new Uint8Array(qs.buffer);
    const scales = new Uint16Array(totalBlocks);
    for (let b = 0; b < totalBlocks; b++) {
      const sOff = b * 34;
      scales[b] = raw.dv.getUint16(sOff, true);
      qsU8.set(raw.u8.subarray(sOff + 2, sOff + 34), b * 32);
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  const qs = new Uint32Array(totalBlocks * 8);
  const qsI8 = new Int8Array(qs.buffer);
  const scales = new Uint16Array(totalBlocks);
  const tmp32 = new Float32Array(32);

  if (t.type === GGML_TYPE.Q4_0) {
    const raw = gguf.getBytes(start, totalBlocks * 18);
    for (let b = 0; b < totalBlocks; b++) {
      const sOff = b * 18;
      scales[b] = raw.dv.getUint16(sOff, true);
      const dst = b * 32;
      for (let i = 0; i < 16; i++) {
        const byte = raw.u8[sOff + 2 + i];
        qsI8[dst + i] = (byte & 0x0f) - 8;
        qsI8[dst + i + 16] = (byte >> 4) - 8;
      }
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.Q4_1 || t.type === GGML_TYPE.Q4_K) {
    const q4 = repackQ4SplitSOA(gguf, name);
    const q4U8 = new Uint8Array(q4.qs.buffer);
    for (let b = 0; b < totalBlocks; b++) {
      const d = F16_TO_F32[q4.scales[b]];
      const m = F16_TO_F32[q4.mins![b]];
      const sOff = b * 16;
      for (let i = 0; i < 16; i++) {
        const byte = q4U8[sOff + i];
        tmp32[i] = (byte & 0x0f) * d + m;
        tmp32[i + 16] = (byte >> 4) * d + m;
      }
      packF32BlockToQ8(tmp32, 0, qsI8, b * 32, scales, b);
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.Q5_0) {
    const raw = gguf.getBytes(start, totalBlocks * 22);
    for (let b = 0; b < totalBlocks; b++) {
      const sOff = b * 22;
      const d = F16_TO_F32[raw.dv.getUint16(sOff, true)];
      const qh = raw.dv.getUint32(sOff + 2, true);
      for (let i = 0; i < 16; i++) {
        const byte = raw.u8[sOff + 6 + i];
        const xh0 = ((qh >> i) & 1) << 4;
        const xh1 = ((qh >> (i + 16)) & 1) << 4;
        tmp32[i] = (((byte & 0x0f) | xh0) - 16) * d;
        tmp32[i + 16] = (((byte >> 4) | xh1) - 16) * d;
      }
      packF32BlockToQ8(tmp32, 0, qsI8, b * 32, scales, b);
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.Q5_1) {
    const raw = gguf.getBytes(start, totalBlocks * 24);
    for (let b = 0; b < totalBlocks; b++) {
      const sOff = b * 24;
      const d = F16_TO_F32[raw.dv.getUint16(sOff, true)];
      const m = F16_TO_F32[raw.dv.getUint16(sOff + 2, true)];
      const qh = raw.dv.getUint32(sOff + 4, true);
      for (let i = 0; i < 16; i++) {
        const byte = raw.u8[sOff + 8 + i];
        const xh0 = ((qh >> i) & 1) << 4;
        const xh1 = ((qh >> (i + 16)) & 1) << 4;
        tmp32[i] = ((byte & 0x0f) | xh0) * d + m;
        tmp32[i + 16] = ((byte >> 4) | xh1) * d + m;
      }
      packF32BlockToQ8(tmp32, 0, qsI8, b * 32, scales, b);
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.IQ4_NL) {
    const raw = gguf.getBytes(start, totalBlocks * 18);
    for (let b = 0; b < totalBlocks; b++) {
      const sOff = b * 18;
      scales[b] = raw.dv.getUint16(sOff, true);
      const dst = b * 32;
      for (let i = 0; i < 16; i++) {
        const byte = raw.u8[sOff + 2 + i];
        qsI8[dst + i] = KVALUES_IQ4NL[byte & 0x0f];
        qsI8[dst + i + 16] = KVALUES_IQ4NL[byte >> 4];
      }
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.IQ4_XS) {
    const kBlocksPerRow = inDim >>> 8;
    const totalK = outDim * kBlocksPerRow;
    const raw = gguf.getBytes(start, totalK * 136);
    let dstBlk = 0;
    for (let kb = 0; kb < totalK; kb++) {
      const sOff = kb * 136;
      const d = F16_TO_F32[raw.dv.getUint16(sOff, true)];
      const scalesH = raw.dv.getUint16(sOff + 2, true);
      const scalesLOff = sOff + 4;
      const qsOff = sOff + 8;
      for (let ib = 0; ib < 8; ib++) {
        const ls = ((raw.u8[scalesLOff + (ib >> 1)] >> (4 * (ib & 1))) & 0x0f)
          | (((scalesH >> (2 * ib)) & 3) << 4);
        const dl = d * (ls - 32);
        scales[dstBlk] = f32ToF16Bits(dl);
        const dst = dstBlk * 32;
        const qBase = qsOff + ib * 16;
        for (let j = 0; j < 16; j++) {
          const byte = raw.u8[qBase + j];
          qsI8[dst + j] = KVALUES_IQ4NL[byte & 0x0f];
          qsI8[dst + j + 16] = KVALUES_IQ4NL[byte >> 4];
        }
        dstBlk++;
      }
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.Q3_K) {
    const kBlocksPerRow = inDim >>> 8;
    const totalK = outDim * kBlocksPerRow;
    const raw = gguf.getBytes(start, totalK * 110);
    const aux = new Uint32Array(4);
    const auxU8 = new Uint8Array(aux.buffer);
    const tmp256 = new Float32Array(256);
    let dstBlk = 0;
    for (let kb = 0; kb < totalK; kb++) {
      const sOff = kb * 110;
      const hmaskOff = sOff;
      const qsOff = sOff + 32;
      const scOff = sOff + 96;
      const dAll = F16_TO_F32[raw.dv.getUint16(sOff + 108, true)];
      for (let i = 0; i < 12; i++) auxU8[i] = raw.u8[scOff + i];
      const tmp = aux[2];
      aux[2] = ((aux[0] >>> 4) & 0x0f0f0f0f) | (((tmp >>> 4) & 0x03030303) << 4);
      aux[3] = ((aux[1] >>> 4) & 0x0f0f0f0f) | (((tmp >>> 6) & 0x03030303) << 4);
      aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >>> 0) & 0x03030303) << 4);
      aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >>> 2) & 0x03030303) << 4);
      const scI8 = new Int8Array(aux.buffer);
      let q = qsOff, is = 0, m = 1, y = 0;
      for (let n = 0; n < 256; n += 128) {
        let shift = 0;
        for (let j = 0; j < 4; j++) {
          let dl = dAll * (scI8[is++] - 32);
          for (let l = 0; l < 16; l++) {
            tmp256[y++] = dl * (((raw.u8[q + l] >> shift) & 3) - ((raw.u8[hmaskOff + l] & m) ? 0 : 4));
          }
          dl = dAll * (scI8[is++] - 32);
          for (let l = 0; l < 16; l++) {
            tmp256[y++] = dl * (((raw.u8[q + l + 16] >> shift) & 3) - ((raw.u8[hmaskOff + l + 16] & m) ? 0 : 4));
          }
          shift += 2;
          m <<= 1;
        }
        q += 32;
      }
      for (let sb = 0; sb < 8; sb++) {
        packF32BlockToQ8(tmp256, sb * 32, qsI8, dstBlk * 32, scales, dstBlk);
        dstBlk++;
      }
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.Q2_K) {
    const kBlocksPerRow = inDim >>> 8;
    const totalK = outDim * kBlocksPerRow;
    const raw = gguf.getBytes(start, totalK * 84);
    const tmp256 = new Float32Array(256);
    let dstBlk = 0;
    for (let kb = 0; kb < totalK; kb++) {
      const sOff = kb * 84;
      const scOff = sOff;
      const qsOff = sOff + 16;
      const d = F16_TO_F32[raw.dv.getUint16(sOff + 80, true)];
      const dmin = F16_TO_F32[raw.dv.getUint16(sOff + 82, true)];
      let q = qsOff, is = 0, y = 0;
      for (let n = 0; n < 256; n += 128) {
        let shift = 0;
        for (let j = 0; j < 4; j++) {
          let sc = raw.u8[scOff + is++];
          let dl = d * (sc & 0x0f), ml = dmin * (sc >> 4);
          for (let l = 0; l < 16; l++) tmp256[y++] = dl * ((raw.u8[q + l] >> shift) & 3) - ml;
          sc = raw.u8[scOff + is++];
          dl = d * (sc & 0x0f); ml = dmin * (sc >> 4);
          for (let l = 0; l < 16; l++) tmp256[y++] = dl * ((raw.u8[q + l + 16] >> shift) & 3) - ml;
          shift += 2;
        }
        q += 32;
      }
      for (let sb = 0; sb < 8; sb++) {
        packF32BlockToQ8(tmp256, sb * 32, qsI8, dstBlk * 32, scales, dstBlk);
        dstBlk++;
      }
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  if (t.type === GGML_TYPE.F16 || t.type === GGML_TYPE.BF16 || t.type === GGML_TYPE.F32) {
    const elemBytes = t.type === GGML_TYPE.F32 ? 4 : 2;
    const raw = gguf.getBytes(start, outDim * inDim * elemBytes);
    const bf16Tbl = t.type === GGML_TYPE.BF16 ? getBf16Table() : null;
    for (let b = 0; b < totalBlocks; b++) {
      const base = b * 32;
      for (let i = 0; i < 32; i++) {
        if (t.type === GGML_TYPE.F32) tmp32[i] = raw.dv.getFloat32((base + i) * 4, true);
        else if (t.type === GGML_TYPE.F16) tmp32[i] = F16_TO_F32[raw.dv.getUint16((base + i) * 2, true)];
        else tmp32[i] = bf16Tbl![raw.dv.getUint16((base + i) * 2, true)];
      }
      packF32BlockToQ8(tmp32, 0, qsI8, base, scales, b);
    }
    return { type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null };
  }

  throw new Error(`repackAnyToQ8SplitSOA: unsupported type ${t.type} for ${name}`);
}

/**
 * Universal linear weight repacker for WebGPU: keeps Q4_0 as Q4_0, Q4_1 & Q4_K as Q4_1 (lossless!),
 * and Q8_0 / Q6_K / Q5_K / Q5_0 / Q5_1 / Q3_K / Q2_K / IQ4_* / F16 / BF16 / F32 as Q8_0.
 */
export function repackLinearWeight(gguf: GgufArtifact, name: string): LinearWeightRepack {
  const t = gguf.tensors.get(name);
  if (!t) throw new Error(`Missing tensor ${name}`);
  if (t.type === GGML_TYPE.Q4_0 || t.type === GGML_TYPE.Q4_1 || t.type === GGML_TYPE.Q4_K) {
    return repackQ4SplitSOA(gguf, name);
  }
  return repackAnyToQ8SplitSOA(gguf, name);
}

/**
 * Concatenates multiple repacked linear weights along `outDim`, automatically promoting to a
 * common compatible format (`q4_0` + `q4_1` -> `q4_1`, or anything + `q8_0` -> `q8_0`) when
 * mixed-quant GGUFs (like Q4_K_M where `attn_v` is Q6_K while `attn_q`/`attn_k` are Q4_K!)
 * fuse projections into a single GEMM!
 */
export function concatLinearWeights(parts: LinearWeightRepack[]): LinearWeightRepack {
  if (parts.length === 1) return parts[0];
  const inDim = parts[0].inDim;
  const types = new Set(parts.map((p) => p.type));
  let targetType: QuantFormat = 'q4_0';
  if (types.has('q8_0')) targetType = 'q8_0';
  else if (types.has('q4_1')) targetType = 'q4_1';

  const promote = (p: LinearWeightRepack): LinearWeightRepack => {
    if (p.type === targetType) return p;
    const totalBlocks = p.outDim * (p.inDim >>> 5);
    if (p.type === 'q4_0' && targetType === 'q4_1') {
      // Exact conversion: Q4_0 `d*(q - 8)` == Q4_1 `d*q + (-8*d)`!
      const mins = new Uint16Array(totalBlocks);
      for (let b = 0; b < totalBlocks; b++) {
        mins[b] = f32ToF16Bits(-8.0 * F16_TO_F32[p.scales[b]]);
      }
      return { type: 'q4_1', inDim: p.inDim, outDim: p.outDim, qs: p.qs, scales: p.scales, mins };
    }
    // Promote Q4_0 or Q4_1 to Q8_0
    const qs = new Uint32Array(totalBlocks * 8);
    const qsI8 = new Int8Array(qs.buffer);
    const scales = new Uint16Array(totalBlocks);
    const q4U8 = new Uint8Array(p.qs.buffer);
    if (p.type === 'q4_0') {
      scales.set(p.scales);
      for (let b = 0; b < totalBlocks; b++) {
        const sOff = b * 16, dst = b * 32;
        for (let i = 0; i < 16; i++) {
          const byte = q4U8[sOff + i];
          qsI8[dst + i] = (byte & 0x0f) - 8;
          qsI8[dst + i + 16] = (byte >> 4) - 8;
        }
      }
    } else {
      const tmp32 = new Float32Array(32);
      for (let b = 0; b < totalBlocks; b++) {
        const d = F16_TO_F32[p.scales[b]];
        const m = F16_TO_F32[p.mins![b]];
        const sOff = b * 16;
        for (let i = 0; i < 16; i++) {
          const byte = q4U8[sOff + i];
          tmp32[i] = (byte & 0x0f) * d + m;
          tmp32[i + 16] = (byte >> 4) * d + m;
        }
        packF32BlockToQ8(tmp32, 0, qsI8, b * 32, scales, b);
      }
    }
    return { type: 'q8_0', inDim: p.inDim, outDim: p.outDim, qs, qsI8, scales, mins: null };
  };

  const norm = parts.map(promote);
  let outDim = 0, totalQs = 0, totalSc = 0;
  for (const p of norm) { outDim += p.outDim; totalQs += p.qs.length; totalSc += p.scales.length; }
  const qs = new Uint32Array(totalQs);
  const scales = new Uint16Array(totalSc);
  const mins = targetType === 'q4_1' ? new Uint16Array(totalSc) : null;
  let oq = 0, os = 0;
  for (const p of norm) {
    qs.set(p.qs, oq); oq += p.qs.length;
    scales.set(p.scales, os);
    if (mins && p.mins) mins.set(p.mins, os);
    os += p.scales.length;
  }
  return {
    type: targetType,
    inDim,
    outDim,
    qs,
    qsI8: targetType === 'q8_0' ? new Int8Array(qs.buffer) : null,
    scales,
    mins,
  };
}

/**
 * Repacks a Q8_0 Split-SOA vocabulary matrix into Magnitude-style Progressive Bit-Planes
 * (`metal/lib/readout/progressive.h`):
 *   - `topQs`:  Uint32Array [totalBlocks * 4] — upper 4 bits of offset-binary `u = c + 128`
 *               in Q4 Split-SOA nibble order (`lo` = weights 0..15, `hi` = weights 16..31).
 *   - `lowQs`:  Uint32Array [totalBlocks * 4] — lower 4 bits of `u = c + 128`, same order.
 *   - `scales`: Uint16Array [totalBlocks]     — exact f16 block scales.
 *
 * Identity: `c = 16 * (top4 - 8) + low4 = (16 * top4 - 120.5) + (low4 - 7.5)`
 * with certified per-weight residual bound `|low4 - 7.5| <= 7.5`!
 */
export function repackQ8ToProgressivePlanes(q8: Q8SplitSoa): ProgressivePlanes {
  const { qs, scales, inDim, outDim } = q8;
  const bpr = inDim >>> 5;
  const totalBlocks = outDim * bpr;
  const qsI8 = new Int8Array(qs.buffer, qs.byteOffset, totalBlocks * 32);
  const topQs = new Uint32Array(totalBlocks * 4);
  const lowQs = new Uint32Array(totalBlocks * 4);
  const topU8 = new Uint8Array(topQs.buffer);
  const lowU8 = new Uint8Array(lowQs.buffer);
  const radii = new Float32Array(outDim);
  const f32RoundFactor = inDim * 4.0 * 5.960464477539063e-8;

  for (let row = 0; row < outDim; row++) {
    let errSq = 0.0;
    let wSq = 0.0;
    const bStart = row * bpr;
    for (let bi = 0; bi < bpr; bi++) {
      const b = bStart + bi;
      const d = F16_TO_F32[scales[b]];
      const d2 = d * d;
      const src = b << 5;
      const dst = b << 4;
      let bErrSq = 0.0;
      let bWSq = 0.0;
      for (let i = 0; i < 16; i++) {
        const c0 = qsI8[src + i];
        const c1 = qsI8[src + i + 16];
        const u0 = (c0 + 128) & 0xff;
        const u1 = (c1 + 128) & 0xff;
        const t0 = (u0 >>> 4) & 0x0f;
        const t1 = (u1 >>> 4) & 0x0f;
        const l0 = u0 & 0x0f;
        const l1 = u1 & 0x0f;
        topU8[dst + i] = t0 | (t1 << 4);
        lowU8[dst + i] = l0 | (l1 << 4);
        const e0 = l0 - 7.5;
        const e1 = l1 - 7.5;
        bErrSq += e0 * e0 + e1 * e1;
        bWSq += c0 * c0 + c1 * c1;
      }
      errSq += d2 * bErrSq;
      wSq += d2 * bWSq;
    }
    const errNorm = Math.sqrt(errSq);
    const wNorm = Math.sqrt(wSq);
    radii[row] = errNorm * 1.0005 + f32RoundFactor * (wNorm + errNorm);
  }
  return { inDim, outDim, topQs, lowQs, scales, radii };
}

/**
 * Parses a HuggingFace `.safetensors` ArrayBuffer.
 */
export function parseSafetensors(arrayBuffer: ArrayBuffer): SafetensorsArtifact {
  const dv = new DataView(arrayBuffer);
  const headerLen = Number(dv.getBigUint64(0, true));
  const dec = new TextDecoder('utf-8');
  const headerJson = dec.decode(new Uint8Array(arrayBuffer, 8, headerLen));
  const header = JSON.parse(headerJson) as Record<string, unknown>;
  const dataOffset = 8 + headerLen;
  const tensors = new Map<string, SafetensorInfo>();
  for (const [name, raw] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const info = raw as { dtype: string; shape: number[]; data_offsets: [number, number] };
    tensors.set(name, {
      name,
      dtype: info.dtype,
      shape: info.shape,
      start: dataOffset + info.data_offsets[0],
      end: dataOffset + info.data_offsets[1],
    });
  }
  return {
    buffer: arrayBuffer,
    tensors,
    metadata: (header.__metadata__ as Record<string, unknown>) || {},
  };
}

/**
 * Extracts a safetensors tensor as a `Float16Array` (converting BF16/F32 -> F16 cleanly).
 */
export function readSafetensorAsF16(st: SafetensorsArtifact, name: string): Float16Array {
  const t = st.tensors.get(name);
  if (!t) throw new Error(`Missing safetensor: ${name}`);
  const count = t.shape.reduce((a, b) => a * b, 1);
  if (t.dtype === 'F16') {
    return new Float16Array(st.buffer.slice(t.start, t.end));
  }
  if (t.dtype === 'BF16') {
    const src = (t.start & 1) === 0
      ? new Uint16Array(st.buffer, t.start, count)
      : new Uint16Array(st.buffer.slice(t.start, t.end));
    const out = new Float16Array(count);
    const tbl = getBf16Table();
    for (let i = 0; i < count; i++) out[i] = tbl[src[i]];
    return out;
  }
  if (t.dtype === 'F32') {
    const src = (t.start & 3) === 0
      ? new Float32Array(st.buffer, t.start, count)
      : new Float32Array(st.buffer.slice(t.start, t.end));
    const out = new Float16Array(count);
    for (let i = 0; i < count; i++) out[i] = src[i];
    return out;
  }
  throw new Error(`readSafetensorAsF16: unsupported dtype ${t.dtype} for ${name}`);
}

export function readSafetensorAsF32(st: SafetensorsArtifact, name: string): Float32Array {
  const t = st.tensors.get(name);
  if (!t) throw new Error(`Missing safetensor: ${name}`);
  const count = t.shape.reduce((a, b) => a * b, 1);
  if (t.dtype === 'F32') return new Float32Array(st.buffer.slice(t.start, t.end));
  if (t.dtype === 'BF16') {
    const src = (t.start & 1) === 0
      ? new Uint16Array(st.buffer, t.start, count)
      : new Uint16Array(st.buffer.slice(t.start, t.end));
    const out = new Float32Array(count);
    const tbl = getBf16Table();
    for (let i = 0; i < count; i++) out[i] = tbl[src[i]];
    return out;
  }
  if (t.dtype === 'F16') {
    const src = (t.start & 1) === 0
      ? new Uint16Array(st.buffer, t.start, count)
      : new Uint16Array(st.buffer.slice(t.start, t.end));
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = F16_TO_F32[src[i]];
    return out;
  }
  throw new Error(`readSafetensorAsF32: unsupported dtype ${t.dtype} for ${name}`);
}

/**
 * Repacks ANY GGUF matrix (Q4_0 lossless, or Q4_1/Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16 -> blockwise int4)
 * into WebNN Core ML 4D `int4` blockwise format (group_size=32, zero_point=0).
 */
export function repackQ4ToWebNnInt4(gguf: GgufArtifact, name: string): WebNnInt4Weight {
  const t = gguf.tensors.get(name);
  if (!t) throw new Error(`Missing tensor ${name}`);
  const inDim = t.dims[0];
  const outDim = t.dims.slice(1).reduce((a, b) => a * b, 1);
  const blocksPerRow = inDim >>> 5;
  const totalBlocks = outDim * blocksPerRow;

  if (t.type === GGML_TYPE.Q4_0) {
    const start = gguf.dataOffset + t.offset;
    const { u8, dv } = gguf.getBytes(start, totalBlocks * 18);
    const packed = new Uint8Array(totalBlocks * 16);
    const scalesU16 = new Uint16Array(totalBlocks);
    let src = 0;
    for (let b = 0; b < totalBlocks; b++) {
      scalesU16[b] = dv.getUint16(src, true);
      const dst = b * 16;
      const qBase = src + 2;
      for (let k = 0; k < 8; k++) {
        const a = u8[qBase + 2 * k];
        const c = u8[qBase + 2 * k + 1];
        packed[dst + k] = ((a & 0xF) ^ 8) | (((c & 0xF) ^ 8) << 4);
        packed[dst + 8 + k] = ((a >>> 4) ^ 8) | (((c >>> 4) ^ 8) << 4);
      }
      src += 18;
    }
    return { inDim, outDim, blocksPerRow, packed, scales: new Float16Array(scalesU16.buffer) };
  }

  // Generic path: decode via Q8_0 Split-SOA and symmetric-quantize per 32-element block into int4
  const q8 = repackAnyToQ8SplitSOA(gguf, name);
  const packed = new Uint8Array(totalBlocks * 16);
  const scales = new Float16Array(totalBlocks);
  const qsI8 = q8.qsI8;
  for (let b = 0; b < totalBlocks; b++) {
    const srcOff = b << 5;
    let maxAbs = 0;
    for (let i = 0; i < 32; i++) {
      const a = Math.abs(qsI8[srcOff + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const d8 = F16_TO_F32[q8.scales[b]];
    scales[b] = maxAbs > 0 ? (maxAbs * d8) / 7.0 : 0.0;
    const inv = maxAbs > 0 ? 7.0 / maxAbs : 0.0;
    const dst = b << 4;
    for (let i = 0; i < 16; i++) {
      const q0 = Math.max(-7, Math.min(7, Math.round(qsI8[srcOff + 2 * i] * inv))) & 0x0f;
      const q1 = Math.max(-7, Math.min(7, Math.round(qsI8[srcOff + 2 * i + 1] * inv))) & 0x0f;
      packed[dst + i] = q0 | (q1 << 4);
    }
  }
  return { inDim, outDim, blocksPerRow, packed, scales };
}
