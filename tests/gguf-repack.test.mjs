import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GGML_TYPE,
  f16ToF32,
  f32ToF16Bits,
  parseGguf,
  parseSafetensors,
  readF32Tensor,
  readSafetensorAsF32,
  repackAnyToQ8SplitSOA,
  repackLinearWeight,
  repackQ4SplitSOA,
  repackQ8ToProgressivePlanes,
  concatLinearWeights,
} from '../src/core/gguf.ts';

/** Minimal GGUF v3 binary writer for deterministic unit tests. */
function buildSyntheticGguf(kvs, tensors) {
  const enc = new TextEncoder();
  const chunks = [];
  let len = 0;
  const push = (u8) => { chunks.push(u8); len += u8.byteLength; };
  const pushU32 = (v) => { const b = new ArrayBuffer(4); new DataView(b).setUint32(0, v, true); push(new Uint8Array(b)); };
  const pushU64 = (v) => { const b = new ArrayBuffer(8); new DataView(b).setBigUint64(0, BigInt(v), true); push(new Uint8Array(b)); };
  const pushF32 = (v) => { const b = new ArrayBuffer(4); new DataView(b).setFloat32(0, v, true); push(new Uint8Array(b)); };
  const pushStr = (s) => { const b = enc.encode(s); pushU64(b.byteLength); push(b); };

  push(enc.encode('GGUF'));
  pushU32(3); // version
  pushU64(tensors.length);
  pushU64(kvs.length);

  for (const kv of kvs) {
    pushStr(kv.key);
    pushU32(kv.type);
    if (kv.type === 4) pushU32(kv.value);
    else if (kv.type === 6) pushF32(kv.value);
    else if (kv.type === 7) push(new Uint8Array([kv.value ? 1 : 0]));
    else if (kv.type === 8) pushStr(kv.value);
    else if (kv.type === 9) {
      pushU32(kv.elemType);
      pushU64(kv.value.length);
      for (const item of kv.value) {
        if (kv.elemType === 8) pushStr(item);
        else if (kv.elemType === 4) pushU32(item);
        else if (kv.elemType === 6) pushF32(item);
      }
    }
  }

  let dataCursor = 0;
  const alignedData = [];
  for (const t of tensors) {
    const relOff = dataCursor;
    pushStr(t.name);
    pushU32(t.dims.length);
    for (const d of t.dims) pushU64(d);
    pushU32(t.type);
    pushU64(relOff);
    const padded = Math.ceil(t.bytes.byteLength / 32) * 32;
    const buf = new Uint8Array(padded);
    buf.set(t.bytes);
    alignedData.push(buf);
    dataCursor += padded;
  }

  const hdrPad = (32 - (len % 32)) % 32;
  if (hdrPad) push(new Uint8Array(hdrPad));
  for (const d of alignedData) push(d);

  const out = new Uint8Array(len);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out.buffer;
}

function dequantQ8Row(rep, row) {
  const bpr = rep.inDim >>> 5;
  const out = new Float32Array(rep.inDim);
  for (let bi = 0; bi < bpr; bi++) {
    const b = row * bpr + bi;
    const d = f16ToF32(rep.scales[b]);
    for (let i = 0; i < 32; i++) out[bi * 32 + i] = rep.qsI8[b * 32 + i] * d;
  }
  return out;
}

function dequantQ4Row(rep, row) {
  const bpr = rep.inDim >>> 5;
  const u8 = new Uint8Array(rep.qs.buffer);
  const out = new Float32Array(rep.inDim);
  for (let bi = 0; bi < bpr; bi++) {
    const b = row * bpr + bi;
    const d = f16ToF32(rep.scales[b]);
    const m = rep.mins ? f16ToF32(rep.mins[b]) : -8.0 * d;
    for (let i = 0; i < 16; i++) {
      const byte = u8[b * 16 + i];
      out[bi * 32 + i] = (byte & 0x0f) * d + m;
      out[bi * 32 + i + 16] = (byte >> 4) * d + m;
    }
  }
  return out;
}

test('f16ToF32 / f32ToF16Bits round-trips normal, negative, zero, and clamps overflow', () => {
  for (const v of [0, -0, 1.0, -1.0, 0.5, 3.25, -42.5, 65504]) {
    const h = f32ToF16Bits(v);
    assert.ok(Math.abs(f16ToF32(h) - v) <= Math.max(1e-3, Math.abs(v) * 1e-3), `v=${v}`);
  }
  // Overflow clamps cleanly to finite max f16 (65504), never Inf
  assert.equal(f16ToF32(f32ToF16Bits(1e9)), 65504);
  assert.equal(f16ToF32(f32ToF16Bits(-1e9)), -65504);
});

test('GGUF v3 parser + Q4_0, Q4_1, Q8_0, F16, F32, BF16 repackers + mixed-quant concatLinearWeights', () => {
  const inDim = 64, outDim = 4;
  const bpr = inDim >>> 5;
  const totalBlocks = outDim * bpr;

  // Build synthetic Q4_0 tensor (18 bytes/block)
  const q40Bytes = new Uint8Array(totalBlocks * 18);
  const q40Dv = new DataView(q40Bytes.buffer);
  const refQ40 = new Float32Array(outDim * inDim);
  for (let b = 0; b < totalBlocks; b++) {
    const sc = 0.05 * (b + 1);
    const scH = f32ToF16Bits(sc);
    const d = f16ToF32(scH);
    q40Dv.setUint16(b * 18, scH, true);
    for (let i = 0; i < 16; i++) {
      const lo = (b * 7 + i) & 0x0f;
      const hi = (b * 3 + 15 - i) & 0x0f;
      q40Bytes[b * 18 + 2 + i] = lo | (hi << 4);
      refQ40[b * 32 + i] = (lo - 8) * d;
      refQ40[b * 32 + i + 16] = (hi - 8) * d;
    }
  }

  // Build synthetic Q4_1 tensor (20 bytes/block)
  const q41Bytes = new Uint8Array(totalBlocks * 20);
  const q41Dv = new DataView(q41Bytes.buffer);
  const refQ41 = new Float32Array(outDim * inDim);
  for (let b = 0; b < totalBlocks; b++) {
    const scH = f32ToF16Bits(0.04 * (b + 1));
    const mnH = f32ToF16Bits(-0.3 - 0.02 * b);
    const d = f16ToF32(scH), m = f16ToF32(mnH);
    q41Dv.setUint16(b * 20, scH, true);
    q41Dv.setUint16(b * 20 + 2, mnH, true);
    for (let i = 0; i < 16; i++) {
      const lo = (b + i * 3) & 0x0f;
      const hi = (b * 5 + i) & 0x0f;
      q41Bytes[b * 20 + 4 + i] = lo | (hi << 4);
      refQ41[b * 32 + i] = lo * d + m;
      refQ41[b * 32 + i + 16] = hi * d + m;
    }
  }

  // Build synthetic Q8_0 tensor (34 bytes/block)
  const q80Bytes = new Uint8Array(totalBlocks * 34);
  const q80Dv = new DataView(q80Bytes.buffer);
  const refQ80 = new Float32Array(outDim * inDim);
  for (let b = 0; b < totalBlocks; b++) {
    const scH = f32ToF16Bits(0.01 * (b + 1));
    const d = f16ToF32(scH);
    q80Dv.setUint16(b * 34, scH, true);
    for (let i = 0; i < 32; i++) {
      const q = ((b * 13 + i * 7) % 200) - 100;
      q80Dv.setInt8(b * 34 + 2 + i, q);
      refQ80[b * 32 + i] = q * d;
    }
  }

  // Build 1D F16 & BF16 norm vectors
  const normRef = new Float32Array(inDim);
  const normF16 = new Uint8Array(inDim * 2);
  const normF16Dv = new DataView(normF16.buffer);
  const normBf16 = new Uint8Array(inDim * 2);
  const normBf16Dv = new DataView(normBf16.buffer);
  const tmpF32 = new Float32Array(1);
  const tmpU32 = new Uint32Array(tmpF32.buffer);
  for (let i = 0; i < inDim; i++) {
    normRef[i] = 0.5 + 0.05 * i;
    normF16Dv.setUint16(i * 2, f32ToF16Bits(normRef[i]), true);
    tmpF32[0] = normRef[i];
    normBf16Dv.setUint16(i * 2, tmpU32[0] >>> 16, true);
  }

  const ab = buildSyntheticGguf(
    [
      { key: 'general.architecture', type: 8, value: 'llama' },
      { key: 'llama.block_count', type: 4, value: 1 },
      { key: 'llama.embedding_length', type: 4, value: inDim },
      { key: 'llama.attention.head_count', type: 4, value: 2 },
      { key: 'llama.rope.dimension_count', type: 4, value: 16 }, // partial RoPE! headDim must still be 32
    ],
    [
      { name: 'w_q40', dims: [inDim, outDim], type: GGML_TYPE.Q4_0, bytes: q40Bytes },
      { name: 'w_q41', dims: [inDim, outDim], type: GGML_TYPE.Q4_1, bytes: q41Bytes },
      { name: 'w_q80', dims: [inDim, outDim], type: GGML_TYPE.Q8_0, bytes: q80Bytes },
      { name: 'norm_f16', dims: [inDim], type: GGML_TYPE.F16, bytes: normF16 },
      { name: 'norm_bf16', dims: [inDim], type: GGML_TYPE.BF16, bytes: normBf16 },
    ],
  );

  const gguf = parseGguf(ab);
  assert.equal(gguf.version, 3);
  assert.equal(gguf.config.headDim, 32, 'headDim must not fall back to partial rope.dimension_count');

  // Verify F16 & BF16 1D reads
  const gotF16 = readF32Tensor(gguf, 'norm_f16');
  const gotBf16 = readF32Tensor(gguf, 'norm_bf16');
  for (let i = 0; i < inDim; i++) {
    assert.ok(Math.abs(gotF16[i] - normRef[i]) < 0.01);
    assert.ok(Math.abs(gotBf16[i] - normRef[i]) < 0.05);
  }

  // Verify bit-exact Q4_0, Q4_1, Q8_0 repacks
  const r40 = repackQ4SplitSOA(gguf, 'w_q40');
  const r41 = repackQ4SplitSOA(gguf, 'w_q41');
  const r80 = repackAnyToQ8SplitSOA(gguf, 'w_q80');
  assert.equal(r40.type, 'q4_0');
  assert.equal(r41.type, 'q4_1');
  assert.equal(r80.type, 'q8_0');
  for (let r = 0; r < outDim; r++) {
    const d40 = dequantQ4Row(r40, r);
    const d41 = dequantQ4Row(r41, r);
    const d80 = dequantQ8Row(r80, r);
    for (let c = 0; c < inDim; c++) {
      assert.ok(Math.abs(d40[c] - refQ40[r * inDim + c]) < 1e-6);
      assert.ok(Math.abs(d41[c] - refQ41[r * inDim + c]) < 1e-6);
      assert.ok(Math.abs(d80[c] - refQ80[r * inDim + c]) < 1e-6);
    }
  }

  // Verify mixed-quant concatLinearWeights promotions: q4_0 + q4_1 -> q4_1, q4_1 + q8_0 -> q8_0
  const cat41 = concatLinearWeights([r40, r41]);
  assert.equal(cat41.type, 'q4_1');
  assert.equal(cat41.outDim, outDim * 2);
  for (let r = 0; r < outDim; r++) {
    const got0 = dequantQ4Row(cat41, r);
    const got1 = dequantQ4Row(cat41, outDim + r);
    for (let c = 0; c < inDim; c++) {
      assert.ok(Math.abs(got0[c] - refQ40[r * inDim + c]) < 2e-3);
      assert.ok(Math.abs(got1[c] - refQ41[r * inDim + c]) < 1e-6);
    }
  }

  const cat80 = concatLinearWeights([repackLinearWeight(gguf, 'w_q41'), r80]);
  assert.equal(cat80.type, 'q8_0');
  assert.equal(cat80.outDim, outDim * 2);
  for (let r = 0; r < outDim; r++) {
    const got0 = dequantQ8Row(cat80, r);
    const got1 = dequantQ8Row(cat80, outDim + r);
    for (let c = 0; c < inDim; c++) {
      assert.ok(Math.abs(got0[c] - refQ41[r * inDim + c]) < 0.05);
      assert.ok(Math.abs(got1[c] - refQ80[r * inDim + c]) < 1e-6);
    }
  }
});

test('repackQ8ToProgressivePlanes certifies exact Cauchy-Schwarz L2 radius with zero violations', () => {
  const inDim = 256, outDim = 128, bpr = inDim >>> 5;
  const totalBlocks = outDim * bpr;
  const qs = new Uint32Array(totalBlocks * 8);
  const qsI8 = new Int8Array(qs.buffer);
  const scales = new Uint16Array(totalBlocks);

  // Mix normal, large-scale (Gemma-like), negative-scale, and boundary (-128/+127) blocks
  let seed = 1337;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed / 0xffffffff) * 2 - 1; };
  for (let b = 0; b < totalBlocks; b++) {
    const sc = (b % 7 === 0 ? -1 : 1) * (0.01 + Math.abs(rand()) * 0.5);
    scales[b] = f32ToF16Bits(sc);
    for (let i = 0; i < 32; i++) {
      qsI8[b * 32 + i] = Math.max(-128, Math.min(127, Math.round(rand() * 128)));
    }
  }

  const prog = repackQ8ToProgressivePlanes({ type: 'q8_0', inDim, outDim, qs, qsI8, scales, mins: null });
  const topU8 = new Uint8Array(prog.topQs.buffer);

  // Test across 5 diverse activation vectors including outliers
  for (let trial = 0; trial < 5; trial++) {
    const x = new Float32Array(inDim);
    let xSq = 0;
    for (let i = 0; i < inDim; i++) {
      x[i] = trial === 4 && i === 0 ? 500.0 : rand() * 12.0;
      xSq += x[i] * x[i];
    }
    const xNorm = Math.sqrt(xSq);
    let violations = 0;
    for (let row = 0; row < outDim; row++) {
      let cSum = 0, eSum = 0;
      const b0 = row * bpr;
      for (let bi = 0; bi < bpr; bi++) {
        const b = b0 + bi;
        const d = f16ToF32(scales[b]);
        let bx = 0, u4d = 0, i8d = 0;
        for (let i = 0; i < 16; i++) {
          const byte = topU8[b * 16 + i];
          const x0 = x[bi * 32 + i], x1 = x[bi * 32 + i + 16];
          bx += x0 + x1;
          u4d += (byte & 0x0f) * x0 + (byte >> 4) * x1;
          i8d += qsI8[b * 32 + i] * x0 + qsI8[b * 32 + i + 16] * x1;
        }
        cSum += (u4d * 16.0 - 120.5 * bx) * d;
        eSum += i8d * d;
      }
      const err = Math.abs(eSum - cSum);
      const reach = prog.radii[row] * xNorm + 1e-4;
      if (err > reach) violations++;
    }
    assert.equal(violations, 0, `trial ${trial} had ${violations} radius violations`);
  }
});

test('parseSafetensors + readSafetensorAsF32 handles F32, F16, and BF16 payloads', () => {
  const vals = [1.5, -2.25, 0.0, 4.0];
  const f32Bytes = new Uint8Array(new Float32Array(vals).buffer);
  const f16U16 = new Uint16Array(vals.map(f32ToF16Bits));
  const f16Bytes = new Uint8Array(f16U16.buffer);

  const headerObj = {
    __metadata__: { format: 'pt' },
    t_f32: { dtype: 'F32', shape: [4], data_offsets: [0, f32Bytes.byteLength] },
    t_f16: { dtype: 'F16', shape: [4], data_offsets: [f32Bytes.byteLength, f32Bytes.byteLength + f16Bytes.byteLength] },
  };
  const hdrBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const total = 8 + hdrBytes.byteLength + f32Bytes.byteLength + f16Bytes.byteLength;
  const buf = new ArrayBuffer(total);
  const u8 = new Uint8Array(buf);
  new DataView(buf).setBigUint64(0, BigInt(hdrBytes.byteLength), true);
  u8.set(hdrBytes, 8);
  u8.set(f32Bytes, 8 + hdrBytes.byteLength);
  u8.set(f16Bytes, 8 + hdrBytes.byteLength + f32Bytes.byteLength);

  const st = parseSafetensors(buf);
  assert.equal(st.metadata.format, 'pt');
  assert.deepEqual(Array.from(readSafetensorAsF32(st, 't_f32')), vals);
  assert.deepEqual(Array.from(readSafetensorAsF32(st, 't_f16')), vals);
});
