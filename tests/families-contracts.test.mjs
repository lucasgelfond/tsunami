import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  ActivationKind,
  AttentionGateKind,
  BlockAttention,
  DraftVariant,
  OperatorKind,
  OutputFormKind,
  RotaryLayout,
} from '../src/families/contracts.ts';
import { recognizeDecoder, recognizeDraft } from '../src/families/registry.ts';

function readGgufPrefix(filePath, maxBytes = 16 * 1024 * 1024) {
  const fd = fs.openSync(filePath, 'r');
  try {
    const buf = Buffer.alloc(maxBytes);
    const n = fs.readSync(fd, buf, 0, maxBytes, 0);
    return new Uint8Array(buf.buffer, 0, n);
  } finally {
    fs.closeSync(fd);
  }
}

/**
 * Builds a valid GGUF v3 binary header buffer (little-endian) that Magnitude's
 * real `magnitude_artifacts::gguf::read_header` + `FAMILIES` registry parses directly.
 */
function buildSyntheticGgufHeader(kvs, tensors) {
  const enc = new TextEncoder();
  const chunks = [];
  const pushU32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); chunks.push(b); };
  const pushU64 = (v) => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); chunks.push(b); };
  const pushF32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setFloat32(0, v, true); chunks.push(b); };
  const pushBool = (v) => { chunks.push(new Uint8Array([v ? 1 : 0])); };
  const pushStr = (s) => { const b = enc.encode(s); pushU64(b.length); chunks.push(b); };

  chunks.push(enc.encode('GGUF'));
  pushU32(3); // version
  pushU64(tensors.length);
  pushU64(kvs.length);

  for (const { key, type, value } of kvs) {
    pushStr(key);
    if (type === 'str') { pushU32(8); pushStr(value); }
    else if (type === 'u32') { pushU32(4); pushU32(value); }
    else if (type === 'f32') { pushU32(6); pushF32(value); }
    else if (type === 'bool') { pushU32(7); pushBool(value); }
    else if (type === 'arr_u32') {
      pushU32(9); pushU32(4); pushU64(value.length);
      for (const x of value) pushU32(x);
    }
  }

  let relOff = 0;
  for (const t of tensors) {
    pushStr(t.name);
    pushU32(t.dims.length);
    for (const d of t.dims) pushU64(d);
    pushU32(t.ggmlType ?? 0); // 0 = F32
    pushU64(relOff);
    const elems = t.dims.reduce((a, b) => a * b, 1);
    const bytes = Math.ceil((elems * 4) / 32) * 32;
    relOff += bytes;
  }

  const totalLen = chunks.reduce((s, c) => s + c.length, 0);
  const aligned = Math.ceil(totalLen / 32) * 32;
  const out = new Uint8Array(aligned);
  let p = 0;
  for (const c of chunks) { out.set(c, p); p += c.length; }
  return out;
}

function llamaLayerTensors(l, { hidden, nHeads, nKvHeads, headDim, inter }) {
  const p = `blk.${l}`;
  return [
    { name: `${p}.attn_norm.weight`, dims: [hidden] },
    { name: `${p}.attn_q.weight`, dims: [hidden, nHeads * headDim] },
    { name: `${p}.attn_k.weight`, dims: [hidden, nKvHeads * headDim] },
    { name: `${p}.attn_v.weight`, dims: [hidden, nKvHeads * headDim] },
    { name: `${p}.attn_output.weight`, dims: [nHeads * headDim, hidden] },
    { name: `${p}.ffn_norm.weight`, dims: [hidden] },
    { name: `${p}.ffn_gate.weight`, dims: [hidden, inter] },
    { name: `${p}.ffn_up.weight`, dims: [hidden, inter] },
    { name: `${p}.ffn_down.weight`, dims: [inter, hidden] },
  ];
}

test('recognizeDecoder via Magnitude WASM recognizes Llama + Nanbeige looped schedule (num_loops=2) & Interleaved RoPE', async () => {
  const hidden = 256, nHeads = 4, nKvHeads = 2, headDim = 64, inter = 512, vocab = 1024;
  const header = buildSyntheticGgufHeader(
    [
      { key: 'general.architecture', type: 'str', value: 'nanbeige' },
      { key: 'nanbeige.block_count', type: 'u32', value: 1 },
      { key: 'nanbeige.num_loops', type: 'u32', value: 2 },
      { key: 'nanbeige.skip_loop_final_norm', type: 'bool', value: false },
      { key: 'nanbeige.context_length', type: 'u32', value: 4096 },
      { key: 'nanbeige.embedding_length', type: 'u32', value: hidden },
      { key: 'nanbeige.feed_forward_length', type: 'u32', value: inter },
      { key: 'nanbeige.attention.head_count', type: 'u32', value: nHeads },
      { key: 'nanbeige.attention.head_count_kv', type: 'u32', value: nKvHeads },
      { key: 'nanbeige.attention.key_length', type: 'u32', value: headDim },
      { key: 'nanbeige.attention.value_length', type: 'u32', value: headDim },
      { key: 'nanbeige.attention.layer_norm_rms_epsilon', type: 'f32', value: 1e-5 },
      { key: 'nanbeige.rope.freq_base', type: 'f32', value: 1000000.0 },
      { key: 'nanbeige.rope.dimension_count', type: 'u32', value: headDim },
      { key: 'nanbeige.vocab_size', type: 'u32', value: vocab },
    ],
    [
      { name: 'token_embd.weight', dims: [hidden, vocab] },
      { name: 'output_norm.weight', dims: [hidden] },
      { name: 'output.weight', dims: [hidden, vocab] },
      ...llamaLayerTensors(0, { hidden, nHeads, nKvHeads, headDim, inter }),
    ],
  );

  const def = await recognizeDecoder(header);
  assert.equal(def.family, 'nanbeige');
  assert.equal(def.blocks.length, 1);
  assert.equal(def.loopSchedule.numLoops, 2);
  assert.equal(def.loopSchedule.skipLoopFinalNorm, false);
  assert.equal(def.exit.tiedEmbedding, false);
  const attn = def.blocks[0].sublayers[0].operator;
  assert.equal(attn.kind, OperatorKind.Attention);
  assert.equal(attn.rotary.layout, RotaryLayout.Interleaved);
  assert.ok(Array.isArray(attn.rotary.invFreqs) && attn.rotary.invFreqs.length === headDim / 2);
  assert.equal(def.blocks[0].sublayers[1].operator.activation, ActivationKind.Silu);
});

test('recognizeDecoder via Magnitude WASM recognizes real LFM 3 1.7B (ShortConv + Attention + PerHeadSigmoid gate + PostNorm)', async (t) => {
  const p = new URL('../web/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf', import.meta.url).pathname;
  if (!fs.existsSync(p)) return t.skip('LFM3 GGUF not downloaded locally');

  const def = await recognizeDecoder(readGgufPrefix(p));
  assert.equal(def.family, 'lfm3');
  assert.equal(def.blocks.length, 24);
  assert.equal(def.dimensions.hidden, 2048);
  assert.equal(def.dimensions.vocab, 128000);
  assert.equal(def.exit.tiedEmbedding, true);
  assert.equal(def.blocks[0].sublayers[0].operator.kind, OperatorKind.ShortConv);
  assert.equal(def.blocks[0].sublayers[0].operator.kernelWidth, 7);
  assert.equal(def.blocks[0].sublayers[0].output.kind, OutputFormKind.PostNormAddResidual);
  const attn = def.blocks[2].sublayers[0].operator;
  assert.equal(attn.kind, OperatorKind.Attention);
  assert.equal(attn.gate, AttentionGateKind.PerHeadSigmoid);
  assert.equal(attn.rotary.layout, RotaryLayout.Neox);
  assert.ok(attn.qNorm && attn.kNorm);
});

test('recognizeDecoder via Magnitude WASM recognizes real Nanbeige 4.3 3B (22 physical x 2 loops = 44 layers)', async (t) => {
  const p = new URL('../web/models/nanbeige/Nanbeige4.3-3B-Q4_K_M.gguf', import.meta.url).pathname;
  if (!fs.existsSync(p)) return t.skip('Nanbeige GGUF not downloaded locally');

  const def = await recognizeDecoder(readGgufPrefix(p));
  assert.equal(def.family, 'nanbeige');
  assert.equal(def.blocks.length, 22);
  assert.equal(def.loopSchedule.numLoops, 2);
  assert.equal(def.loopSchedule.skipLoopFinalNorm, false);
  assert.equal(def.dimensions.hidden, 3072);
  assert.equal(def.dimensions.vocab, 166144);
  assert.equal(def.exit.tiedEmbedding, false);
});

test('recognizeDraft supports safetensors DFlash2 contracts against Magnitude DecoderContract', async () => {
  const hidden = 512, nHeads = 4, nKvHeads = 2, headDim = 128, inter = 1024, vocab = 1024;
  const header = buildSyntheticGgufHeader(
    [
      { key: 'general.architecture', type: 'str', value: 'llama' },
      { key: 'llama.block_count', type: 'u32', value: 1 },
      { key: 'llama.context_length', type: 'u32', value: 4096 },
      { key: 'llama.embedding_length', type: 'u32', value: hidden },
      { key: 'llama.feed_forward_length', type: 'u32', value: inter },
      { key: 'llama.attention.head_count', type: 'u32', value: nHeads },
      { key: 'llama.attention.head_count_kv', type: 'u32', value: nKvHeads },
      { key: 'llama.attention.key_length', type: 'u32', value: headDim },
      { key: 'llama.attention.value_length', type: 'u32', value: headDim },
      { key: 'llama.attention.layer_norm_rms_epsilon', type: 'f32', value: 1e-5 },
      { key: 'llama.rope.freq_base', type: 'f32', value: 1000000.0 },
      { key: 'llama.rope.dimension_count', type: 'u32', value: headDim },
      { key: 'llama.vocab_size', type: 'u32', value: vocab },
    ],
    [
      { name: 'token_embd.weight', dims: [hidden, vocab] },
      { name: 'output_norm.weight', dims: [hidden] },
      { name: 'output.weight', dims: [hidden, vocab] },
      ...llamaLayerTensors(0, { hidden, nHeads, nKvHeads, headDim, inter }),
    ],
  );
  const target = await recognizeDecoder(header);

  const stTensors = new Map([
    ['fc.weight', { shape: [512, 2560] }],
    ['hidden_norm.weight', { shape: [512] }],
    ['norm.weight', { shape: [512] }],
    ['layers.0.input_layernorm.weight', { shape: [512] }],
    ['layers.0.post_attention_layernorm.weight', { shape: [512] }],
    ['layers.0.self_attn.q_proj.weight', { shape: [512, 512] }],
    ['layers.0.self_attn.k_proj.weight', { shape: [256, 512] }],
    ['layers.0.self_attn.v_proj.weight', { shape: [256, 512] }],
    ['layers.0.self_attn.o_proj.weight', { shape: [512, 512] }],
    ['layers.0.self_attn.q_norm.weight', { shape: [128] }],
    ['layers.0.self_attn.k_norm.weight', { shape: [128] }],
    ['layers.0.mlp.gate_proj.weight', { shape: [1024, 512] }],
    ['layers.0.mlp.up_proj.weight', { shape: [1024, 512] }],
    ['layers.0.mlp.down_proj.weight', { shape: [512, 1024] }],
    ['layers.0.attention_conv.base_kernel', { shape: [2, 2, 512] }],
    ['layers.0.attention_conv.kernel_projection.weight', { shape: [128, 512] }],
    ['layers.0.mlp_conv.base_kernel', { shape: [2, 2, 512] }],
    ['layers.0.mlp_conv.kernel_projection.weight', { shape: [128, 512] }],
    ['candidate_selector.hidden_projection.weight', { shape: [64, 512] }],
    ['candidate_selector.predecessor_codebook', { shape: [vocab, 64] }],
    ['candidate_selector.successor_codebook', { shape: [vocab, 64] }],
  ]);
  const dflash2 = await recognizeDraft({ tensors: stTensors, metadata: {} }, target, { selectorTopK: 32, causalBlock: [true] });
  assert.equal(dflash2.method.variant, DraftVariant.DFlash2);
  assert.equal(dflash2.method.selector.rank, 64);
  assert.equal(dflash2.method.selector.topK, 32);
  assert.equal(dflash2.convolutions.kernel, 2);
  assert.equal(dflash2.blockAttention[0], BlockAttention.Causal);
});
