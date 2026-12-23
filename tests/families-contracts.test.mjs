import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ActivationKind,
  AttentionGateKind,
  BlockAttention,
  DraftVariant,
  OperatorKind,
  OutputFormKind,
  RotaryLayout,
  validateDecoder,
  validateDraftDefinition,
} from '../src/families/contracts.ts';
import { recognizeDecoder, recognizeDraft } from '../src/families/registry.ts';

function mkMockGguf({ arch, nLayers, hidden, nHeads, nKvHeads, headDim, inter, metaExtra = {}, tensorList = [] }) {
  const tensors = new Map();
  tensors.set('token_embd.weight', { name: 'token_embd.weight', dims: [hidden, 32000], type: 8, offset: 0 });
  tensors.set('output_norm.weight', { name: 'output_norm.weight', dims: [hidden], type: 0, offset: 0 });
  for (const t of tensorList) tensors.set(t.name, { type: 2, offset: 0, ...t });
  return {
    version: 3,
    meta: {
      'general.architecture': arch,
      [`${arch}.block_count`]: nLayers,
      [`${arch}.embedding_length`]: hidden,
      [`${arch}.attention.head_count`]: nHeads,
      [`${arch}.attention.head_count_kv`]: nKvHeads,
      [`${arch}.attention.key_length`]: headDim,
      [`${arch}.feed_forward_length`]: inter,
      ...metaExtra,
    },
    config: {
      arch,
      nLayers,
      hidden,
      inter,
      interPerLayer: null,
      nHeads,
      nKvHeads,
      nKvHeadsPerLayer: null,
      slidingWindowPattern: metaExtra[`${arch}.attention.sliding_window_pattern`] || null,
      slidingWindow: metaExtra[`${arch}.attention.sliding_window`] || 0,
      ropeThetaSwa: metaExtra[`${arch}.rope.freq_base_swa`] || 10000.0,
      shortconvLCache: metaExtra[`${arch}.shortconv.l_cache`] || 0,
      headDim,
      valueHeadDim: headDim,
      rmsEps: 1e-6,
      ropeTheta: metaExtra[`${arch}.rope.freq_base`] || 1000000.0,
      bosId: 1,
      eosId: 2,
      vocabSize: 32000,
    },
    tensors,
  };
}

function addDenseAttnLayer(list, l, { hidden, nHeads, nKvHeads, headDim, inter, qkvBias = false, qkNorm = false, postNorm = false, gate = false }) {
  const p = `blk.${l}`;
  list.push(
    { name: `${p}.attn_norm.weight`, dims: [hidden] },
    { name: `${p}.attn_q.weight`, dims: [hidden, nHeads * headDim] },
    { name: `${p}.attn_k.weight`, dims: [hidden, nKvHeads * headDim] },
    { name: `${p}.attn_v.weight`, dims: [hidden, nKvHeads * headDim] },
    { name: `${p}.attn_output.weight`, dims: [nHeads * headDim, hidden] },
    { name: `${p}.ffn_norm.weight`, dims: [hidden] },
    { name: `${p}.ffn_gate.weight`, dims: [hidden, inter] },
    { name: `${p}.ffn_up.weight`, dims: [hidden, inter] },
    { name: `${p}.ffn_down.weight`, dims: [inter, hidden] },
  );
  if (qkvBias) {
    list.push(
      { name: `${p}.attn_q.bias`, dims: [nHeads * headDim] },
      { name: `${p}.attn_k.bias`, dims: [nKvHeads * headDim] },
      { name: `${p}.attn_v.bias`, dims: [nKvHeads * headDim] },
    );
  }
  if (qkNorm) {
    list.push(
      { name: `${p}.attn_q_norm.weight`, dims: [headDim] },
      { name: `${p}.attn_k_norm.weight`, dims: [headDim] },
    );
  }
  if (postNorm) {
    list.push(
      { name: `${p}.post_attention_norm.weight`, dims: [hidden] },
      { name: `${p}.post_ffw_norm.weight`, dims: [hidden] },
    );
  }
  if (gate) list.push({ name: `${p}.attn_gate.weight`, dims: [hidden, nHeads] });
}

test('recognizeDecoder detects Qwen2.5 QKV biases, NEOX RoPE, and tied embeddings', () => {
  const tl = [];
  addDenseAttnLayer(tl, 0, { hidden: 896, nHeads: 14, nKvHeads: 2, headDim: 64, inter: 4864, qkvBias: true });
  const def = recognizeDecoder(mkMockGguf({ arch: 'qwen2', nLayers: 1, hidden: 896, nHeads: 14, nKvHeads: 2, headDim: 64, inter: 4864, tensorList: tl }));
  assert.equal(def.exit.tiedEmbedding, true);
  assert.equal(def.entry.scale, 1.0);
  const attn = def.blocks[0].sublayers[0].operator;
  assert.equal(attn.kind, OperatorKind.Attention);
  assert.equal(attn.rotary.layout, RotaryLayout.Neox);
  assert.equal(attn.headDim, 64);
  assert.equal(attn.bias.q, 'blk.0.attn_q.bias');
  assert.equal(attn.bias.output, null);
});

test('recognizeDecoder detects Gemma-3 GeGLU, sqrt(H) scale, SWA+Global dual theta, sandwich post-norms, QK-norm', () => {
  const tl = [];
  for (let l = 0; l < 6; l++) {
    addDenseAttnLayer(tl, l, { hidden: 1152, nHeads: 4, nKvHeads: 1, headDim: 256, inter: 6912, qkNorm: true, postNorm: true });
  }
  const def = recognizeDecoder(mkMockGguf({
    arch: 'gemma3', nLayers: 6, hidden: 1152, nHeads: 4, nKvHeads: 1, headDim: 256, inter: 6912,
    metaExtra: { 'gemma3.attention.sliding_window': 512, 'gemma3.rope.freq_base': 1000000, 'gemma3.rope.freq_base_swa': 10000 },
    tensorList: tl,
  }));
  assert.ok(Math.abs(def.entry.scale - Math.sqrt(1152)) < 1e-6);
  // Layer 0..4 are SWA (window=512, theta=10000); layer 5 is global (window=0, theta=1000000)
  assert.equal(def.blocks[0].sublayers[0].operator.window, 512);
  assert.equal(def.blocks[0].sublayers[0].operator.rotary.theta, 10000);
  assert.equal(def.blocks[5].sublayers[0].operator.window, 0);
  assert.equal(def.blocks[5].sublayers[0].operator.rotary.theta, 1000000);
  assert.equal(def.blocks[0].sublayers[0].output.kind, OutputFormKind.PostNormAddResidual);
  assert.equal(def.blocks[0].sublayers[1].operator.activation, ActivationKind.GeluTanh);
});

test('recognizeDecoder detects Nanbeige looped schedule (num_loops=2), Interleaved RoPE, and untied LM head', () => {
  const tl = [{ name: 'output.weight', dims: [2560, 32000] }];
  addDenseAttnLayer(tl, 0, { hidden: 2560, nHeads: 20, nKvHeads: 4, headDim: 128, inter: 6912 });
  const def = recognizeDecoder(mkMockGguf({
    arch: 'nanbeige', nLayers: 1, hidden: 2560, nHeads: 20, nKvHeads: 4, headDim: 128, inter: 6912,
    metaExtra: { 'nanbeige.num_loops': 2, 'nanbeige.skip_loop_final_norm': false },
    tensorList: tl,
  }));
  assert.equal(def.loopSchedule.numLoops, 2);
  assert.equal(def.exit.tiedEmbedding, false);
  assert.equal(def.blocks[0].sublayers[0].operator.rotary.layout, RotaryLayout.Interleaved);
});

test('recognizeDecoder detects Hybrid ShortConv + RoutedFfn (MoE) + Shared Expert + PerHeadSigmoid gate', () => {
  const tl = [
    // Layer 0: ShortConv + RoutedFfn (8 experts, top-2, shared expert)
    { name: 'blk.0.attn_norm.weight', dims: [1024] },
    { name: 'blk.0.shortconv.in_proj.weight', dims: [1024, 3072] },
    { name: 'blk.0.shortconv.conv.weight', dims: [7, 1024] },
    { name: 'blk.0.shortconv.out_proj.weight', dims: [1024, 1024] },
    { name: 'blk.0.ffn_norm.weight', dims: [1024] },
    { name: 'blk.0.ffn_gate_inp.weight', dims: [1024, 8] },
    { name: 'blk.0.ffn_gate_exps.weight', dims: [1024, 512, 8] },
    { name: 'blk.0.ffn_up_exps.weight', dims: [1024, 512, 8] },
    { name: 'blk.0.ffn_down_exps.weight', dims: [512, 1024, 8] },
    { name: 'blk.0.ffn_gate_shexp.weight', dims: [1024, 256] },
    { name: 'blk.0.ffn_up_shexp.weight', dims: [1024, 256] },
    { name: 'blk.0.ffn_down_shexp.weight', dims: [256, 1024] },
  ];
  addDenseAttnLayer(tl, 1, { hidden: 1024, nHeads: 8, nKvHeads: 2, headDim: 128, inter: 2048, gate: true });
  const def = recognizeDecoder(mkMockGguf({
    arch: 'lfm3', nLayers: 2, hidden: 1024, nHeads: 8, nKvHeads: 2, headDim: 128, inter: 2048,
    metaExtra: { 'lfm3.expert_count': 8, 'lfm3.expert_used_count': 2 },
    tensorList: tl,
  }));
  assert.equal(def.blocks[0].sublayers[0].operator.kind, OperatorKind.ShortConv);
  assert.equal(def.blocks[0].sublayers[0].operator.kernelWidth, 7);
  const moe = def.blocks[0].sublayers[1].operator;
  assert.equal(moe.kind, OperatorKind.RoutedFfn);
  assert.equal(moe.numExperts, 8);
  assert.equal(moe.topK, 2);
  assert.equal(moe.sharedExpert.inter, 256);
  assert.equal(def.blocks[1].sublayers[0].operator.gate, AttentionGateKind.PerHeadSigmoid);
});

test('recognizeDraft supports both safetensors DFlash2 and GGUF DFlash contracts', () => {
  const tl = [];
  addDenseAttnLayer(tl, 0, { hidden: 512, nHeads: 4, nKvHeads: 2, headDim: 128, inter: 1024 });
  const target = recognizeDecoder(mkMockGguf({ arch: 'lfm3', nLayers: 1, hidden: 512, nHeads: 4, nKvHeads: 2, headDim: 128, inter: 1024, tensorList: tl }));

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
    ['candidate_selector.predecessor_codebook', { shape: [32000, 64] }],
    ['candidate_selector.successor_codebook', { shape: [32000, 64] }],
  ]);
  const dflash2 = recognizeDraft({ tensors: stTensors, metadata: {} }, target, { selectorTopK: 32, causalBlock: [true] });
  assert.equal(dflash2.method.variant, DraftVariant.DFlash2);
  assert.equal(dflash2.method.selector.rank, 64);
  assert.equal(dflash2.method.selector.topK, 32);
  assert.equal(dflash2.convolutions.kernel, 2);
  assert.equal(dflash2.blockAttention[0], BlockAttention.Causal);

  // Validation rejects mismatched hidden sizes
  assert.throws(() => validateDraftDefinition({ ...dflash2, dimensions: { ...dflash2.dimensions, hidden: 256 } }, target));
  assert.throws(() => validateDecoder({ ...target, blocks: [] }));
});
