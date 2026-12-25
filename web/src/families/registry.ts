// Magnitude-backed Family Registry for Tsunami.
//
// Target GGUF models and GGUF DFlash drafts are recognized by Magnitude's REAL
// Rust crates (`magnitude-family-registry` + `magnitude-family-dflash`) compiled
// to WebAssembly (`crates/tsunami-magnitude-wasm`). Zero hand-rolled model
// family heuristics are duplicated in TypeScript!
//
// Only HuggingFace `.safetensors` DFlash2 checkpoints (which HF distributes
// outside GGUF) use the lightweight safetensors tensor-inventory adapter below.

import {
  ActivationKind,
  AttentionGateKind,
  BlockAttention,
  BlockLayout,
  DraftFusionKind,
  DraftMaskKind,
  DraftVariant,
  OperatorKind,
  OutputFormKind,
  ResidualForm,
  RotaryLayout,
  validateDecoder,
  validateDraftDefinition,
  type ActivationKindType,
  type AttentionGateKindType,
  type BlockAttentionType,
  type DecoderBlock,
  type DecoderContract,
  type DecoderSublayer,
  type DraftConvolutionsSpec,
  type DraftConvLayerSpec,
  type DraftDefinition,
  type DraftMethodSpec,
  type NormSpec,
  type OutputFormSpec,
  type RotaryLayoutType,
} from './contracts.ts';
import type { GgufArtifact, SafetensorsArtifact } from '../core/gguf.ts';
import {
  inspectDecoderWithMagnitude,
  inspectDecoderWithMagnitudeSync,
  inspectDflashWithMagnitude,
  type MagnitudeInspectedDecoder,
  type MagnitudeInspectedDraft,
} from '../core/magnitude-wasm.ts';

export type TensorArtifact = GgufArtifact | SafetensorsArtifact;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type AnyObj = Record<string, any>;

function mapActivation(act: unknown): ActivationKindType {
  const s = String(act || 'Silu');
  if (s === 'GeluTanh' || s === 'GeluApproximate') return ActivationKind.GeluTanh;
  if (s === 'Gelu' || s === 'GeluExact') return ActivationKind.Gelu;
  if (s === 'Relu2' || s === 'ReluSquared') return ActivationKind.Relu2;
  return ActivationKind.Silu;
}

function mapRmsNorm(raw: AnyObj | null | undefined): NormSpec {
  const inner = raw?.Rms ?? raw;
  if (!inner?.weight?.name) {
    throw new Error(`Unsupported Magnitude norm spec: ${JSON.stringify(raw)}`);
  }
  return {
    weight: String(inner.weight.name),
    epsilon: Number(inner.epsilon ?? 1e-5),
  };
}

function mapOptionalRmsNorm(raw: AnyObj | string | null | undefined): NormSpec | null {
  if (!raw || raw === 'None') return null;
  if (typeof raw === 'object' && raw.Rms) return mapRmsNorm(raw.Rms);
  return null;
}

function mapOutputForm(raw: AnyObj | string | null | undefined): OutputFormSpec {
  if (!raw || raw === 'Residual') return { kind: OutputFormKind.AddResidual };
  if (typeof raw === 'object' && raw.PostNorm) {
    return {
      kind: OutputFormKind.PostNormAddResidual,
      norm: mapRmsNorm(raw.PostNorm),
    };
  }
  if (typeof raw === 'object' && raw.ScaledPostNorm) {
    return {
      kind: OutputFormKind.ScaledPostNorm,
      norm: mapRmsNorm(raw.ScaledPostNorm.norm),
    };
  }
  return { kind: OutputFormKind.AddResidual };
}

function hasPermuteRows(weightDesc: AnyObj | null | undefined): boolean {
  const transforms: unknown[] = Array.isArray(weightDesc?.transforms) ? weightDesc.transforms : [];
  return transforms.some((t) => typeof t === 'object' && t !== null && 'PermuteRows' in t);
}

function adaptSublayer(sub: AnyObj): DecoderSublayer | null {
  const norm = mapRmsNorm(sub.input);
  const output = mapOutputForm(sub.output);
  const opWrap = sub.op as AnyObj;
  if (!opWrap || typeof opWrap !== 'object') return null;

  if (opWrap.ShortConv) {
    const sc = opWrap.ShortConv;
    return {
      norm,
      operator: {
        kind: OperatorKind.ShortConv,
        kernelWidth: Number(sc.width),
        weights: {
          inProj: String(sc.input_gate.name),
          conv: String(sc.convolution.name),
          outProj: String(sc.output.name),
        },
        bias: null,
      },
      output,
    };
  }

  if (opWrap.Attention) {
    const attn = opWrap.Attention;
    const heads = Number(attn.heads);
    const kvHeads = Number(attn.kv_heads);
    const headDim = Number(attn.width);
    const scale = Number(attn.scale ?? (1.0 / Math.sqrt(headDim)));

    const qDesc = attn.query?.Full ?? attn.query?.Gated ?? attn.query;
    const qWeight = String(qDesc.name);
    const outDesc = attn.output?.Full ?? attn.output;
    const outWeight = String(outDesc.name);

    const hist0 = Array.isArray(attn.history) ? attn.history[0] : null;
    const ownProj = hist0?.rows?.Own?.Projected ?? hist0?.rows?.Projected ?? null;
    if (!ownProj?.key?.name) {
      throw new Error('Attention history source missing projected key weight');
    }
    const kWeight = String(ownProj.key.name);
    const vWeight = String(ownProj.value?.Projected?.name ?? ownProj.value?.name ?? kWeight);
    const window = Number(hist0?.window?.Sliding ?? 0);

    let gateKind: AttentionGateKindType = AttentionGateKind.None;
    let gateWeight: string | null = null;
    if (attn.gate && attn.gate !== 'None') {
      if (attn.gate.Separate) {
        gateKind = AttentionGateKind.PerHeadSigmoid;
        gateWeight = String(attn.gate.Separate.weight.name);
      } else if (attn.gate.Interleaved || attn.gate.QueryInterleaved) {
        gateKind = AttentionGateKind.InterleavedSigmoid;
      }
    }

    const qNorm = mapOptionalRmsNorm(attn.query_norm);
    const kNorm = mapOptionalRmsNorm(ownProj.key_norm);
    const sinks = attn.sinks && attn.sinks !== 'None'
      ? String(attn.sinks.Learned?.weight?.name ?? attn.sinks.weight?.name ?? '') || null
      : null;

    // Extract exact precomputed RoPE inverse-frequency table emitted by Magnitude!
    const rotTable = attn.rotary?.Table;
    const pairs: Array<{ frequency: number; amplitude?: number }> = Array.isArray(rotTable?.pairs)
      ? rotTable.pairs
      : [];
    const invFreqs = pairs.length > 0 ? pairs.map((p) => Number(p.frequency)) : null;
    const rotPairs = pairs.length > 0 ? pairs.length : (headDim >> 1);
    const theta = pairs.length >= 2 && pairs[1].frequency > 0
      ? Math.pow(pairs[0].frequency / pairs[1].frequency, rotPairs)
      : 10000.0;
    // Magnitude's `llama` family attaches `PermuteRows` when GGUF stores Interleaved pairs;
    // NEOX families (lfm2/qwen/gemma) leave weights unpermuted in HalfSplit order.
    const layout: RotaryLayoutType = hasPermuteRows(qDesc)
      ? RotaryLayout.Interleaved
      : (rotTable?.layout?.pairs === 'Adjacent' ? RotaryLayout.Interleaved : RotaryLayout.Neox);

    return {
      norm,
      operator: {
        kind: OperatorKind.Attention,
        heads,
        kvHeads,
        headDim,
        scale,
        window,
        softcap: Number(attn.softcap ?? 0),
        gate: gateKind,
        rotary: {
          theta,
          rotPairs,
          layout,
          scaling: null,
          invFreqs,
        },
        qNorm,
        kNorm,
        sinks,
        weights: {
          q: qWeight,
          k: kWeight,
          v: vWeight,
          output: outWeight,
          gate: gateWeight,
        },
        bias: null,
      },
      output,
    };
  }

  if (opWrap.DenseFfn) {
    const ffn = opWrap.DenseFfn;
    const isGated = Boolean(ffn.up?.Gated);
    const upSpec = isGated ? ffn.up.Gated : (ffn.up?.Plain ?? ffn.up);
    return {
      norm,
      operator: {
        kind: OperatorKind.DenseFfn,
        inter: Number(ffn.intermediate),
        activation: mapActivation(upSpec.activation),
        gated: isGated,
        weights: {
          gate: isGated ? String(upSpec.gate.name) : null,
          up: String(upSpec.up.name),
          down: String(ffn.down.name),
        },
        bias: null,
      },
      output,
    };
  }

  if (opWrap.RoutedFfn) {
    const moe = opWrap.RoutedFfn;
    const expUp = moe.expert_up?.Gated ?? moe.expert_up;
    const router = moe.router ?? {};
    const scoreFn = String(router.score_function ?? 'Softmax') === 'Sigmoid' ? 'Sigmoid' : 'Softmax';
    const normalizeWeights = router.normalization !== 'None';
    let sharedExpert: {
      inter: number;
      gate: string;
      up: string;
      down: string;
      sharedGate?: string | null;
    } | null = null;
    if (moe.shared) {
      const shFfn = moe.shared.ffn ?? moe.shared;
      const shUp = shFfn.up?.Gated ?? shFfn.up;
      sharedExpert = {
        inter: Number(shFfn.intermediate),
        gate: String(shUp.gate.name),
        up: String(shUp.up.name),
        down: String(shFfn.down.name),
        sharedGate: moe.shared.gate?.weight?.name ? String(moe.shared.gate.weight.name) : null,
      };
    }
    return {
      norm,
      operator: {
        kind: OperatorKind.RoutedFfn,
        inter: Number(moe.intermediate),
        numExperts: Number(moe.experts),
        topK: Number(moe.selected),
        activation: mapActivation(expUp.activation),
        normalizeWeights,
        scoreFunction: scoreFn,
        weights: {
          router: String(router.weight?.name ?? router.gate?.name),
          routerBias: router.selection_bias?.name ? String(router.selection_bias.name) : null,
          gateExps: String(expUp.gate.name),
          upExps: String(expUp.up.name),
          downExps: String(moe.expert_down.name),
        },
        sharedExpert,
      },
      output,
    };
  }

  return null;
}

/**
 * Adapts a raw `MagnitudeInspectedDecoder` (returned by `magnitude-family-registry`
 * in WASM) into Tsunami's `DecoderContract` executed by WebGPU / WebNN backends.
 */
export function adaptMagnitudeDecoder(inspected: MagnitudeInspectedDecoder): DecoderContract {
  const def = inspected.definition as AnyObj;
  const dec = def.decoder as AnyObj;
  const meta = inspected.metadata || {};
  const arch = (inspected.architecture || inspected.family || 'llama').toLowerCase();

  const hidden = Number(dec.hidden);
  const vocab = Number(dec.vocabulary);
  const rawBlocks: AnyObj[] = Array.isArray(dec.blocks) ? dec.blocks : [];

  // Magnitude's `llama` family unrolls looped blocks (`num_loops > 1`) into repeated
  // block copies referencing the same physical tensor names. Fold back into Tsunami's
  // `loopSchedule` so the WebGPU executor uploads each physical weight matrix once.
  const declaredLoops = Number(meta[`${arch}.num_loops`] ?? 1);
  const numLoops = declaredLoops > 1 && rawBlocks.length % declaredLoops === 0 ? declaredLoops : 1;
  const physicalCount = Math.floor(rawBlocks.length / numLoops);
  const skipLoopFinalNorm = Boolean(meta[`${arch}.skip_loop_final_norm`] ?? false);

  let nHeads = 0;
  let maxKvHeads = 0;
  let headDim = 0;
  const blocks: DecoderBlock[] = [];

  for (let i = 0; i < physicalCount; i++) {
    const rawSubs: AnyObj[] = Array.isArray(rawBlocks[i].sublayers) ? rawBlocks[i].sublayers : [];
    const sublayers: DecoderSublayer[] = [];
    for (const s of rawSubs) {
      const adapted = adaptSublayer(s);
      if (!adapted) continue;
      if (adapted.operator.kind === OperatorKind.Attention) {
        nHeads = Math.max(nHeads, adapted.operator.heads);
        maxKvHeads = Math.max(maxKvHeads, adapted.operator.kvHeads);
        headDim = Math.max(headDim, adapted.operator.headDim);
      }
      sublayers.push(adapted);
    }
    blocks.push({ index: i, sublayers });
  }

  let entryScale = 1.0;
  if (dec.entry?.scale === 'SqrtHidden') entryScale = Math.sqrt(hidden);
  else if (typeof dec.entry?.scale === 'object' && dec.entry.scale?.Factor !== undefined) {
    entryScale = Number(dec.entry.scale.Factor);
  } else if (typeof dec.entry?.scale === 'number') {
    entryScale = dec.entry.scale;
  }

  const embName = String(dec.entry.embedding.name);
  const outName = String(dec.exit.output.name);

  return validateDecoder({
    family: arch,
    magnitudeDefinition: inspected.definition,
    residual: ResidualForm.Single,
    dimensions: {
      hidden,
      vocab,
      nHeads,
      maxKvHeads: maxKvHeads || nHeads,
      headDim: headDim || Math.floor(hidden / Math.max(1, nHeads)),
    },
    entry: {
      embedding: embName,
      scale: entryScale,
    },
    blocks,
    loopSchedule: {
      numLoops,
      skipLoopFinalNorm,
    },
    exit: {
      norm: mapRmsNorm(dec.exit.norm),
      projection: outName,
      tiedEmbedding: outName === embName,
      softcap: Number(dec.exit.softcap ?? 0),
    },
  });
}

/**
 * Recognizes ANY GGUF decoder using Magnitude's real `magnitude-family-registry`
 * compiled to WebAssembly (`crates/tsunami-magnitude-wasm`).
 */
export async function recognizeDecoder(gguf: GgufArtifact | Uint8Array): Promise<DecoderContract> {
  const inspected = await inspectDecoderWithMagnitude(gguf);
  return adaptMagnitudeDecoder(inspected);
}

/**
 * Synchronous variant of `recognizeDecoder` (requires `await initMagnitudeWasm()` first).
 */
export function recognizeDecoderSync(gguf: GgufArtifact | Uint8Array): DecoderContract {
  const inspected = inspectDecoderWithMagnitudeSync(gguf);
  return adaptMagnitudeDecoder(inspected);
}

export interface RecognizeDraftOverrides {
  taps?: number[];
  maskTokenId?: number;
  rmsEps?: number;
  ropeTheta?: number;
  rotaryLayout?: RotaryLayoutType;
  blockSize?: number;
  causalBlock?: boolean | boolean[];
  selectorTopK?: number;
}

function adaptMagnitudeDraft(
  inspected: MagnitudeInspectedDraft,
  targetDecoder: DecoderContract | null,
): DraftDefinition {
  const d = inspected.definition as AnyObj;
  const hidden = Number(d.hidden);
  const rawBlocks: AnyObj[] = Array.isArray(d.blocks) ? d.blocks : [];
  const blocks: DecoderBlock[] = [];
  let nHeads = 0;
  let nKvHeads = 0;
  let headDim = 0;
  let inter = 0;

  for (let i = 0; i < rawBlocks.length; i++) {
    const sublayers: DecoderSublayer[] = [];
    for (const s of (rawBlocks[i].sublayers || []) as AnyObj[]) {
      const adapted = adaptSublayer(s);
      if (!adapted) continue;
      if (adapted.operator.kind === OperatorKind.Attention) {
        nHeads = Math.max(nHeads, adapted.operator.heads);
        nKvHeads = Math.max(nKvHeads, adapted.operator.kvHeads);
        headDim = Math.max(headDim, adapted.operator.headDim);
      } else if (adapted.operator.kind === OperatorKind.DenseFfn) {
        inter = Math.max(inter, adapted.operator.inter);
      }
      sublayers.push(adapted);
    }
    blocks.push({ index: i, sublayers });
  }

  const taps: number[] = (d.taps || []).map((t: AnyObj) => Number(t.block ?? t.layer ?? t));
  const blockAttention: BlockAttentionType[] = (d.block_attention || []).map((ba: unknown) =>
    String(ba) === 'Causal' ? BlockAttention.Causal : BlockAttention.Bidirectional,
  );

  let convolutions: DraftConvolutionsSpec | null = null;
  if (d.convolutions) {
    convolutions = {
      kernel: Number(d.convolutions.kernel),
      group: Number(d.convolutions.group),
      layers: (d.convolutions.layers || []).map((l: AnyObj) => ({
        attention: {
          base: String(l.attention.base.name),
          projection: String(l.attention.projection.name),
        },
        feedForward: {
          base: String(l.feed_forward.base.name),
          projection: String(l.feed_forward.projection.name),
        },
      })),
    };
  }

  let method: DraftMethodSpec = { variant: DraftVariant.DFlash };
  if (d.method?.DFlash2?.selector) {
    const sel = d.method.DFlash2.selector;
    method = {
      variant: DraftVariant.DFlash2,
      selector: {
        rank: Number(sel.rank),
        topK: Number(sel.top_k ?? 16),
        hidden: String(sel.hidden.name),
        predecessor: String(sel.predecessor.name),
        successor: String(sel.successor.name),
      },
    };
  }

  const fusionLin = d.fusion?.Linear ?? d.fusion;
  const maskId = Number(d.mask?.Token ?? d.mask?.id ?? 0);

  return validateDraftDefinition({
    method,
    format: 'gguf',
    dimensions: { hidden, inter, nHeads, nKvHeads, headDim },
    taps,
    fusion: {
      kind: DraftFusionKind.Linear,
      projection: String(fusionLin.projection.name),
      norm: mapRmsNorm(fusionLin.norm),
    },
    embedding: 'Target',
    output: null,
    residual: ResidualForm.Single,
    blocks,
    blockAttention: blockAttention.length === blocks.length
      ? blockAttention
      : blocks.map(() => BlockAttention.Bidirectional),
    convolutions,
    outputNorm: mapRmsNorm(d.output_norm),
    blockSize: Number(d.block_size),
    mask: { kind: DraftMaskKind.Token, id: maskId },
    layout: BlockLayout.MaskSlots,
  }, targetDecoder);
}

// --- Lightweight Safetensors DFlash2 header reader (HF checkpoints shipped as .safetensors) ---

interface TensorLike {
  shape?: number[];
  dims?: number[];
}

function hasTensor(container: TensorArtifact, name: string): boolean {
  return Boolean(container?.tensors?.has(name));
}

function tensorShape(container: TensorArtifact, name: string): number[] {
  const info = container.tensors.get(name) as TensorLike | undefined;
  const shape = info?.shape || info?.dims;
  if (!shape) throw new Error(`Missing draft tensor: ${name}`);
  return shape;
}

function recognizeSafetensorsDraft(
  artifact: SafetensorsArtifact,
  targetDecoder: DecoderContract | null,
  overrides: RecognizeDraftOverrides,
): DraftDefinition {
  const meta = (artifact.metadata || {}) as Record<string, unknown>;
  const fcName = 'fc.weight';
  const fcShape = tensorShape(artifact, fcName);
  const hidden = fcShape[0];
  const nTaps = Math.round(fcShape[1] / hidden);

  let nLayers = 0;
  while (
    hasTensor(artifact, `layers.${nLayers}.self_attn.q_proj.weight`)
    || hasTensor(artifact, `layers.${nLayers}.self_attn.wq.weight`)
  ) {
    nLayers++;
  }
  if (nLayers === 0) throw new Error('Unrecognized safetensors draft artifact: no layers.0.self_attn weights');

  const layerPfx = (l: number): string => `layers.${l}`;
  const inNormSuffix = hasTensor(artifact, 'layers.0.input_layernorm.weight')
    ? 'input_layernorm.weight' : 'operator_norm.weight';
  const postNormSuffix = hasTensor(artifact, 'layers.0.post_attention_layernorm.weight')
    ? 'post_attention_layernorm.weight' : 'ffn_norm.weight';
  const usesWqkvo = hasTensor(artifact, 'layers.0.self_attn.wq.weight');
  const qSuffix = usesWqkvo ? 'self_attn.wq.weight' : 'self_attn.q_proj.weight';
  const kSuffix = usesWqkvo ? 'self_attn.wk.weight' : 'self_attn.k_proj.weight';
  const vSuffix = usesWqkvo ? 'self_attn.wv.weight' : 'self_attn.v_proj.weight';
  const outProjSuffix = usesWqkvo
    ? 'self_attn.wo.weight'
    : (hasTensor(artifact, 'layers.0.self_attn.out_proj.weight')
      ? 'self_attn.out_proj.weight'
      : 'self_attn.o_proj.weight');
  const qNormSuffix = hasTensor(artifact, 'layers.0.self_attn.q_layernorm.weight')
    ? 'self_attn.q_layernorm.weight'
    : (hasTensor(artifact, 'layers.0.self_attn.q_norm.weight') ? 'self_attn.q_norm.weight' : null);
  const kNormSuffix = hasTensor(artifact, 'layers.0.self_attn.k_layernorm.weight')
    ? 'self_attn.k_layernorm.weight'
    : (hasTensor(artifact, 'layers.0.self_attn.k_norm.weight') ? 'self_attn.k_norm.weight' : null);

  const qOut = tensorShape(artifact, `${layerPfx(0)}.${qSuffix}`)[0];
  const kOut = tensorShape(artifact, `${layerPfx(0)}.${kSuffix}`)[0];
  const headDim = kNormSuffix
    ? tensorShape(artifact, `${layerPfx(0)}.${kNormSuffix}`)[0]
    : Number(targetDecoder?.dimensions?.headDim || 128);
  const nHeads = Math.round(qOut / headDim);
  const nKvHeads = Math.round(kOut / headDim);

  const usesW123 = hasTensor(artifact, 'layers.0.mlp.w1.weight');
  const mlpGateSuffix = usesW123 ? 'mlp.w1.weight' : 'mlp.gate_proj.weight';
  const mlpUpSuffix = usesW123 ? 'mlp.w3.weight' : 'mlp.up_proj.weight';
  const mlpDownSuffix = usesW123 ? 'mlp.w2.weight' : 'mlp.down_proj.weight';
  const inter = tensorShape(artifact, `${layerPfx(0)}.${mlpGateSuffix}`)[0];

  const hasConvolutions = hasTensor(artifact, 'layers.0.attention_conv.base_kernel');
  const hasSelector = hasTensor(artifact, 'candidate_selector.hidden_projection.weight');

  let convolutions: DraftConvolutionsSpec | null = null;
  if (hasConvolutions) {
    const baseShape = tensorShape(artifact, 'layers.0.attention_conv.base_kernel');
    const projShape = tensorShape(artifact, 'layers.0.attention_conv.kernel_projection.weight');
    const kernel = baseShape.length === 3 ? baseShape[1] : 2;
    const groups = Math.round(projShape[0] / (2 * kernel));
    const group = Math.round(hidden / groups);
    const convLayers: DraftConvLayerSpec[] = [];
    for (let l = 0; l < nLayers; l++) {
      convLayers.push({
        attention: {
          base: `${layerPfx(l)}.attention_conv.base_kernel`,
          projection: `${layerPfx(l)}.attention_conv.kernel_projection.weight`,
        },
        feedForward: {
          base: `${layerPfx(l)}.mlp_conv.base_kernel`,
          projection: `${layerPfx(l)}.mlp_conv.kernel_projection.weight`,
        },
      });
    }
    convolutions = { kernel, group, layers: convLayers };
  }

  const method: DraftMethodSpec = hasSelector
    ? {
      variant: DraftVariant.DFlash2,
      selector: {
        rank: tensorShape(artifact, 'candidate_selector.hidden_projection.weight')[0],
        topK: Number(overrides.selectorTopK ?? 16),
        hidden: 'candidate_selector.hidden_projection.weight',
        predecessor: 'candidate_selector.predecessor_codebook',
        successor: 'candidate_selector.successor_codebook',
      },
    }
    : { variant: DraftVariant.DFlash };

  const targetArch = targetDecoder?.family || '';
  const targetBlocks = targetDecoder?.blocks?.length || 0;
  const totalVirtualBlocks = targetBlocks * (targetDecoder?.loopSchedule?.numLoops || 1);
  let rawTaps: unknown = overrides.taps || meta['dflash.target_layer_ids'];
  if (typeof rawTaps === 'string') {
    try { rawTaps = JSON.parse(rawTaps); } catch { rawTaps = null; }
  }
  let taps: number[];
  if (Array.isArray(rawTaps) && rawTaps.length > 0) {
    taps = rawTaps.map(Number);
  } else if (targetArch === 'lfm3' && targetBlocks === 24 && nTaps === 5) {
    taps = [2, 6, 10, 18, 22];
  } else if (targetArch === 'nanbeige' && totalVirtualBlocks === 44 && nTaps === 5) {
    taps = [1, 10, 22, 32, 40];
  } else if (targetArch === 'qwen3' && targetBlocks === 36 && nTaps === 5) {
    taps = [1, 9, 17, 25, 33];
  } else {
    taps = Array.from({ length: nTaps }, (_, i) => Math.floor(((i + 1) * totalVirtualBlocks) / (nTaps + 1)));
  }

  const maskTokenId = Number(
    overrides.maskTokenId
    ?? (targetArch === 'lfm3' ? 124893 : targetArch === 'nanbeige' ? 166143 : targetArch === 'qwen3' ? 151669 : 0),
  );
  const targetFirstAttn = targetDecoder?.blocks?.[0]?.sublayers?.find((s) => s.operator.kind === OperatorKind.Attention);
  const targetRopeTheta = targetFirstAttn && targetFirstAttn.operator.kind === OperatorKind.Attention
    ? targetFirstAttn.operator.rotary.theta
    : undefined;
  const rmsEps = Number(overrides.rmsEps ?? (targetDecoder?.exit?.norm?.epsilon || 1e-5));
  const ropeTheta = Number(overrides.ropeTheta ?? (targetArch === 'nanbeige' ? (targetRopeTheta ?? 120000000.0) : 1000000.0));
  const rotaryLayout: RotaryLayoutType = overrides.rotaryLayout
    ?? (targetArch === 'lfm3' && hasConvolutions ? RotaryLayout.Interleaved : RotaryLayout.Neox);
  const blockSize = Number(overrides.blockSize ?? (targetArch === 'nanbeige' ? 8 : 16));
  const rawCausal = overrides.causalBlock ?? false;

  const blocks: DecoderBlock[] = [];
  const blockAttention: BlockAttentionType[] = [];
  for (let l = 0; l < nLayers; l++) {
    const pfx = layerPfx(l);
    const layerCausal = Array.isArray(rawCausal) ? !!rawCausal[l] : !!rawCausal;
    blockAttention.push(layerCausal ? BlockAttention.Causal : BlockAttention.Bidirectional);
    blocks.push({
      index: l,
      sublayers: [
        {
          norm: { weight: `${pfx}.${inNormSuffix}`, epsilon: rmsEps },
          operator: {
            kind: OperatorKind.Attention,
            heads: nHeads,
            kvHeads: nKvHeads,
            headDim,
            scale: 1.0 / Math.sqrt(headDim),
            window: 0,
            rotary: { layout: rotaryLayout, theta: ropeTheta, rotPairs: headDim >> 1 },
            qNorm: qNormSuffix ? { weight: `${pfx}.${qNormSuffix}`, epsilon: rmsEps } : null,
            kNorm: kNormSuffix ? { weight: `${pfx}.${kNormSuffix}`, epsilon: rmsEps } : null,
            gate: AttentionGateKind.None,
            weights: {
              q: `${pfx}.${qSuffix}`,
              k: `${pfx}.${kSuffix}`,
              v: `${pfx}.${vSuffix}`,
              gate: null,
              output: `${pfx}.${outProjSuffix}`,
            },
          },
          output: { kind: OutputFormKind.AddResidual },
        },
        {
          norm: { weight: `${pfx}.${postNormSuffix}`, epsilon: rmsEps },
          operator: {
            kind: OperatorKind.DenseFfn,
            activation: ActivationKind.Silu,
            gated: true,
            inter,
            weights: {
              gate: `${pfx}.${mlpGateSuffix}`,
              up: `${pfx}.${mlpUpSuffix}`,
              down: `${pfx}.${mlpDownSuffix}`,
            },
          },
          output: { kind: OutputFormKind.AddResidual },
        },
      ],
    });
  }

  return validateDraftDefinition({
    method,
    format: 'safetensors',
    dimensions: { hidden, inter, nHeads, nKvHeads, headDim },
    taps,
    fusion: {
      kind: DraftFusionKind.Linear,
      projection: fcName,
      norm: { weight: 'hidden_norm.weight', epsilon: rmsEps },
    },
    embedding: 'Target',
    output: null,
    residual: ResidualForm.Single,
    blocks,
    blockAttention,
    convolutions,
    outputNorm: { weight: 'norm.weight', epsilon: rmsEps },
    blockSize,
    mask: { kind: DraftMaskKind.Token, id: maskTokenId },
    layout: BlockLayout.MaskSlots,
  }, targetDecoder);
}

/**
 * Recognizes a DFlash / DFlash2 / DSpark draft artifact:
 *   - GGUF drafts -> Magnitude's real `magnitude-family-dflash` via WASM
 *   - Safetensors drafts -> lightweight HF safetensors header adapter
 */
export async function recognizeDraft(
  artifact: TensorArtifact,
  targetDecoder: DecoderContract | null = null,
  overrides: RecognizeDraftOverrides = {},
): Promise<DraftDefinition> {
  const isGguf = 'dataOffset' in artifact && 'u8' in artifact;
  if (isGguf && targetDecoder?.magnitudeDefinition) {
    const familyName = String((targetDecoder.magnitudeDefinition as AnyObj).family || targetDecoder.family);
    const inspected = await inspectDflashWithMagnitude(
      artifact as GgufArtifact,
      familyName,
      targetDecoder.magnitudeDefinition,
    );
    return adaptMagnitudeDraft(inspected, targetDecoder);
  }
  return recognizeSafetensorsDraft(artifact as SafetensorsArtifact, targetDecoder, overrides);
}
