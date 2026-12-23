// Magnitude-aligned Family Registry for Tsunami.
//
// Mirrors `inference/engine/families/{registry,lfm2,qwen,llama,gemma,dflash}`:
// inspects GGUF / safetensors metadata and tensor inventories and emits pure
// `Decoder` and `DraftDefinition` data contracts — ZERO backend/execution code.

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
  type BlockAttentionType,
  type DecoderBlock,
  type DecoderContract,
  type DecoderSublayer,
  type DraftConvolutionsSpec,
  type DraftConvLayerSpec,
  type DraftDefinition,
  type DraftMethodSpec,
  type OutputFormSpec,
  type RopeScalingSpec,
  type RotaryLayoutType,
} from './contracts.ts';
import type { GgufArtifact, SafetensorsArtifact } from '../core/gguf.ts';

export type TensorArtifact = GgufArtifact | SafetensorsArtifact;

interface TensorLike {
  shape?: number[];
  dims?: number[];
}

function hasTensor(container: TensorArtifact | null | undefined, name: string): boolean {
  if (!container || !container.tensors) return false;
  return container.tensors.has(name);
}

function getTensorInfo(container: TensorArtifact | null | undefined, name: string): TensorLike | null {
  if (!container || !container.tensors) return null;
  return (container.tensors.get(name) as TensorLike | undefined) || null;
}

function tensorShape(container: TensorArtifact, name: string): number[] {
  const info = getTensorInfo(container, name);
  if (!info) throw new Error(`Missing tensor: ${name}`);
  const shape = info.shape || info.dims;
  if (!shape) throw new Error(`Tensor has no shape/dims: ${name}`);
  return shape;
}

const NEOX_ARCHES = new Set([
  'qwen2', 'qwen2moe', 'qwen3', 'qwen3moe', 'qwen35', 'qwen35moe',
  'lfm2', 'lfm2moe', 'lfm3', 'lfm3moe', 'gemma', 'gemma2', 'gemma3', 'gemma4',
  'phi2', 'phi3', 'starcoder2', 'stablelm', 'gptneox', 'olmo2', 'olmoe', 'glm4',
]);

function inferRotaryLayout(arch: string, meta: Record<string, unknown>): RotaryLayoutType {
  if (meta[`${arch}.rope.neox`] !== undefined) {
    return meta[`${arch}.rope.neox`] ? RotaryLayout.Neox : RotaryLayout.Interleaved;
  }
  return NEOX_ARCHES.has((arch || '').toLowerCase()) ? RotaryLayout.Neox : RotaryLayout.Interleaved;
}

function inferActivation(arch: string, meta: Record<string, unknown>): ActivationKindType {
  const act = String(meta[`${arch}.feed_forward.activation`] || '').toLowerCase();
  if (act.includes('relu2') || act.includes('relu_squared')) return ActivationKind.Relu2;
  if (act.includes('gelu_tanh') || act.includes('geglu')) return ActivationKind.GeluTanh;
  if (act.includes('gelu')) return ActivationKind.Gelu;
  if (act.includes('silu') || act.includes('swiglu')) return ActivationKind.Silu;
  const a = (arch || '').toLowerCase();
  if (a === 'gemma' || a === 'gemma2' || a === 'gemma3' || a === 'gemma4') return ActivationKind.GeluTanh;
  return ActivationKind.Silu;
}

function readRopeScaling(arch: string, meta: Record<string, unknown>): RopeScalingSpec | null {
  const type = meta[`${arch}.rope.scaling.type`] as string | undefined;
  if (!type || type === 'none') return null;
  return {
    type,
    factor: Number(meta[`${arch}.rope.scaling.factor`] || 1.0),
    origContext: Number(meta[`${arch}.rope.scaling.original_context_length`] || 0),
    lowFreqFactor: Number(meta[`${arch}.rope.scaling.low_freq_factor`] || 1.0),
    highFreqFactor: Number(meta[`${arch}.rope.scaling.high_freq_factor`] || 4.0),
    attnFactor: Number(meta[`${arch}.rope.scaling.attn_factor`] || 1.0),
  };
}

/**
 * Recognizes ANY GGUF decoder artifact and emits a pure `DecoderContract`.
 * Supports dense, hybrid (ShortConv + Attention), SWA + Global, MoE (RoutedFfn + shared expert),
 * QKV biases, QK-RMSNorm, attention gates, attention/logit softcaps, attention sinks,
 * GeGLU/SwiGLU/ReLU^2, sandwich post-norms, and partial/full NEOX/Interleaved RoPE.
 */
export function recognizeDecoder(gguf: GgufArtifact): DecoderContract {
  const { meta, config, tensors } = gguf;
  const arch = (config.arch || 'llama').toLowerCase();
  const nLayers = config.nLayers;
  const hidden = config.hidden;
  const nHeads = config.nHeads;
  const rmsEps = config.rmsEps;
  const vocab = config.vocabSize;

  const hasOutputWeight = tensors.has('output.weight');
  const rotaryLayout = inferRotaryLayout(arch, meta);
  const defaultActivation = inferActivation(arch, meta);
  const ropeScaling = readRopeScaling(arch, meta);
  const isGemma = arch === 'gemma' || arch === 'gemma2' || arch === 'gemma3' || arch === 'gemma4';
  const entryScale = Number(meta[`${arch}.embedding_scale`]
    ?? (isGemma ? Math.sqrt(hidden) : 1.0));
  const finalSoftcap = Number(meta[`${arch}.final_logit_softcapping`] || 0.0);
  const attnSoftcap = Number(meta[`${arch}.attn_logit_softcapping`] || 0.0);
  const queryPreAttnScalar = Number(meta[`${arch}.attention.query_pre_attn_scalar`] || 0);
  const globalRopeDimCount = Number(meta[`${arch}.rope.dimension_count`] || 0);
  const partialRotaryFactor = Number(meta[`${arch}.rope.partial_rotary_factor`] || 0);
  const slidingWindow = config.slidingWindow || 0;
  const swaPattern = config.slidingWindowPattern;
  const swaPeriod = Number(meta[`${arch}.attention.sliding_window_pattern_period`] || 0);

  // Gemma 3 standard pattern if sliding_window > 0 and no explicit array pattern:
  // every 6th layer (5, 11, 17, 23, ...) is global; all others are SWA.
  const isLayerSwa = (l: number): boolean => {
    if (Array.isArray(swaPattern)) {
      const v = swaPattern[l];
      return v === true || v === 1;
    }
    if (typeof swaPattern === 'number' && swaPattern > 1) {
      return ((l + 1) % swaPattern) !== 0;
    }
    if (swaPeriod > 1) {
      return ((l + 1) % swaPeriod) !== 0;
    }
    if (slidingWindow > 0 && isGemma && arch === 'gemma2') {
      return (l % 2) === 0;
    }
    if (slidingWindow > 0 && isGemma && (arch === 'gemma3' || arch === 'gemma4')) {
      return ((l + 1) % 6) !== 0;
    }
    return false;
  };

  let maxKvHeads = 1;
  let maxHeadDim = config.headDim || Math.floor(hidden / nHeads);

  const blocks: DecoderBlock[] = [];
  for (let l = 0; l < nLayers; l++) {
    const pfx = `blk.${l}`;
    const isShortConv = tensors.has(`${pfx}.shortconv.in_proj.weight`)
      || (Array.isArray(config.nKvHeadsPerLayer) && config.nKvHeadsPerLayer[l] === 0);

    const sublayers: DecoderSublayer[] = [];

    // 1. Sequence mixing sublayer: ShortConv or Attention
    const hasPostAttnNorm = tensors.has(`${pfx}.post_attention_norm.weight`);
    const seqOutput: OutputFormSpec = hasPostAttnNorm
      ? { kind: OutputFormKind.PostNormAddResidual, norm: { weight: `${pfx}.post_attention_norm.weight`, epsilon: rmsEps } }
      : { kind: OutputFormKind.AddResidual };

    if (isShortConv) {
      const convTensor = tensors.get(`${pfx}.shortconv.conv.weight`);
      const kernelWidth = convTensor ? convTensor.dims[0] : (config.shortconvLCache || 7);
      sublayers.push({
        norm: { weight: `${pfx}.attn_norm.weight`, epsilon: rmsEps },
        operator: {
          kind: OperatorKind.ShortConv,
          kernelWidth,
          weights: {
            inProj: `${pfx}.shortconv.in_proj.weight`,
            conv: `${pfx}.shortconv.conv.weight`,
            outProj: `${pfx}.shortconv.out_proj.weight`,
          },
        },
        output: seqOutput,
      });
    } else if (tensors.has(`${pfx}.attn_q.weight`)) {
      // Derive per-layer headDim and kvHeads directly from tensor shapes (supports heterogeneous layers like Gemma 3/4!)
      const qT = tensors.get(`${pfx}.attn_q.weight`)!;
      const kT = tensors.get(`${pfx}.attn_k.weight`);
      const qNormT = tensors.get(`${pfx}.attn_q_norm.weight`);
      const kNormT = tensors.get(`${pfx}.attn_k_norm.weight`);
      const hasGate = tensors.has(`${pfx}.attn_gate.weight`);

      const layerHeadDim = qNormT
        ? qNormT.dims[0]
        : (kNormT ? kNormT.dims[0] : Math.round(qT.dims[1] / nHeads));
      const layerHeads = Math.round(qT.dims[1] / layerHeadDim);
      const layerKvHeads = kT
        ? Math.round(kT.dims[1] / layerHeadDim)
        : (Array.isArray(config.nKvHeadsPerLayer) ? config.nKvHeadsPerLayer[l] : config.nKvHeads);

      maxKvHeads = Math.max(maxKvHeads, layerKvHeads);
      maxHeadDim = Math.max(maxHeadDim, layerHeadDim);

      const isSwa = isLayerSwa(l);
      const hasQNorm = !!qNormT;
      const hasKNorm = !!kNormT;
      const hasSinks = tensors.has(`${pfx}.attn_sinks.weight`) || tensors.has(`${pfx}.attn_sinks`);
      const sinksName = tensors.has(`${pfx}.attn_sinks.weight`)
        ? `${pfx}.attn_sinks.weight`
        : (tensors.has(`${pfx}.attn_sinks`) ? `${pfx}.attn_sinks` : null);

      // Compute rotPairs per layer from metadata (or partial RoPE factor)
      let rotPairs = layerHeadDim >> 1;
      if (partialRotaryFactor > 0 && partialRotaryFactor < 1.0 && !isSwa) {
        rotPairs = Math.max(1, Math.round((layerHeadDim * partialRotaryFactor) / 2));
      } else if (globalRopeDimCount > 0 && globalRopeDimCount < layerHeadDim && !isSwa) {
        rotPairs = globalRopeDimCount >> 1;
      } else if (arch === 'lfm3' && !isSwa) {
        // LFM3 GGUFs omit rope.dimension_count on full attention (50% partial RoPE)
        rotPairs = layerHeadDim >> 2;
      }

      const theta = isSwa
        ? (config.ropeThetaSwa || 10000.0)
        : config.ropeTheta;
      const attnScale = queryPreAttnScalar > 0
        ? (1.0 / Math.sqrt(queryPreAttnScalar))
        : (1.0 / Math.sqrt(layerHeadDim));

      const bias = {
        q: tensors.has(`${pfx}.attn_q.bias`) ? `${pfx}.attn_q.bias` : null,
        k: tensors.has(`${pfx}.attn_k.bias`) ? `${pfx}.attn_k.bias` : null,
        v: tensors.has(`${pfx}.attn_v.bias`) ? `${pfx}.attn_v.bias` : null,
        output: tensors.has(`${pfx}.attn_output.bias`) ? `${pfx}.attn_output.bias` : null,
      };
      const hasAnyBias = !!(bias.q || bias.k || bias.v || bias.output);

      sublayers.push({
        norm: { weight: `${pfx}.attn_norm.weight`, epsilon: rmsEps },
        operator: {
          kind: OperatorKind.Attention,
          heads: layerHeads,
          kvHeads: layerKvHeads,
          headDim: layerHeadDim,
          scale: attnScale,
          softcap: attnSoftcap,
          window: isSwa ? (slidingWindow || 256) : 0,
          rotary: {
            layout: rotaryLayout,
            theta,
            rotPairs,
            scaling: isSwa ? null : ropeScaling,
          },
          qNorm: hasQNorm ? { weight: `${pfx}.attn_q_norm.weight`, epsilon: rmsEps } : null,
          kNorm: hasKNorm ? { weight: `${pfx}.attn_k_norm.weight`, epsilon: rmsEps } : null,
          gate: hasGate ? AttentionGateKind.PerHeadSigmoid : AttentionGateKind.None,
          sinks: hasSinks ? sinksName : null,
          bias: hasAnyBias ? bias : null,
          weights: {
            q: `${pfx}.attn_q.weight`,
            k: `${pfx}.attn_k.weight`,
            v: `${pfx}.attn_v.weight`,
            gate: hasGate ? `${pfx}.attn_gate.weight` : null,
            output: `${pfx}.attn_output.weight`,
          },
        },
        output: seqOutput,
      });
    }

    // 2. Channel mixing sublayer: RoutedFfn (MoE) or DenseFfn (SwiGLU / GeGLU / ReLU^2 / ungated)
    const hasPostFfnNorm = tensors.has(`${pfx}.post_ffw_norm.weight`);
    const ffnOutput: OutputFormSpec = hasPostFfnNorm
      ? { kind: OutputFormKind.PostNormAddResidual, norm: { weight: `${pfx}.post_ffw_norm.weight`, epsilon: rmsEps } }
      : { kind: OutputFormKind.AddResidual };

    const isRouted = tensors.has(`${pfx}.ffn_gate_inp.weight`) && tensors.has(`${pfx}.ffn_gate_exps.weight`);
    if (isRouted) {
      const routerT = tensors.get(`${pfx}.ffn_gate_inp.weight`)!;
      const gateExpsT = tensors.get(`${pfx}.ffn_gate_exps.weight`)!;
      const numExperts = Number(meta[`${arch}.expert_count`] || routerT.dims[1]);
      const topK = Number(meta[`${arch}.expert_used_count`] || 2);
      const expInter = Number(meta[`${arch}.expert_feed_forward_length`] || gateExpsT.dims[1]);
      const hasShared = tensors.has(`${pfx}.ffn_gate_shexp.weight`);
      const shInter = hasShared ? tensors.get(`${pfx}.ffn_gate_shexp.weight`)!.dims[1] : 0;

      sublayers.push({
        norm: { weight: `${pfx}.ffn_norm.weight`, epsilon: rmsEps },
        operator: {
          kind: OperatorKind.RoutedFfn,
          activation: defaultActivation,
          numExperts,
          topK,
          inter: expInter,
          normalizeWeights: meta[`${arch}.expert_weights_norm`] !== false,
          scoreFunction: (meta[`${arch}.expert_gating_func`] === 2) ? 'Sigmoid' : 'Softmax',
          weights: {
            router: `${pfx}.ffn_gate_inp.weight`,
            routerBias: tensors.has(`${pfx}.ffn_gate_inp.bias`) ? `${pfx}.ffn_gate_inp.bias` : null,
            gateExps: `${pfx}.ffn_gate_exps.weight`,
            upExps: `${pfx}.ffn_up_exps.weight`,
            downExps: `${pfx}.ffn_down_exps.weight`,
          },
          sharedExpert: hasShared ? {
            inter: shInter,
            gate: `${pfx}.ffn_gate_shexp.weight`,
            up: `${pfx}.ffn_up_shexp.weight`,
            down: `${pfx}.ffn_down_shexp.weight`,
            sharedGate: tensors.has(`${pfx}.ffn_gate_inp_shexp.weight`) ? `${pfx}.ffn_gate_inp_shexp.weight` : null,
          } : null,
        },
        output: ffnOutput,
      });
    } else if (tensors.has(`${pfx}.ffn_up.weight`)) {
      const hasGate = tensors.has(`${pfx}.ffn_gate.weight`);
      const upT = tensors.get(`${pfx}.ffn_up.weight`)!;
      const layerInter = upT.dims[1];
      const ffnBias = {
        gate: tensors.has(`${pfx}.ffn_gate.bias`) ? `${pfx}.ffn_gate.bias` : null,
        up: tensors.has(`${pfx}.ffn_up.bias`) ? `${pfx}.ffn_up.bias` : null,
        down: tensors.has(`${pfx}.ffn_down.bias`) ? `${pfx}.ffn_down.bias` : null,
      };
      const hasFfnBias = !!(ffnBias.gate || ffnBias.up || ffnBias.down);

      sublayers.push({
        norm: { weight: `${pfx}.ffn_norm.weight`, epsilon: rmsEps },
        operator: {
          kind: OperatorKind.DenseFfn,
          activation: defaultActivation,
          gated: hasGate,
          inter: layerInter,
          bias: hasFfnBias ? ffnBias : null,
          weights: {
            gate: hasGate ? `${pfx}.ffn_gate.weight` : null,
            up: `${pfx}.ffn_up.weight`,
            down: `${pfx}.ffn_down.weight`,
          },
        },
        output: ffnOutput,
      });
    }

    blocks.push({ index: l, sublayers });
  }

  const numLoops = Math.max(1, Number(meta[`${arch}.num_loops`] || 1));
  const skipLoopFinalNorm = !!meta[`${arch}.skip_loop_final_norm`];

  return validateDecoder({
    family: arch,
    residual: ResidualForm.Single,
    loopSchedule: { numLoops, skipLoopFinalNorm },
    dimensions: {
      hidden,
      vocab,
      maxKvHeads,
      headDim: maxHeadDim,
      nHeads,
    },
    entry: {
      embedding: 'token_embd.weight',
      scale: entryScale,
    },
    blocks,
    exit: {
      norm: { weight: 'output_norm.weight', epsilon: rmsEps },
      projection: hasOutputWeight ? 'output.weight' : 'token_embd.weight',
      tiedEmbedding: !hasOutputWeight,
      softcap: finalSoftcap,
    },
  });
}

export interface RecognizeDraftOverrides {
  selectorTopK?: number;
  taps?: number[];
  maskTokenId?: number;
  rmsEps?: number;
  ropeTheta?: number;
  rotaryLayout?: RotaryLayoutType;
  blockSize?: number;
  causalBlock?: boolean | boolean[];
}

/**
 * Recognizes a DFlash / DFlash2 / DSpark draft artifact (`.safetensors` OR `.gguf`) against
 * its target `DecoderContract` and emits a pure `DraftDefinition` contract.
 */
export function recognizeDraft(
  artifact: TensorArtifact,
  targetDecoder: DecoderContract | null,
  overrides: RecognizeDraftOverrides = {},
): DraftDefinition {
  const isGguf = 'version' in artifact && 'meta' in artifact;
  const meta: Record<string, unknown> = isGguf ? artifact.meta : (artifact.metadata || {});

  // Detect tensor naming convention: GGUF `blk.0.*` vs HF safetensors `layers.0.*`
  const usesGgufNames = isGguf || hasTensor(artifact, 'blk.0.attn_norm.weight');
  const layerPfx = (l: number): string => (usesGgufNames ? `blk.${l}` : `layers.${l}`);

  const fcName = hasTensor(artifact, 'fc.weight') ? 'fc.weight' : 'dflash.fc.weight';
  const fcShape = tensorShape(artifact, fcName);
  // GGUF dims are [inDim, outDim]; safetensors shape is [outDim, inDim]
  const hidden = usesGgufNames ? fcShape[1] : fcShape[0];
  const fcIn = usesGgufNames ? fcShape[0] : fcShape[1];
  const nTaps = Math.round(fcIn / hidden);

  const inNormSuffix = usesGgufNames ? 'attn_norm.weight' : 'input_layernorm.weight';
  const postNormSuffix = usesGgufNames ? 'ffn_norm.weight' : 'post_attention_layernorm.weight';

  let nLayers = 0;
  while (hasTensor(artifact, `${layerPfx(nLayers)}.${inNormSuffix}`)) nLayers++;
  if (nLayers === 0) throw new Error(`Unrecognized draft artifact: no ${layerPfx(0)}.${inNormSuffix}`);

  const qSuffix = usesGgufNames ? 'attn_q.weight' : 'self_attn.q_proj.weight';
  const kSuffix = usesGgufNames ? 'attn_k.weight' : 'self_attn.k_proj.weight';
  const vSuffix = usesGgufNames ? 'attn_v.weight' : 'self_attn.v_proj.weight';
  const outProjSuffix = usesGgufNames
    ? 'attn_output.weight'
    : (hasTensor(artifact, 'layers.0.self_attn.out_proj.weight') ? 'self_attn.out_proj.weight' : 'self_attn.o_proj.weight');

  const qNormSuffix = usesGgufNames
    ? (hasTensor(artifact, 'blk.0.attn_q_norm.weight') ? 'attn_q_norm.weight' : null)
    : (hasTensor(artifact, 'layers.0.self_attn.q_layernorm.weight')
      ? 'self_attn.q_layernorm.weight'
      : (hasTensor(artifact, 'layers.0.self_attn.q_norm.weight') ? 'self_attn.q_norm.weight' : null));
  const kNormSuffix = usesGgufNames
    ? (hasTensor(artifact, 'blk.0.attn_k_norm.weight') ? 'attn_k_norm.weight' : null)
    : (hasTensor(artifact, 'layers.0.self_attn.k_layernorm.weight')
      ? 'self_attn.k_layernorm.weight'
      : (hasTensor(artifact, 'layers.0.self_attn.k_norm.weight') ? 'self_attn.k_norm.weight' : null));

  const qShape = tensorShape(artifact, `${layerPfx(0)}.${qSuffix}`);
  const kShape = tensorShape(artifact, `${layerPfx(0)}.${kSuffix}`);
  const qOut = usesGgufNames ? qShape[1] : qShape[0];
  const kOut = usesGgufNames ? kShape[1] : kShape[0];

  const headDim = kNormSuffix
    ? tensorShape(artifact, `${layerPfx(0)}.${kNormSuffix}`)[0]
    : Number(meta['dflash.attention.key_length'] || targetDecoder?.dimensions?.headDim || 128);
  const nHeads = Math.round(qOut / headDim);
  const nKvHeads = Math.round(kOut / headDim);

  const usesW123 = !usesGgufNames && hasTensor(artifact, 'layers.0.mlp.w1.weight');
  const mlpGateSuffix = usesGgufNames ? 'ffn_gate.weight' : (usesW123 ? 'mlp.w1.weight' : 'mlp.gate_proj.weight');
  const mlpUpSuffix = usesGgufNames ? 'ffn_up.weight' : (usesW123 ? 'mlp.w3.weight' : 'mlp.up_proj.weight');
  const mlpDownSuffix = usesGgufNames ? 'ffn_down.weight' : (usesW123 ? 'mlp.w2.weight' : 'mlp.down_proj.weight');
  const gateShape = tensorShape(artifact, `${layerPfx(0)}.${mlpGateSuffix}`);
  const inter = usesGgufNames ? gateShape[1] : gateShape[0];

  const hasConvolutions = hasTensor(artifact, `${layerPfx(0)}.attention_conv.base_kernel`)
    || hasTensor(artifact, `${layerPfx(0)}.attn_conv.base_kernel`);
  const hasSelector = hasTensor(artifact, 'candidate_selector.hidden_projection.weight')
    || hasTensor(artifact, 'selector_hidden.weight');

  let convolutions: DraftConvolutionsSpec | null = null;
  if (hasConvolutions) {
    const aBaseSuf = hasTensor(artifact, `${layerPfx(0)}.attention_conv.base_kernel`)
      ? 'attention_conv.base_kernel' : 'attn_conv.base_kernel';
    const aProjSuf = hasTensor(artifact, `${layerPfx(0)}.attention_conv.kernel_projection.weight`)
      ? 'attention_conv.kernel_projection.weight' : 'attn_conv.kernel_proj.weight';
    const mBaseSuf = hasTensor(artifact, `${layerPfx(0)}.mlp_conv.base_kernel`)
      ? 'mlp_conv.base_kernel' : 'ffn_conv.base_kernel';
    const mProjSuf = hasTensor(artifact, `${layerPfx(0)}.mlp_conv.kernel_projection.weight`)
      ? 'mlp_conv.kernel_projection.weight' : 'ffn_conv.kernel_proj.weight';

    const baseShape = tensorShape(artifact, `${layerPfx(0)}.${aBaseSuf}`);
    const projShape = tensorShape(artifact, `${layerPfx(0)}.${aProjSuf}`);
    const kernel = Number(meta['dflash.conv_kernel_size'] || (baseShape.length === 3 ? baseShape[1] : 2));
    const projOut = usesGgufNames ? projShape[1] : projShape[0];
    const groups = Math.round(projOut / (2 * kernel));
    const group = Number(meta['dflash.conv_group_size'] || Math.round(hidden / groups));
    const convLayers: DraftConvLayerSpec[] = [];
    for (let l = 0; l < nLayers; l++) {
      convLayers.push({
        attention: {
          base: `${layerPfx(l)}.${aBaseSuf}`,
          projection: `${layerPfx(l)}.${aProjSuf}`,
        },
        feedForward: {
          base: `${layerPfx(l)}.${mBaseSuf}`,
          projection: `${layerPfx(l)}.${mProjSuf}`,
        },
      });
    }
    convolutions = { kernel, group, layers: convLayers };
  }

  let method: DraftMethodSpec;
  if (hasSelector) {
    const selHidName = hasTensor(artifact, 'candidate_selector.hidden_projection.weight')
      ? 'candidate_selector.hidden_projection.weight' : 'selector_hidden.weight';
    const selPredName = hasTensor(artifact, 'candidate_selector.predecessor_codebook')
      ? 'candidate_selector.predecessor_codebook' : 'selector_predecessor.weight';
    const selSuccName = hasTensor(artifact, 'candidate_selector.successor_codebook')
      ? 'candidate_selector.successor_codebook' : 'selector_successor.weight';
    const selHiddenShape = tensorShape(artifact, selHidName);
    const rank = usesGgufNames ? selHiddenShape[1] : selHiddenShape[0];
    method = {
      variant: DraftVariant.DFlash2,
      selector: {
        rank,
        topK: Number(overrides.selectorTopK ?? meta['dflash.selector_top_k'] ?? 16),
        hidden: selHidName,
        predecessor: selPredName,
        successor: selSuccName,
      },
    };
  } else {
    method = { variant: DraftVariant.DFlash };
  }

  // Target taps: read explicit metadata first, then overrides, then canonical defaults
  const targetArch = targetDecoder?.family || '';
  const targetBlocks = targetDecoder?.blocks?.length || 0;
  let rawTaps: unknown = overrides.taps || meta['dflash.target_layer_ids'];
  if (typeof rawTaps === 'string') {
    try { rawTaps = JSON.parse(rawTaps); } catch { rawTaps = null; }
  }
  let taps: number[];
  if (Array.isArray(rawTaps) && rawTaps.length > 0) {
    taps = rawTaps.map(Number);
  } else if (targetArch === 'lfm3' && targetBlocks === 24 && nTaps === 5) {
    taps = [2, 6, 10, 18, 22];
  } else if (targetArch === 'nanbeige' && targetBlocks * (targetDecoder?.loopSchedule?.numLoops || 1) === 44 && nTaps === 5) {
    taps = [1, 10, 22, 32, 40];
  } else if (targetArch === 'qwen3' && targetBlocks === 36 && nTaps === 5) {
    taps = [1, 9, 17, 25, 33];
  } else {
    const totalVirtualBlocks = targetBlocks * (targetDecoder?.loopSchedule?.numLoops || 1);
    taps = Array.from({ length: nTaps }, (_, i) => Math.floor(((i + 1) * totalVirtualBlocks) / (nTaps + 1)));
  }

  let maskTokenId = overrides.maskTokenId ?? meta['tokenizer.ggml.mask_token_id'] ?? meta['dflash.mask_token_id'];
  if (maskTokenId === undefined) {
    if (targetArch === 'lfm3') maskTokenId = 124893;
    else if (targetArch === 'nanbeige') maskTokenId = 166143;
    else if (targetArch === 'qwen3') maskTokenId = 151669;
    else maskTokenId = 0;
  }

  const targetFirstAttn = targetDecoder?.blocks?.[0]?.sublayers?.find((s) => s.operator.kind === OperatorKind.Attention);
  const targetRopeTheta = targetFirstAttn && targetFirstAttn.operator.kind === OperatorKind.Attention
    ? targetFirstAttn.operator.rotary.theta
    : undefined;
  const rmsEps = Number(overrides.rmsEps ?? meta['dflash.attention.layer_norm_rms_epsilon'] ?? (targetDecoder?.exit?.norm?.epsilon || 1e-5));
  const ropeTheta = Number(overrides.ropeTheta ?? meta['dflash.rope.freq_base'] ?? (targetArch === 'nanbeige' ? (targetRopeTheta ?? 120000000.0) : 1000000.0));
  const rotaryLayout: RotaryLayoutType = overrides.rotaryLayout
    ?? (meta['dflash.rope.neox'] !== undefined
      ? (meta['dflash.rope.neox'] ? RotaryLayout.Neox : RotaryLayout.Interleaved)
      : (targetArch === 'lfm3' && hasConvolutions ? RotaryLayout.Interleaved : RotaryLayout.Neox));
  const blockSize = Number(overrides.blockSize ?? meta['dflash.block_size'] ?? (targetArch === 'nanbeige' ? 8 : 16));
  const rawCausal = overrides.causalBlock ?? meta['dflash.attention.causal'] ?? false;

  const hiddenNormName = hasTensor(artifact, 'hidden_norm.weight') ? 'hidden_norm.weight' : 'dflash.hidden_norm.weight';
  const outNormName = hasTensor(artifact, 'norm.weight') ? 'norm.weight' : 'output_norm.weight';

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
    format: usesGgufNames ? 'gguf' : 'safetensors',
    dimensions: { hidden, inter, nHeads, nKvHeads, headDim },
    taps,
    fusion: {
      kind: DraftFusionKind.Linear,
      projection: fcName,
      norm: { weight: hiddenNormName, epsilon: rmsEps },
    },
    embedding: 'Target',
    output: null,
    residual: ResidualForm.Single,
    blocks,
    blockAttention,
    convolutions,
    outputNorm: { weight: outNormName, epsilon: rmsEps },
    blockSize,
    mask: { kind: DraftMaskKind.Token, id: Number(maskTokenId) },
    layout: BlockLayout.MaskSlots,
  }, targetDecoder);
}
