// Magnitude-aligned Model-as-Data contracts for Tsunami.
//
// Mirrors `inference/engine/families/contracts/src/{decoder,draft}.rs`:
// zero GPU, WebNN, or runtime execution logic lives here — family adapters
// emit these plain data structures, and generic backend executors interpret them.

export const ResidualForm = Object.freeze({
  Single: 'Single',
} as const);
export type ResidualFormType = (typeof ResidualForm)[keyof typeof ResidualForm];

export const RotaryLayout = Object.freeze({
  Neox: 'Neox',
  Interleaved: 'Interleaved',
} as const);
export type RotaryLayoutType = (typeof RotaryLayout)[keyof typeof RotaryLayout];

export const ActivationKind = Object.freeze({
  Silu: 'Silu',
  GeluTanh: 'GeluTanh',
  Gelu: 'Gelu',
  Relu2: 'Relu2',
} as const);
export type ActivationKindType = (typeof ActivationKind)[keyof typeof ActivationKind];

export const OperatorKind = Object.freeze({
  Attention: 'Attention',
  ShortConv: 'ShortConv',
  DenseFfn: 'DenseFfn',
  RoutedFfn: 'RoutedFfn',
} as const);
export type OperatorKindType = (typeof OperatorKind)[keyof typeof OperatorKind];

export const OutputFormKind = Object.freeze({
  AddResidual: 'AddResidual',
  PostNormAddResidual: 'PostNormAddResidual',
  ScaledPostNorm: 'ScaledPostNorm',
} as const);
export type OutputFormKindType = (typeof OutputFormKind)[keyof typeof OutputFormKind];

export const AttentionGateKind = Object.freeze({
  None: 'None',
  PerHeadSigmoid: 'PerHeadSigmoid',
  InterleavedSigmoid: 'InterleavedSigmoid',
} as const);
export type AttentionGateKindType = (typeof AttentionGateKind)[keyof typeof AttentionGateKind];

export const DraftVariant = Object.freeze({
  DFlash: 'DFlash',
  DFlash2: 'DFlash2',
  DSpark: 'DSpark',
} as const);
export type DraftVariantType = (typeof DraftVariant)[keyof typeof DraftVariant];

export const DraftFusionKind = Object.freeze({
  Linear: 'Linear',
  SoftmaxMix: 'SoftmaxMix',
} as const);
export type DraftFusionKindType = (typeof DraftFusionKind)[keyof typeof DraftFusionKind];

export const DraftMaskKind = Object.freeze({
  Token: 'Token',
  Learned: 'Learned',
} as const);
export type DraftMaskKindType = (typeof DraftMaskKind)[keyof typeof DraftMaskKind];

export const BlockLayout = Object.freeze({
  MaskSlots: 'MaskSlots',
  AnchorFirst: 'AnchorFirst',
} as const);
export type BlockLayoutType = (typeof BlockLayout)[keyof typeof BlockLayout];

export const BlockAttention = Object.freeze({
  Causal: 'Causal',
  Bidirectional: 'Bidirectional',
} as const);
export type BlockAttentionType = (typeof BlockAttention)[keyof typeof BlockAttention];

export interface NormSpec {
  weight: string;
  epsilon: number;
}

export interface OutputFormSpec {
  kind: OutputFormKindType;
  norm?: NormSpec;
  scale?: number;
}

export interface RopeScalingSpec {
  type: string;
  factor: number;
  origContext: number;
  lowFreqFactor: number;
  highFreqFactor: number;
  attnFactor: number;
}

export interface RotarySpec {
  theta: number;
  rotPairs: number;
  layout: RotaryLayoutType;
  scaling?: RopeScalingSpec | null;
  /** Optional precomputed inverse-frequency table emitted directly by Magnitude's family recognizer. */
  invFreqs?: number[] | null;
}

export interface AttentionBiasSpec {
  q: string | null;
  k: string | null;
  v: string | null;
  output: string | null;
}

export interface AttentionOperator {
  kind: typeof OperatorKind.Attention;
  heads: number;
  kvHeads: number;
  headDim: number;
  scale: number;
  window: number;
  softcap?: number;
  gate: AttentionGateKindType;
  rotary: RotarySpec;
  qNorm: NormSpec | null;
  kNorm: NormSpec | null;
  sinks?: string | null;
  weights: {
    q: string;
    k: string;
    v: string;
    output: string;
    gate?: string | null;
  };
  bias?: AttentionBiasSpec | null;
}

export interface ShortConvOperator {
  kind: typeof OperatorKind.ShortConv;
  kernelWidth: number;
  weights: {
    inProj: string;
    conv: string;
    outProj: string;
  };
  bias?: {
    inProj: string | null;
    outProj: string | null;
  } | null;
}

export interface DenseFfnOperator {
  kind: typeof OperatorKind.DenseFfn;
  inter: number;
  activation: ActivationKindType;
  gated: boolean;
  weights: {
    gate: string | null;
    up: string;
    down: string;
  };
  bias?: {
    gate: string | null;
    up: string | null;
    down: string | null;
  } | null;
}

export interface RoutedFfnOperator {
  kind: typeof OperatorKind.RoutedFfn;
  inter: number;
  numExperts: number;
  topK: number;
  activation: ActivationKindType;
  normalizeWeights: boolean;
  scoreFunction: 'Softmax' | 'Sigmoid';
  weights: {
    router: string;
    routerBias: string | null;
    gateExps: string;
    upExps: string;
    downExps: string;
  };
  sharedExpert: {
    inter: number;
    gate: string;
    up: string;
    down: string;
    sharedGate?: string | null;
  } | null;
}

export type DecoderOperator =
  | AttentionOperator
  | ShortConvOperator
  | DenseFfnOperator
  | RoutedFfnOperator;

export interface DecoderSublayer {
  norm: NormSpec;
  operator: DecoderOperator;
  output: OutputFormSpec;
}

export interface DecoderBlock {
  index: number;
  sublayers: DecoderSublayer[];
}

export interface DecoderDimensions {
  hidden: number;
  vocab: number;
  nHeads: number;
  maxKvHeads: number;
  headDim: number;
}

export interface DecoderContract {
  family: string;
  /** Raw Magnitude `ModelDefinition` JSON (populated when recognized via Magnitude WASM). */
  magnitudeDefinition?: Record<string, unknown>;
  residual: ResidualFormType;
  dimensions: DecoderDimensions;
  entry: {
    embedding: string;
    scale: number;
  };
  blocks: DecoderBlock[];
  loopSchedule: {
    numLoops: number;
    skipLoopFinalNorm: boolean;
  };
  exit: {
    norm: NormSpec;
    projection: string;
    tiedEmbedding: boolean;
    softcap: number;
  };
}

export interface DraftSelectorDef {
  rank: number;
  topK: number;
  hidden: string;
  predecessor: string;
  successor: string;
}

export interface DraftMethodSpec {
  variant: DraftVariantType;
  selector?: DraftSelectorDef;
}

export interface DraftConvLayerSpec {
  attention: {
    base: string;
    projection: string;
  };
  feedForward: {
    base: string;
    projection: string;
  };
}

export interface DraftConvolutionsSpec {
  kernel: number;
  group: number;
  layers: DraftConvLayerSpec[];
}

export interface DraftDefinition {
  method: DraftMethodSpec;
  format: 'gguf' | 'safetensors';
  dimensions: {
    hidden: number;
    inter: number;
    nHeads: number;
    nKvHeads: number;
    headDim: number;
  };
  taps: number[];
  fusion: {
    kind: DraftFusionKindType;
    projection: string;
    norm: NormSpec;
  };
  embedding: 'Target';
  output: null;
  residual: ResidualFormType;
  blocks: DecoderBlock[];
  blockAttention: BlockAttentionType[];
  convolutions: DraftConvolutionsSpec | null;
  outputNorm: NormSpec;
  blockSize: number;
  mask: {
    kind: DraftMaskKindType;
    id: number;
  };
  layout: BlockLayoutType;
}

/**
 * Validates that a `Decoder` contract has well-formed geometry and sublayers.
 * Mirrors `Decoder::validate` in `magnitude-family-contracts`.
 */
export function validateDecoder(def: DecoderContract): DecoderContract {
  if (!def || !def.dimensions || !Array.isArray(def.blocks) || def.blocks.length === 0) {
    throw new Error('Invalid Decoder contract: missing dimensions or blocks');
  }
  const { hidden, vocab } = def.dimensions;
  if (!(hidden > 0) || !(vocab > 0)) {
    throw new Error(`Invalid Decoder dimensions: hidden=${hidden}, vocab=${vocab}`);
  }
  const validKinds = Object.values(OperatorKind) as string[];
  for (let i = 0; i < def.blocks.length; i++) {
    const blk = def.blocks[i];
    if (!Array.isArray(blk.sublayers) || blk.sublayers.length === 0) {
      throw new Error(`Invalid Decoder block ${i}: empty sublayers`);
    }
    for (const sub of blk.sublayers) {
      if (!sub.operator || !validKinds.includes(sub.operator.kind)) {
        throw new Error(`Invalid Decoder operator in block ${i}: ${sub.operator?.kind}`);
      }
    }
  }
  return def;
}

/**
 * Validates a `DraftDefinition` contract against its target `Decoder`.
 * Mirrors `DraftDefinition::validate` in `magnitude-family-contracts`.
 */
export function validateDraftDefinition(
  def: DraftDefinition,
  targetDecoder: DecoderContract | null = null,
): DraftDefinition {
  if (!def || !def.method || !Array.isArray(def.blocks) || def.blocks.length === 0) {
    throw new Error('Invalid DraftDefinition: missing method or blocks');
  }
  if (!Array.isArray(def.taps) || def.taps.length === 0) {
    throw new Error('Invalid DraftDefinition: missing target taps');
  }
  if (targetDecoder && def.dimensions.hidden !== targetDecoder.dimensions.hidden) {
    throw new Error(
      `Draft hidden (${def.dimensions.hidden}) disagrees with target hidden (${targetDecoder.dimensions.hidden})`,
    );
  }
  return def;
}
