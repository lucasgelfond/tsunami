// Tsunami High-Level Browser Runtime (`@tsunami/web/runtime`).
//
// Self-contained, backend-focused WebGPU + WebNN (ANE) runtime API.
// Decouples artifact/tokenizer ownership from execution:
//   - Pass GGUF/safetensors URLs or buffers for zero-config standalone browser execution, OR
//   - Pass externally constructed `DecoderContract` / `DraftDefinition` + `TokenizerLike`
//     (e.g. from a native host or WASM bridge) to use Tsunami purely as an execution provider.

import {
  loadGgufFromUrl,
  parseSafetensors,
  type GgufArtifact,
  type LoadGgufOptions,
} from './core/gguf.ts';
import {
  MagnitudeTokenizer,
  type ChatMessage,
  type TokenizerLike,
} from './core/magnitude-wasm.ts';
import type { DraftArtifact } from './core/draft-method.ts';
import {
  runBlockSpeculative,
  runPipelinedDualStream,
  runTargetBaseline,
  type BaselineRunOptions,
  type BaselineRunResult,
  type DraftExecutor,
  type DualStreamRunOptions,
  type DualStreamRunResult,
  type SpeculativeRunOptions,
  type SpeculativeRunResult,
} from './core/speculative-runner.ts';
import type { DecoderContract, DraftDefinition } from './families/contracts.ts';
import {
  recognizeDecoder,
  recognizeDraft,
  type RecognizeDraftOverrides,
} from './families/registry.ts';
import { WebGpuDecoderExecutor } from './executors/webgpu/decoder.ts';
import { WebGpuDraftExecutor } from './executors/webgpu/drafter.ts';
import {
  probeWebNnCapabilities,
  type WebNnCapabilities,
  type WebNnQuantizeMode,
} from './executors/webnn/ops.ts';
import { outputHead, WebNnDraftExecutor } from './executors/webnn/drafter.ts';

export interface TsunamiCapabilities {
  webgpu: {
    available: boolean;
    hasF16: boolean;
    hasSubgroups: boolean;
    subgroupMinSize: number;
    subgroupMaxSize: number;
    maxBufferSize: number;
    maxStorageBufferBindingSize: number;
  };
  webnn: {
    available: boolean;
    npuAvailable: boolean;
    caps: WebNnCapabilities | null;
  };
}

export interface TsunamiRuntimeConfig {
  /** Target GGUF URL (supports >2 GiB HTTP Range streaming) OR pre-loaded `GgufArtifact`. */
  target: string | GgufArtifact;
  /** Optional pre-built `DecoderContract` (skips family recognition if provided). */
  decoderContract?: DecoderContract;
  /** Optional draft artifact URL (`.safetensors` or `.gguf`) OR pre-loaded `DraftArtifact`. */
  draft?: string | DraftArtifact | null;
  /** Optional pre-built `DraftDefinition`. */
  draftDefinition?: DraftDefinition | null;
  draftOverrides?: RecognizeDraftOverrides;
  /** Optional external `TokenizerLike`, HF `tokenizer.json` URL, or parsed JSON. Defaults to GGUF-embedded Magnitude tokenizer. */
  tokenizer?: TokenizerLike | Record<string, unknown> | string | null;
  /** Drafter backend. `'auto'` prefers WebNN ANE/NPU when available, falling back to WebGPU. */
  draftBackend?: 'auto' | 'webnn' | 'webgpu' | 'none';
  /** WebNN drafter weight quantization mode (default `'int8'`). */
  webnnQuantize?: WebNnQuantizeMode;
  /** Where a WebNN drafter's words are scored. `auto`: the Neural Engine with two streams, where the GPU is busy meanwhile, and the GPU with one. */
  draftScoring?: 'auto' | 'gpu' | 'npu';
  /** Enable Progressive Bit-Plane Exact LM Head (default `true`). */
  useProgressiveLmHead?: boolean;
  /** Maximum KV cache sequence length (default `512`). */
  maxSeq?: number;
  /** Maximum verify batch size (default `16`). */
  maxBatch?: number;
  /** Number of concurrent KV streams (`2` enables GPU || ANE dual-stream pipelining; default `1`). */
  numStreams?: number;
  /** Optional pre-created `GPUDevice` and `MLContext`. */
  gpuDevice?: GPUDevice;
  mlContext?: MLContext | null;
  /** Optional progress callback for >2 GiB GGUF Range downloads. */
  onDownloadProgress?: LoadGgufOptions['onProgress'];
}

export interface TsunamiGenerateOptions extends BaselineRunOptions, SpeculativeRunOptions {
  /** Use speculative decoding when a drafter is attached (default `true`). */
  speculative?: boolean;
  /** Format string/message prompts with family chat template (default `true`). Ignored when passing `number[]` token IDs. */
  applyChatTemplate?: boolean;
  systemPrompt?: string;
  thinking?: boolean;
}

export type TsunamiGenerateResult =
  | ({ mode: 'baseline' } & BaselineRunResult)
  | ({ mode: 'speculative' } & SpeculativeRunResult);

/**
 * Probes WebGPU (`shader-f16`, `subgroups`, limits) and WebNN (`npu` / Core ML) availability.
 */
export async function probeCapabilities(): Promise<TsunamiCapabilities> {
  const webgpu = {
    available: false,
    hasF16: false,
    hasSubgroups: false,
    subgroupMinSize: 32,
    subgroupMaxSize: 32,
    maxBufferSize: 0,
    maxStorageBufferBindingSize: 0,
  };
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (adapter) {
      webgpu.available = true;
      webgpu.hasF16 = adapter.features.has('shader-f16');
      webgpu.hasSubgroups = adapter.features.has('subgroups');
      webgpu.subgroupMinSize = adapter.info?.subgroupMinSize ?? 32;
      webgpu.subgroupMaxSize = adapter.info?.subgroupMaxSize ?? 32;
      webgpu.maxBufferSize = adapter.limits.maxBufferSize;
      webgpu.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
    }
  }

  const webnn: TsunamiCapabilities['webnn'] = {
    available: typeof navigator !== 'undefined' && !!navigator.ml,
    npuAvailable: false,
    caps: null,
  };
  if (webnn.available && navigator.ml) {
    try {
      const ctx = await navigator.ml.createContext({ deviceType: 'npu', powerPreference: 'high-performance' });
      webnn.npuAvailable = true;
      webnn.caps = probeWebNnCapabilities(ctx);
    } catch {
      // NPU WebNN context unavailable on this platform
    }
  }

  return { webgpu, webnn };
}

/**
 * Requests a high-performance WebGPU device configured with `shader-f16`, `subgroups`,
 * and maximum storage buffer limits.
 */
export async function requestGpuDevice(): Promise<{
  device: GPUDevice;
  subgroupSize: number;
  gpuErrors: string[];
}> {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new Error('WebGPU is not available in this environment');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter available');
  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');
  if (adapter.features.has('subgroups')) requiredFeatures.push('subgroups');
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  const gpuErrors: string[] = [];
  device.addEventListener('uncapturederror', (ev) => {
    gpuErrors.push(ev.error.message);
  });
  return {
    device,
    subgroupSize: adapter.info?.subgroupMaxSize ?? 32,
    gpuErrors,
  };
}

function isTokenizerLike(obj: unknown): obj is TokenizerLike {
  return !!obj
    && typeof obj === 'object'
    && typeof (obj as TokenizerLike).encode === 'function'
    && typeof (obj as TokenizerLike).decode === 'function'
    && (obj as TokenizerLike).eosIds instanceof Set;
}

/**
 * Self-contained WebGPU + optional WebNN (ANE) generation runtime.
 */
export class TsunamiRuntime {
  readonly decoderContract: DecoderContract;
  readonly draftDefinition: DraftDefinition | null;
  readonly tokenizer: TokenizerLike;
  readonly decoder: WebGpuDecoderExecutor;
  readonly drafter: DraftExecutor | null;
  readonly gpuErrors: string[];

  constructor(params: {
    decoderContract: DecoderContract;
    draftDefinition: DraftDefinition | null;
    tokenizer: TokenizerLike;
    decoder: WebGpuDecoderExecutor;
    drafter: DraftExecutor | null;
    gpuErrors: string[];
  }) {
    this.decoderContract = params.decoderContract;
    this.draftDefinition = params.draftDefinition;
    this.tokenizer = params.tokenizer;
    this.decoder = params.decoder;
    this.drafter = params.drafter;
    this.gpuErrors = params.gpuErrors;
  }

  encodePrompt(
    prompt: string | ChatMessage[] | number[],
    {
      applyChatTemplate = true,
      systemPrompt = 'You are a helpful, concise assistant.',
      thinking = false,
    }: { applyChatTemplate?: boolean; systemPrompt?: string; thinking?: boolean } = {},
  ): number[] {
    if (Array.isArray(prompt) && (prompt.length === 0 || typeof prompt[0] === 'number')) {
      return prompt as number[];
    }
    if (applyChatTemplate && typeof this.tokenizer.formatChat === 'function') {
      const messages: ChatMessage[] = typeof prompt === 'string'
        ? (systemPrompt
          ? [{ role: 'system', content: systemPrompt }, { role: 'user', content: prompt }]
          : [{ role: 'user', content: prompt }])
        : (prompt as ChatMessage[]);
      const formatted = this.tokenizer.formatChat(messages, { addGenerationPrompt: true, thinking });
      return typeof this.tokenizer.encodeSequence === 'function'
        ? this.tokenizer.encodeSequence(formatted)
        : this.tokenizer.encode(formatted);
    }
    const rawText = typeof prompt === 'string'
      ? prompt
      : (prompt as ChatMessage[]).map((m) => `${m.role}: ${m.content}`).join('\n');
    return this.tokenizer.encode(rawText);
  }

  reset(stream = 0): void {
    this.decoder.reset(stream);
    if (this.drafter) this.drafter.reset(stream);
  }

  async generate(
    prompt: string | ChatMessage[] | number[],
    opts: TsunamiGenerateOptions = {},
  ): Promise<TsunamiGenerateResult> {
    const promptIds = this.encodePrompt(prompt, {
      applyChatTemplate: opts.applyChatTemplate,
      systemPrompt: opts.systemPrompt,
      thinking: opts.thinking,
    });
    const useSpec = (opts.speculative ?? true) && this.drafter !== null;
    if (useSpec && this.drafter) {
      const res = await runBlockSpeculative(this.decoder, this.drafter, this.tokenizer, promptIds, opts);
      return { mode: 'speculative', ...res };
    }
    const res = await runTargetBaseline(this.decoder, this.tokenizer, promptIds, opts);
    return { mode: 'baseline', ...res };
  }

  async generateDualStream(
    promptA: string | ChatMessage[] | number[],
    promptB: string | ChatMessage[] | number[],
    opts: DualStreamRunOptions & { applyChatTemplate?: boolean; systemPrompt?: string; thinking?: boolean } = {},
  ): Promise<DualStreamRunResult> {
    if (!this.drafter) {
      throw new Error('generateDualStream requires an attached drafter');
    }
    const idsA = this.encodePrompt(promptA, opts);
    const idsB = this.encodePrompt(promptB, opts);
    return runPipelinedDualStream(this.decoder, this.drafter, this.tokenizer, idsA, idsB, opts);
  }
}

/**
 * Instantiates a ready-to-run `TsunamiRuntime` on WebGPU + optional WebNN ANE.
 */
export async function createTsunamiRuntime(config: TsunamiRuntimeConfig): Promise<TsunamiRuntime> {
  const {
    maxSeq = 512,
    maxBatch = 16,
    numStreams = 1,
    useProgressiveLmHead = true,
    draftBackend = 'auto',
    webnnQuantize = 'int8',
    draftScoring = 'auto',
  } = config;

  let device = config.gpuDevice;
  let subgroupSize = 32;
  let gpuErrors: string[] = [];
  if (!device) {
    const gpu = await requestGpuDevice();
    device = gpu.device;
    subgroupSize = gpu.subgroupSize;
    gpuErrors = gpu.gpuErrors;
  }

  const gguf: GgufArtifact = typeof config.target === 'string'
    ? await loadGgufFromUrl(config.target, { onProgress: config.onDownloadProgress })
    : config.target;

  const decoderContract = config.decoderContract ?? await recognizeDecoder(gguf);

  let tokenizer: TokenizerLike;
  if (isTokenizerLike(config.tokenizer)) {
    tokenizer = config.tokenizer;
  } else if (typeof config.tokenizer === 'string') {
    const tokJson = await fetch(config.tokenizer).then((r) => r.text());
    tokenizer = await MagnitudeTokenizer.fromHfJson(tokJson, { architecture: decoderContract.family });
  } else if (config.tokenizer) {
    tokenizer = await MagnitudeTokenizer.fromHfJson(config.tokenizer, { architecture: decoderContract.family });
  } else {
    tokenizer = await MagnitudeTokenizer.fromGguf(gguf);
  }

  let draftArtifact: DraftArtifact | null = null;
  let draftDefinition: DraftDefinition | null = config.draftDefinition ?? null;
  if (config.draft && draftBackend !== 'none') {
    if (typeof config.draft === 'string') {
      if (config.draft.endsWith('.gguf')) {
        draftArtifact = await loadGgufFromUrl(config.draft);
      } else {
        const ab = await fetch(config.draft).then((r) => r.arrayBuffer());
        draftArtifact = parseSafetensors(ab);
      }
    } else {
      draftArtifact = config.draft;
    }
    if (!draftDefinition) {
      draftDefinition = await recognizeDraft(draftArtifact, decoderContract, config.draftOverrides);
    }
  }

  const decoder = new WebGpuDecoderExecutor(device, gguf, decoderContract, {
    maxSeq,
    maxBatch,
    tapLayers: draftDefinition ? draftDefinition.taps : null,
    numStreams,
    useProgressiveLmHead,
    subgroupSize,
  });

  let drafter: DraftExecutor | null = null;
  if (draftArtifact && draftDefinition && draftBackend !== 'none') {
    const scoreOnNpu = draftScoring === 'npu' || (draftScoring === 'auto' && numStreams > 1);
    const tryWebNn = draftBackend === 'webnn' || (draftBackend === 'auto' && typeof navigator !== 'undefined' && !!navigator.ml);
    if (tryWebNn) {
      try {
        const mlCtx = config.mlContext
          ?? (await navigator.ml!.createContext({ deviceType: 'npu', powerPreference: 'high-performance' }));
        drafter = await new WebNnDraftExecutor(mlCtx, draftArtifact, draftDefinition, {
          maxCtxSeq: maxSeq,
          quantize: webnnQuantize,
          lmHead: scoreOnNpu ? outputHead(gguf, decoderContract) : null,
          numStreams,
          useIoSurface: true,
        }).init();
      } catch (err) {
        if (draftBackend === 'webnn') throw err;
      }
    }
    if (!drafter) {
      drafter = await new WebGpuDraftExecutor(device, draftArtifact, draftDefinition, {
        maxCtxSeq: maxSeq,
      }).init();
    }
  }

  return new TsunamiRuntime({
    decoderContract,
    draftDefinition,
    tokenizer,
    decoder,
    drafter,
    gpuErrors,
  });
}
