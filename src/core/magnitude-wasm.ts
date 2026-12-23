// Browser + Node loader and TypeScript wrapper for `crates/tsunami-magnitude-wasm`.
//
// Exposes Magnitude's real Rust crates compiled to WebAssembly:
//   - `magnitude-artifacts` (in-memory GGUF header & tensor directory reader)
//   - `magnitude-family-registry` + `magnitude-family-dflash` (all 12+ target families & DFlash/DFlash2)
//   - `magnitude-chat` (`ByteBpeTokenizer` + `gguf_byte_bpe`, including SentencePiece BPE)
//   - `minijinja` (renders the GGUF's embedded `tokenizer.chat_template` Jinja directly)

import initWasm, {
  MagnitudeTokenizer as RawMagnitudeTokenizer,
  inspect_gguf_decoder,
  inspect_gguf_dflash,
  parse_gguf_directory,
  type InitOutput,
} from '../../web/pkg/tsunami-magnitude/tsunami_magnitude_wasm.js';
import type { GgufArtifact } from './gguf.ts';

let wasmInitPromise: Promise<InitOutput> | null = null;
let wasmReady = false;

/**
 * Lazily initializes the Magnitude WASM module once (works identically in
 * browser ES modules and Node.js `node --test`).
 */
export async function initMagnitudeWasm(): Promise<InitOutput> {
  if (!wasmInitPromise) {
    wasmInitPromise = (async () => {
      const wasmUrl = new URL('../../web/pkg/tsunami-magnitude/tsunami_magnitude_wasm_bg.wasm', import.meta.url);
      if (wasmUrl.protocol === 'file:') {
        const nodeFsSpec = 'node:fs';
        const fs = await (import(nodeFsSpec) as Promise<{ readFileSync(p: URL): Uint8Array }>);
        const bytes = fs.readFileSync(wasmUrl);
        const out = await initWasm({ module_or_path: bytes });
        wasmReady = true;
        return out;
      }
      const out = await initWasm({ module_or_path: wasmUrl });
      wasmReady = true;
      return out;
    })();
  }
  return wasmInitPromise;
}

export function isMagnitudeWasmReady(): boolean {
  return wasmReady;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool' | string;
  content: string;
}

export interface EncodeOptions {
  addSpecial?: boolean;
}

export interface DecodeOptions {
  skipSpecialTokens?: boolean;
}

export interface FormatChatOptions {
  addGenerationPrompt?: boolean;
  thinking?: boolean;
}

export interface TokenizerLike {
  readonly bosId: number | null;
  readonly eosIds: Set<number>;
  readonly vocabSize: number;
  readonly chatTemplate?: string | null;
  encode(text: string, opts?: EncodeOptions): number[];
  encodeSequence?(text: string): number[];
  decode(ids: number[] | Uint32Array | Int32Array, opts?: DecodeOptions): string;
  formatChat?(messages: ChatMessage[], opts?: FormatChatOptions): string;
}

export function extractGgufHeaderBytes(gguf: GgufArtifact | Uint8Array): Uint8Array {
  if (gguf instanceof Uint8Array) return gguf;
  if (gguf.u8 && gguf.dataOffset > 0 && gguf.u8.byteLength >= gguf.dataOffset) {
    return gguf.u8.subarray(0, gguf.dataOffset);
  }
  if (gguf.u8) return gguf.u8;
  throw new Error('GgufArtifact does not contain raw header bytes (`u8`) for Magnitude WASM');
}

export interface MagnitudeInspectedDecoder {
  family: string;
  architecture: string | null;
  data_offset: number;
  definition: Record<string, unknown>;
  tensors: Array<{
    name: string;
    shape: number[];
    encoding: unknown;
    offset: number;
    nbytes: number;
  }>;
  chat_template: string | null;
  metadata: Record<string, unknown>;
}

export interface MagnitudeInspectedDraft {
  data_offset: number;
  definition: Record<string, unknown>;
  tensors: Array<{
    name: string;
    shape: number[];
    encoding: unknown;
    offset: number;
    nbytes: number;
  }>;
}

export async function inspectDecoderWithMagnitude(
  gguf: GgufArtifact | Uint8Array,
): Promise<MagnitudeInspectedDecoder> {
  await initMagnitudeWasm();
  const headerBytes = extractGgufHeaderBytes(gguf);
  return JSON.parse(inspect_gguf_decoder(headerBytes)) as MagnitudeInspectedDecoder;
}

export function inspectDecoderWithMagnitudeSync(
  gguf: GgufArtifact | Uint8Array,
): MagnitudeInspectedDecoder {
  if (!wasmReady) {
    throw new Error('Magnitude WASM not initialized; call `await initMagnitudeWasm()` first');
  }
  const headerBytes = extractGgufHeaderBytes(gguf);
  return JSON.parse(inspect_gguf_decoder(headerBytes)) as MagnitudeInspectedDecoder;
}

export async function inspectDflashWithMagnitude(
  draftGguf: GgufArtifact | Uint8Array,
  targetFamily: string,
  targetDefinition: Record<string, unknown>,
): Promise<MagnitudeInspectedDraft> {
  await initMagnitudeWasm();
  const headerBytes = extractGgufHeaderBytes(draftGguf);
  return JSON.parse(
    inspect_gguf_dflash(headerBytes, targetFamily, JSON.stringify(targetDefinition)),
  ) as MagnitudeInspectedDraft;
}

export async function parseGgufDirectoryWithMagnitude(
  gguf: GgufArtifact | Uint8Array,
): Promise<Record<string, unknown>> {
  await initMagnitudeWasm();
  const headerBytes = extractGgufHeaderBytes(gguf);
  return JSON.parse(parse_gguf_directory(headerBytes)) as Record<string, unknown>;
}

export interface HfTokenizerOptions {
  chatTemplate?: string | null;
  bosToken?: string | null;
  eosToken?: string | null;
  architecture?: string | null;
}

/**
 * Browser & Node tokenizer backed by Magnitude's real `magnitude-chat`
 * (`ByteBpeTokenizer` + `gguf_byte_bpe`) and GGUF Jinja chat template renderer.
 */
export class MagnitudeTokenizer implements TokenizerLike {
  private readonly raw: RawMagnitudeTokenizer;
  readonly bosId: number | null;
  readonly eosIds: Set<number>;
  readonly vocabSize: number;
  readonly chatTemplate: string | null;

  private constructor(raw: RawMagnitudeTokenizer) {
    this.raw = raw;
    const b = raw.bosId();
    this.bosId = b === undefined ? null : b;
    this.eosIds = new Set(Array.from(raw.eosIds()));
    this.vocabSize = raw.vocabSize();
    this.chatTemplate = raw.chatTemplate() ?? null;
  }

  /**
   * Constructs a tokenizer directly from a GGUF header via Magnitude's
   * `magnitude-chat::artifacts::gguf_byte_bpe` (supports ByteBPE, SentencePiece
   * score-BPE, Qwen, LFM, Gemma, Llama, Nanbeige, etc. with zero external JSON).
   */
  static async fromGguf(gguf: GgufArtifact | Uint8Array): Promise<MagnitudeTokenizer> {
    await initMagnitudeWasm();
    const headerBytes = extractGgufHeaderBytes(gguf);
    return new MagnitudeTokenizer(RawMagnitudeTokenizer.fromGgufHeader(headerBytes));
  }

  /**
   * Constructs a tokenizer from a HuggingFace `tokenizer.json` string or object.
   */
  static async fromHfJson(
    json: string | Record<string, unknown>,
    opts: HfTokenizerOptions = {},
  ): Promise<MagnitudeTokenizer> {
    await initMagnitudeWasm();
    const str = typeof json === 'string' ? json : JSON.stringify(json);
    return new MagnitudeTokenizer(
      RawMagnitudeTokenizer.fromHfJson(
        str,
        opts.chatTemplate ?? null,
        opts.bosToken ?? null,
        opts.eosToken ?? null,
        opts.architecture ?? null,
      ),
    );
  }

  encode(text: string, { addSpecial = true }: EncodeOptions = {}): number[] {
    return Array.from(this.raw.encode(text, addSpecial));
  }

  encodeSequence(text: string): number[] {
    return Array.from(this.raw.encodeSequence(text));
  }

  decode(
    ids: number[] | Uint32Array | Int32Array,
    { skipSpecialTokens = true }: DecodeOptions = {},
  ): string {
    const arr = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
    return this.raw.decode(arr, skipSpecialTokens);
  }

  formatChat(
    messages: ChatMessage[],
    { addGenerationPrompt = true, thinking = false }: FormatChatOptions = {},
  ): string {
    return this.raw.renderChat(JSON.stringify(messages), addGenerationPrompt, thinking);
  }

  free(): void {
    this.raw.free();
  }
}
