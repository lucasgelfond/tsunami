// Ambient declarations for the wasm-pack output built into `web/pkg/tsunami-magnitude/`
// (gitignored so clean CI checkouts can typecheck without building Rust -> WASM first).
declare module '*/tsunami_magnitude_wasm.js' {
  export class MagnitudeTokenizer {
    private constructor();
    free(): void;
    bosId(): number | undefined;
    chatTemplate(): string | undefined;
    decode(ids: Uint32Array, skip_special: boolean): string;
    encodeSequence(text: string): Uint32Array;
    encode(text: string, recognize_special: boolean): Uint32Array;
    eosIds(): Uint32Array;
    static fromGgufHeader(header_bytes: Uint8Array): MagnitudeTokenizer;
    static fromHfJson(
      tokenizer_json: string,
      chat_template?: string | null,
      bos_token?: string | null,
      eos_token?: string | null,
      architecture?: string | null,
    ): MagnitudeTokenizer;
    renderChat(messages_json: string, add_generation_prompt: boolean, enable_thinking: boolean): string;
    vocabSize(): number;
  }

  export function gguf_vocab_len(header_bytes: Uint8Array): number;
  export function inspect_gguf_decoder(header_bytes: Uint8Array): string;
  export function inspect_gguf_dflash(
    draft_header_bytes: Uint8Array,
    target_family: string,
    target_definition_json: string,
  ): string;
  export function parse_gguf_directory(header_bytes: Uint8Array): string;

  export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

  export interface InitOutput {
    readonly memory: WebAssembly.Memory;
  }

  export default function init(
    module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>,
  ): Promise<InitOutput>;
}
