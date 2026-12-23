// Universal Pure-JS Tokenizer supporting:
//   - HuggingFace `tokenizer.json` (GPT-2 Byte-Level BPE AND SentencePiece/Metaspace BPE/Unigram)
//   - GGUF-embedded tokenizers (`BpeTokenizer.fromGguf(gguf)`) — zero external tokenizer.json required!
//   - Auto-detected EOS/BOS/special tokens + family-aware chat formatting (Qwen, LFM, Llama, Gemma, ChatML).

import type { GgufArtifact } from './gguf.ts';

export type TokenizerMode = 'byte_bpe' | 'spm';

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | string;
  content: string;
}

export interface HfTokenizerJson {
  model?: {
    vocab?: Record<string, number> | Array<[string, number]>;
    merges?: Array<string | [string, string]>;
  };
  added_tokens?: Array<{ content: string; id: number; special?: boolean }>;
  pre_tokenizer?: unknown;
  decoder?: unknown;
}

export interface TokenizerOptions {
  tokens?: string[];
  merges?: Array<string | [string, string]>;
  scores?: Float32Array | number[] | null;
  tokenTypes?: Int32Array | Uint32Array | number[] | null;
  mode?: TokenizerMode;
  preHint?: string;
  bosId?: number | null;
  eosId?: number | null;
  eotId?: number | null;
  addBos?: boolean;
  addSpacePrefix?: boolean;
}

export interface TokenizerLike {
  readonly eosIds: ReadonlySet<number>;
  encode(text: string, opts?: { addBos?: boolean }): number[];
  decode(ids: ArrayLike<number> | Iterable<number>, opts?: { skipSpecialTokens?: boolean }): string;
}

function buildByteToUnicode(): { b2u: string[]; u2b: Map<string, number> } {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u: string[] = new Array(256);
  const u2b = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    b2u[bs[i]] = ch;
    u2b.set(ch, bs[i]);
  }
  return { b2u, u2b };
}

const { b2u: BYTE_TO_CHAR, u2b: CHAR_TO_BYTE } = buildByteToUnicode();

const KNOWN_EOS_STRINGS = [
  '<|im_end|>',
  '<|endoftext|>',
  '<|eot_id|>',
  '<|end_of_text|>',
  '<end_of_turn>',
  '<eos>',
  '</s>',
  '<|end|>',
  '<|return|>',
];

export class BpeTokenizer implements TokenizerLike {
  readonly vocab: Map<string, number>;
  readonly idToToken: string[];
  readonly scores: Float32Array | number[] | null;
  readonly mode: TokenizerMode;
  readonly addBos: boolean;
  readonly bosId: number | null;
  readonly addSpacePrefix: boolean;
  readonly specialTokens: Map<string, number>;
  readonly addedTokenMatch: Map<string, number>;
  readonly merges: Map<string, number>;
  readonly utf8Enc: TextEncoder;
  readonly utf8Dec: TextDecoder;
  readonly bpeCache: Map<string, string[]>;
  readonly pat: RegExp;
  readonly eosIds: Set<number>;

  constructor(json: HfTokenizerJson | null, opts: TokenizerOptions = {}) {
    this.vocab = new Map();
    this.idToToken = [];
    this.scores = opts.scores || null;
    this.mode = opts.mode || 'byte_bpe';
    this.addBos = !!opts.addBos;
    this.bosId = opts.bosId ?? null;
    this.addSpacePrefix = opts.addSpacePrefix ?? (this.mode === 'spm');

    if (json && json.model && json.model.vocab) {
      if (Array.isArray(json.model.vocab)) {
        // Unigram / SentencePiece tokenizer.json: [[piece, score], ...]
        this.mode = 'spm';
        const scoresArr = new Float32Array(json.model.vocab.length);
        this.scores = scoresArr;
        for (let id = 0; id < json.model.vocab.length; id++) {
          const [tok, sc] = json.model.vocab[id];
          this.vocab.set(tok, id);
          this.idToToken[id] = tok;
          scoresArr[id] = sc;
        }
      } else {
        for (const [tok, id] of Object.entries(json.model.vocab)) {
          this.vocab.set(tok, id);
          this.idToToken[id] = tok;
        }
        // Detect SentencePiece Metaspace BPE (e.g. Gemma 2/3, Mistral SPM)
        if (this.vocab.has('\u2581') || this.vocab.has('<0x0A>')) {
          const preStr = JSON.stringify(json.pre_tokenizer || '');
          const decStr = JSON.stringify(json.decoder || '');
          if (!preStr.includes('ByteLevel') && (decStr.includes('Replace') || decStr.includes('Metaspace') || this.vocab.has('<0x0A>'))) {
            this.mode = 'spm';
            this.addSpacePrefix = preStr.includes('prepend_scheme') ? !preStr.includes('"never"') : true;
          }
        }
      }
    }

    this.specialTokens = new Map();
    this.addedTokenMatch = new Map();
    if (json && Array.isArray(json.added_tokens)) {
      for (const at of json.added_tokens) {
        this.vocab.set(at.content, at.id);
        this.idToToken[at.id] = at.content;
        this.addedTokenMatch.set(at.content, at.id);
        if (at.special) this.specialTokens.set(at.content, at.id);
      }
    }
    if (opts.tokens) {
      for (let id = 0; id < opts.tokens.length; id++) {
        const tok = opts.tokens[id];
        this.vocab.set(tok, id);
        this.idToToken[id] = tok;
        const ttype = opts.tokenTypes ? opts.tokenTypes[id] : 1;
        // GGML token_type: 3 = CONTROL, 4 = USER_DEFINED
        if (ttype === 3 || ttype === 4) {
          this.addedTokenMatch.set(tok, id);
          if (ttype === 3) this.specialTokens.set(tok, id);
        }
      }
    }

    this.merges = new Map();
    const rawMerges = (json && json.model && json.model.merges) || opts.merges || [];
    for (let i = 0; i < rawMerges.length; i++) {
      const m = rawMerges[i];
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
      this.merges.set(key, i);
    }

    this.utf8Enc = new TextEncoder();
    this.utf8Dec = new TextDecoder('utf-8', { fatal: false });
    this.bpeCache = new Map();

    const preHint = opts.preHint || JSON.stringify(json?.pre_tokenizer || '');
    this.pat = (preHint.includes('{1,3}') || preHint.includes('llama') || preHint.includes('qwen') || preHint.includes('lfm'))
      ? /'(?:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu
      : /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

    const eosList: number[] = [];
    if (opts.eosId !== undefined && opts.eosId !== null) eosList.push(opts.eosId);
    if (opts.eotId !== undefined && opts.eotId !== null) eosList.push(opts.eotId);
    for (const s of KNOWN_EOS_STRINGS) {
      const id = this.vocab.get(s);
      if (id !== undefined && (this.specialTokens.size === 0 || this.specialTokens.has(s))) {
        eosList.push(id);
      }
    }
    if (eosList.length === 0) eosList.push(2);
    this.eosIds = new Set(eosList);
  }

  /**
   * Constructs a tokenizer directly from a parsed GGUF file — no external `tokenizer.json` needed!
   */
  static fromGguf(gguf: GgufArtifact): BpeTokenizer {
    const meta = gguf.meta;
    const tokens = gguf.readMetaArray('tokenizer.ggml.tokens') as string[] | null;
    if (!tokens || tokens.length === 0) {
      throw new Error('GGUF file does not contain embedded tokenizer.ggml.tokens');
    }
    const merges = (gguf.readMetaArray('tokenizer.ggml.merges') as string[] | null) || [];
    const scores = gguf.readMetaArray('tokenizer.ggml.scores') as Float32Array | number[] | null;
    const tokenTypes = gguf.readMetaArray('tokenizer.ggml.token_type') as Int32Array | Uint32Array | number[] | null;
    const ggmlModel = String(meta['tokenizer.ggml.model'] || 'gpt2');
    const pre = String(meta['tokenizer.ggml.pre'] || '');
    const isSpm = ggmlModel === 'llama' || ggmlModel === 't5'
      || (ggmlModel === 'gpt2' && merges.length === 0 && scores !== null)
      || (meta['tokenizer.ggml.metaspace.prepend_scheme'] !== undefined && !tokens.includes('\u0120the') && tokens.includes('\u2581'));

    const addSpacePrefix = meta['tokenizer.ggml.add_space_prefix'] !== undefined
      ? !!meta['tokenizer.ggml.add_space_prefix']
      : (isSpm && meta['tokenizer.ggml.metaspace.prepend_scheme'] !== 'never');

    return new BpeTokenizer(null, {
      tokens,
      merges,
      scores,
      tokenTypes,
      mode: isSpm ? 'spm' : 'byte_bpe',
      preHint: `${pre} ${String(meta['general.architecture'] || '')}`,
      bosId: meta['tokenizer.ggml.bos_token_id'] as number | undefined,
      eosId: meta['tokenizer.ggml.eos_token_id'] as number | undefined,
      eotId: meta['tokenizer.ggml.eot_token_id'] as number | undefined,
      addBos: !!meta['tokenizer.ggml.add_bos_token'],
      addSpacePrefix,
    });
  }

  _bpe(token: string): string[] {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;

    let word = Array.from(token);
    if (word.length <= 1) return word;

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestPair: [string, string] | null = null;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.merges.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = [word[i], word[i + 1]];
        }
      }
      if (!bestPair) break;

      const [first, second] = bestPair;
      const next: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(first + second);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    this.bpeCache.set(token, word);
    return word;
  }

  _encodeSpmChunk(chunk: string, isFirst: boolean): number[] {
    if (!chunk) return [];
    const normalized = ((isFirst && this.addSpacePrefix && !chunk.startsWith(' ')) ? '\u2581' : '')
      + chunk.replace(/ /g, '\u2581');

    // If merges exist (Gemma 2/3 SPM BPE), run BPE merges on characters + byte fallback
    if (this.merges.size > 0) {
      const chars = Array.from(normalized);
      const syms: string[] = [];
      for (const ch of chars) {
        if (this.vocab.has(ch)) {
          syms.push(ch);
        } else {
          const bytes = this.utf8Enc.encode(ch);
          for (const b of bytes) {
            syms.push(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`);
          }
        }
      }
      while (syms.length > 1) {
        let bestRank = Infinity;
        let bestIdx = -1;
        for (let i = 0; i < syms.length - 1; i++) {
          const rank = this.merges.get(`${syms[i]} ${syms[i + 1]}`);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestIdx = i;
          }
        }
        if (bestIdx === -1) break;
        syms.splice(bestIdx, 2, syms[bestIdx] + syms[bestIdx + 1]);
      }
      const out: number[] = [];
      for (const s of syms) {
        const id = this.vocab.get(s);
        if (id !== undefined) out.push(id);
      }
      return out;
    }

    // Score-based SentencePiece BPE merge (Llama-2 / Mistral / classic SPM)
    const chars = Array.from(normalized);
    const syms: Array<{ text: string; id: number }> = [];
    for (const ch of chars) {
      const id = this.vocab.get(ch);
      if (id !== undefined) {
        syms.push({ text: ch, id });
      } else {
        const bytes = this.utf8Enc.encode(ch);
        for (const b of bytes) {
          const hex = `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`;
          const bid = this.vocab.get(hex);
          if (bid !== undefined) syms.push({ text: hex, id: bid });
        }
      }
    }
    while (syms.length > 1) {
      let bestScore = -Infinity;
      let bestIdx = -1;
      let bestId = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const merged = syms[i].text + syms[i + 1].text;
        const id = this.vocab.get(merged);
        if (id !== undefined) {
          const sc = this.scores ? this.scores[id] : -id;
          if (sc > bestScore) {
            bestScore = sc;
            bestIdx = i;
            bestId = id;
          }
        }
      }
      if (bestIdx === -1) break;
      syms.splice(bestIdx, 2, { text: syms[bestIdx].text + syms[bestIdx + 1].text, id: bestId });
    }
    return syms.map((s) => s.id);
  }

  encode(text: string, { addBos = false }: { addBos?: boolean } = {}): number[] {
    const specials = Array.from(this.addedTokenMatch.keys()).filter((s) => s.length > 0).sort((a, b) => b.length - a.length);
    const ids: number[] = [];
    if (addBos && this.bosId !== null && this.bosId !== undefined) {
      ids.push(this.bosId);
    }

    let firstText = true;
    const encodeChunk = (chunk: string): void => {
      if (!chunk) return;
      if (this.mode === 'spm') {
        const spmIds = this._encodeSpmChunk(chunk, firstText);
        for (const id of spmIds) ids.push(id);
        firstText = false;
        return;
      }
      firstText = false;
      const matches = chunk.match(this.pat);
      if (!matches) return;
      for (const piece of matches) {
        const bytes = this.utf8Enc.encode(piece);
        let mapped = '';
        for (let i = 0; i < bytes.length; i++) mapped += BYTE_TO_CHAR[bytes[i]];
        for (const sub of this._bpe(mapped)) {
          const id = this.vocab.get(sub);
          if (id !== undefined) ids.push(id);
        }
      }
    };

    let pos = 0;
    while (pos < text.length) {
      let foundSpec: string | null = null;
      let foundIdx = -1;
      for (const sp of specials) {
        const idx = text.indexOf(sp, pos);
        if (idx !== -1 && (foundIdx === -1 || idx < foundIdx)) {
          foundIdx = idx;
          foundSpec = sp;
        }
      }
      if (foundIdx === -1 || foundSpec === null) {
        encodeChunk(text.slice(pos));
        break;
      }
      if (foundIdx > pos) encodeChunk(text.slice(pos, foundIdx));
      ids.push(this.addedTokenMatch.get(foundSpec)!);
      pos = foundIdx + foundSpec.length;
    }
    return ids;
  }

  decode(ids: ArrayLike<number> | Iterable<number>, { skipSpecialTokens = true }: { skipSpecialTokens?: boolean } = {}): string {
    const idList = Array.isArray(ids) ? ids : Array.from(ids as Iterable<number>);
    if (this.mode === 'spm') {
      const bytes: number[] = [];
      for (const id of idList) {
        const tok = this.idToToken[id];
        if (!tok) continue;
        if (skipSpecialTokens && this.specialTokens.has(tok)) continue;
        if (tok.length === 6 && tok.startsWith('<0x') && tok.endsWith('>')) {
          const b = parseInt(tok.slice(3, 5), 16);
          if (!Number.isNaN(b)) { bytes.push(b); continue; }
        }
        const piece = tok.replace(/\u2581/g, ' ');
        const enc = this.utf8Enc.encode(piece);
        for (let i = 0; i < enc.length; i++) bytes.push(enc[i]);
      }
      return this.utf8Dec.decode(new Uint8Array(bytes));
    }

    const bytes: number[] = [];
    for (const id of idList) {
      const tok = this.idToToken[id];
      if (!tok) continue;
      if (skipSpecialTokens && this.specialTokens.has(tok)) continue;
      for (const ch of tok) {
        const b = CHAR_TO_BYTE.get(ch);
        if (b !== undefined) bytes.push(b);
      }
    }
    return this.utf8Dec.decode(new Uint8Array(bytes));
  }

  formatChat(userPrompt: string, systemPrompt = 'You are a helpful AI assistant.'): string {
    return `<|im_start|>system\n${systemPrompt}<|im_end|>\n<|im_start|>user\n${userPrompt}<|im_end|>\n<|im_start|>assistant\n`;
  }

  formatQwen3Chat(userPrompt: string, { systemPrompt = 'You are a helpful, concise AI assistant.', thinking = false }: { systemPrompt?: string; thinking?: boolean } = {}): string {
    const base = `<|im_start|>system\n${systemPrompt}<|im_end|>\n<|im_start|>user\n${userPrompt}<|im_end|>\n<|im_start|>assistant\n`;
    return thinking ? base : `${base}<think>\n\n</think>\n\n`;
  }

  formatLfm3Chat(messages: ChatMessage[], { systemPrompt = 'You are a helpful, concise assistant.', thinking = false }: { systemPrompt?: string; thinking?: boolean } = {}): string {
    let s = '<|startoftext|>';
    if (systemPrompt) s += `<|im_start|>system\n${systemPrompt}<|im_end|>\n`;
    for (const m of messages) {
      s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
    }
    s += '<|im_start|>assistant\n';
    s += thinking ? '<think>' : '<think></think>';
    return s;
  }

  /**
   * Generic family-aware chat template formatter (Qwen2/3, LFM2/3, Llama-3, Gemma 2/3/4, Phi, ChatML).
   */
  formatChatForFamily(
    family: string,
    messages: string | ChatMessage[],
    { systemPrompt = 'You are a helpful, concise assistant.', thinking = false }: { systemPrompt?: string; thinking?: boolean } = {},
  ): string {
    const msgs = typeof messages === 'string' ? [{ role: 'user', content: messages }] : messages;
    const f = (family || '').toLowerCase();

    if (f.startsWith('lfm')) {
      return this.formatLfm3Chat(msgs, { systemPrompt, thinking });
    }
    if (f.startsWith('gemma')) {
      const bos = this.vocab.has('<bos>') ? '<bos>' : '';
      let s = bos;
      for (let i = 0; i < msgs.length; i++) {
        const m = msgs[i];
        const role = m.role === 'assistant' ? 'model' : 'user';
        const content = (i === 0 && systemPrompt && role === 'user') ? `${systemPrompt}\n\n${m.content}` : m.content;
        s += `<start_of_turn>${role}\n${content}<end_of_turn>\n`;
      }
      s += '<start_of_turn>model\n';
      return s;
    }
    if (this.vocab.has('<|start_header_id|>')) {
      const bos = this.vocab.has('<|begin_of_text|>') ? '<|begin_of_text|>' : '';
      let s = bos;
      if (systemPrompt) s += `<|start_header_id|>system<|end_header_id|>\n\n${systemPrompt}<|eot_id|>`;
      for (const m of msgs) {
        s += `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content}<|eot_id|>`;
      }
      s += '<|start_header_id|>assistant<|end_header_id|>\n\n';
      return s;
    }
    // ChatML default (Qwen2/2.5/3, SmolLM, Nanbeige, etc.)
    let s = '';
    if (systemPrompt) s += `<|im_start|>system\n${systemPrompt}<|im_end|>\n`;
    for (const m of msgs) {
      s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
    }
    s += '<|im_start|>assistant\n';
    if ((f === 'qwen3' || f === 'qwen3moe' || f === 'nanbeige') && !thinking && this.vocab.has('<think>')) {
      s += '<think>\n\n</think>\n\n';
    }
    return s;
  }
}
