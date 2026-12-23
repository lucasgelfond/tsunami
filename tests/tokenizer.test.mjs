import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { MagnitudeTokenizer } from '../src/core/magnitude-wasm.ts';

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

test('MagnitudeTokenizer.fromHfJson round-trips ByteBPE text and special tokens in WASM', async () => {
  const tokJson = {
    version: '1.0',
    truncation: null,
    padding: null,
    added_tokens: [
      { id: 17, content: '<|im_start|>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
      { id: 18, content: '<|im_end|>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
    ],
    normalizer: null,
    pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: false },
    post_processor: null,
    decoder: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: false },
    model: {
      type: 'BPE',
      vocab: {
        'H': 0, 'e': 1, 'l': 2, 'o': 3, 'He': 4, 'll': 5, 'Hell': 6, 'Hello': 7,
        '\u0120': 8, 'w': 9, 'r': 10, 'd': 11, '\u0120w': 12, 'or': 13, 'ld': 14, '\u0120wor': 15, '\u0120world': 16,
      },
      merges: [['H', 'e'], ['l', 'l'], ['He', 'll'], ['Hell', 'o'], ['\u0120', 'w'], ['o', 'r'], ['l', 'd'], ['\u0120w', 'or'], ['\u0120wor', 'ld']],
    },
  };

  const tok = await MagnitudeTokenizer.fromHfJson(tokJson, { eosToken: '<|im_end|>' });
  assert.ok(tok.eosIds.has(18), '<|im_end|> special token must be EOS');
  const ids = tok.encode('<|im_start|>Hello world<|im_end|>');
  assert.equal(ids[0], 17);
  assert.equal(ids[ids.length - 1], 18);
  assert.equal(tok.decode(ids), 'Hello world');
  assert.equal(tok.decode(ids, { skipSpecialTokens: false }), '<|im_start|>Hello world<|im_end|>');
  tok.free();
});

test('MagnitudeTokenizer.fromGguf decodes real LFM 3 ByteBPE + Jinja chat_template via Magnitude WASM', async (t) => {
  const p = new URL('../web/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf', import.meta.url).pathname;
  if (!fs.existsSync(p)) return t.skip('LFM3 GGUF not downloaded locally');

  const tok = await MagnitudeTokenizer.fromGguf(readGgufPrefix(p));
  assert.equal(tok.vocabSize, 128000);
  assert.ok(tok.eosIds.size >= 1);
  assert.ok(tok.chatTemplate && tok.chatTemplate.length > 0);

  const formatted = tok.formatChat([
    { role: 'system', content: 'You are helpful.' },
    { role: 'user', content: 'Hello world!' },
  ], { addGenerationPrompt: true, thinking: false });
  assert.ok(formatted.includes('<|im_start|>user\nHello world!<|im_end|>'));
  assert.ok(formatted.includes('<|im_start|>assistant\n'));

  const ids = tok.encodeSequence(formatted);
  assert.ok(ids.length > 10);
  assert.equal(tok.decode(ids, { skipSpecialTokens: false }), formatted);
  tok.free();
});

test('MagnitudeTokenizer.fromGguf decodes real Nanbeige 4.3 SentencePiece BPE + non-thinking Jinja template via Magnitude WASM', async (t) => {
  const p = new URL('../web/models/nanbeige/Nanbeige4.3-3B-Q4_K_M.gguf', import.meta.url).pathname;
  if (!fs.existsSync(p)) return t.skip('Nanbeige GGUF not downloaded locally');

  const tok = await MagnitudeTokenizer.fromGguf(readGgufPrefix(p));
  assert.equal(tok.vocabSize, 166144);
  assert.equal(tok.bosId, 166100);
  assert.ok(tok.eosIds.has(166101));

  const formatted = tok.formatChat([
    { role: 'system', content: 'You are helpful.' },
    { role: 'user', content: 'Hello world!' },
  ], { addGenerationPrompt: true, thinking: false });
  assert.ok(formatted.endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n'));

  const ids = tok.encodeSequence(formatted);
  assert.equal(ids[0], 166100);
  assert.equal(tok.decode(ids, { skipSpecialTokens: false }), formatted);
  tok.free();
});
