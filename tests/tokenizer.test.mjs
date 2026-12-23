import test from 'node:test';
import assert from 'node:assert/strict';
import { BpeTokenizer } from '../src/core/tokenizer.ts';

test('Byte-level BPE round-trips text, respects special tokens, and guards against non-special </s> EOS', () => {
  const tokJson = {
    model: {
      vocab: {
        'H': 0, 'e': 1, 'l': 2, 'o': 3, 'He': 4, 'll': 5, 'Hell': 6, 'Hello': 7,
        '\u0120': 8, 'w': 9, 'r': 10, 'd': 11, '\u0120w': 12, 'or': 13, 'ld': 14, '\u0120world': 15,
        '</s>': 16, // regular non-special vocab entry (like Qwen2.5!)
      },
      merges: ['H e', 'l l', 'He ll', 'Hell o', '\u0120 w', 'o r', 'l d', '\u0120w or', '\u0120wor ld'],
    },
    added_tokens: [
      { id: 100, content: '<|im_start|>', special: true },
      { id: 101, content: '<|im_end|>', special: true },
    ],
  };

  const tok = new BpeTokenizer(tokJson);
  assert.equal(tok.mode, 'byte_bpe');
  assert.ok(tok.eosIds.has(101), '<|im_end|> special token must be EOS');
  assert.ok(!tok.eosIds.has(16), 'non-special </s> must NOT be auto-detected as EOS');

  const ids = tok.encode('<|im_start|>Hello world<|im_end|>');
  assert.equal(ids[0], 100);
  assert.equal(ids[ids.length - 1], 101);
  assert.equal(tok.decode(ids), 'Hello world');
  assert.equal(tok.decode(ids, { skipSpecialTokens: false }), '<|im_start|>Hello world<|im_end|>');
});

test('SentencePiece merge-BPE (Gemma-3 style) and score-BPE (Nanbeige/Llama style) round-trip with byte fallback', () => {
  // Merge-based SPM (Gemma-3 style)
  const spmMerge = new BpeTokenizer(null, {
    mode: 'spm',
    tokens: ['<bos>', '<eos>', '\u2581', 'h', 'i', '\u2581h', '\u2581hi', '<0x0A>', '<start_of_turn>', '<end_of_turn>'],
    merges: ['\u2581 h', '\u2581h i'],
    tokenTypes: [3, 3, 1, 1, 1, 1, 1, 6, 3, 3],
    bosId: 0,
    eosId: 1,
    addSpacePrefix: true,
  });
  const mIds = spmMerge.encode('<bos>hi\n<end_of_turn>');
  assert.deepEqual(mIds, [0, 6, 7, 9]);
  assert.equal(spmMerge.decode(mIds), ' hi\n');

  // Score-based SPM (no merges, scores rank merges)
  const spmScore = new BpeTokenizer(null, {
    mode: 'spm',
    tokens: ['<unk>', '<s>', '</s>', '\u2581', 'a', 'b', '\u2581a', '\u2581ab'],
    scores: [0, 0, 0, -10, -10, -10, -2, -1],
    tokenTypes: [2, 3, 3, 1, 1, 1, 1, 1],
    bosId: 1,
    eosId: 2,
    addSpacePrefix: true,
  });
  assert.deepEqual(spmScore.encode('ab'), [7]);
  assert.equal(spmScore.decode([7]), ' ab');
});

test('BpeTokenizer.fromGguf builds directly from GGUF metadata without external tokenizer.json', () => {
  const mockGguf = {
    meta: {
      'general.architecture': 'gemma3',
      'tokenizer.ggml.model': 'llama',
      'tokenizer.ggml.bos_token_id': 0,
      'tokenizer.ggml.eos_token_id': 1,
      'tokenizer.ggml.add_space_prefix': false,
    },
    readMetaArray(key) {
      if (key === 'tokenizer.ggml.tokens') return ['<bos>', '<eos>', 'h', 'i', 'hi'];
      if (key === 'tokenizer.ggml.merges') return ['h i'];
      if (key === 'tokenizer.ggml.token_type') return [3, 3, 1, 1, 1];
      return null;
    },
  };
  const tok = BpeTokenizer.fromGguf(mockGguf);
  assert.equal(tok.mode, 'spm');
  assert.deepEqual(tok.encode('hi'), [4]);
  assert.equal(tok.decode([4]), 'hi');
  assert.ok(tok.eosIds.has(1));
});

test('formatChatForFamily formats LFM, Gemma, Llama-3, Qwen3, and ChatML templates accurately', () => {
  const tok = new BpeTokenizer({
    model: { vocab: { '<bos>': 0, '<think>': 1 } },
    added_tokens: [],
  });
  const lfm = tok.formatChatForFamily('lfm3', 'Hi', { thinking: false });
  assert.ok(lfm.startsWith('<|startoftext|>'));
  assert.ok(lfm.endsWith('<|im_start|>assistant\n<think></think>'));

  const gemma = tok.formatChatForFamily('gemma3', 'Hi');
  assert.ok(gemma.includes('<start_of_turn>user\n'));
  assert.ok(gemma.endsWith('<start_of_turn>model\n'));

  const qwen3 = tok.formatChatForFamily('qwen3', 'Hi', { thinking: false });
  assert.ok(qwen3.endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n'));

  const llamaTok = new BpeTokenizer({
    model: { vocab: { '<|begin_of_text|>': 0, '<|start_header_id|>': 1 } },
    added_tokens: [],
  });
  const llama = llamaTok.formatChatForFamily('llama', 'Hi');
  assert.ok(llama.includes('<|start_header_id|>user<|end_header_id|>'));
});
