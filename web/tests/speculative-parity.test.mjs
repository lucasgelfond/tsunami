import test from 'node:test';
import assert from 'node:assert/strict';

// Node 22 does not expose Float16Array globally yet (Chrome Canary does);
// shim with Float32Array for deterministic speculative-runner contract tests.
globalThis.Float16Array ??= Float32Array;

const { CandidateSelector, topKOfParts } = await import('../src/core/draft-method.ts');
const {
  runTargetBaseline,
  runBlockSpeculative,
  runPipelinedDualStream,
} = await import('../src/core/speculative-runner.ts');

/** Deterministic pseudo-target decoder whose greedy output depends strictly on (stream, position, lastToken). */
function createMockTargetDecoder(sequenceForStream, { hidden = 8, nTaps = 2, maxBatch = 16, maxSeq = 256, eosId = 99 } = {}) {
  const streams = [new Map(), new Map()];
  return {
    maxSeq,
    maxBatch,
    totalWeightBytes: 1e6,
    pos: 0,
    streamPos: [0, 0],
    _gpuSel: null,
    attachGpuSelector(sel) { this._gpuSel = sel; },
    embedTokensNchwF16(ids) { return new Float16Array(hidden * ids.length); },
    embedTokensRowMajorF16(ids) { return new Float16Array(ids.length * hidden); },
    async prefill(promptIds, { captureTaps = false, stream = 0 } = {}) {
      streams[stream].clear();
      this.streamPos[stream] = promptIds.length;
      if (stream === 0) this.pos = promptIds.length;
      const firstToken = sequenceForStream(stream, 0);
      const tapsF16 = captureTaps ? new Float16Array(promptIds.length * nTaps * hidden) : undefined;
      return { firstToken, tapsF16, prefillMs: 1.0 };
    },
    async forward(tokenIds, startPos = this.pos, { captureTaps = false, stream = 0 } = {}) {
      const promptLen = 4;
      const out = new Uint32Array(tokenIds.length);
      for (let i = 0; i < tokenIds.length; i++) {
        const genIdx = (startPos - promptLen) + i + 1;
        out[i] = genIdx < 0 ? sequenceForStream(stream, 0) : sequenceForStream(stream, genIdx);
      }
      this.streamPos[stream] = startPos + tokenIds.length;
      if (stream === 0) this.pos = startPos + tokenIds.length;
      return {
        nextTokens: out,
        tapsF16: captureTaps ? new Float16Array(tokenIds.length * nTaps * hidden) : undefined,
        ms: 0.5,
      };
    },
    async runLmHeadF16(hiddenF16, nTokens) {
      const tokenIds = new Uint32Array(nTokens);
      for (let i = 0; i < nTokens; i++) tokenIds[i] = Math.round(hiddenF16[i * hidden]);
      return { tokenIds, ms: 0.2 };
    },
    async runLmHeadTopK(hiddenF16, nTokens, topK = 4) {
      const topIds = new Uint32Array(nTokens * topK);
      const topVals = new Float32Array(nTokens * topK);
      for (let i = 0; i < nTokens; i++) {
        const guess = Math.round(hiddenF16[i * hidden]);
        for (let k = 0; k < topK; k++) {
          topIds[i * topK + k] = (guess + k) % 50;
          topVals[i * topK + k] = 10.0 - k;
        }
      }
      return { topIds, topVals, ms: 0.2 };
    },
    async runLmHeadAndSelectChain(hiddenF16, selProj, anchorId, nDraft) {
      const top = await this.runLmHeadTopK(hiddenF16, nDraft, this._gpuSel.topK);
      const chosen = this._gpuSel.select(anchorId, nDraft, top.topIds, top.topVals, selProj);
      const verifyIds = new Uint32Array(nDraft + 1);
      verifyIds[0] = anchorId;
      verifyIds.set(chosen, 1);
      return { verifyIds, ms: 0.2 };
    },
  };
}

function createMockDrafter(sequenceForStream, { matchRate = 0.5, hidden = 8, blockSize = 8, nTaps = 2, withSelector = false, backend = 'webnn' } = {}) {
  const rank = 4, topK = 4;
  const selector = withSelector ? {
    rank,
    topK,
    select(anchorId, nDraft, topIds) {
      const out = new Uint32Array(nDraft);
      for (let s = 0; s < nDraft; s++) out[s] = topIds[s * topK];
      return out;
    },
  } : null;

  const makeDraft = (draftStartPos, stream = 0) => {
    const promptLen = 4;
    const hiddenF16 = new Float16Array((blockSize - 1) * hidden);
    for (let i = 0; i < blockSize - 1; i++) {
      const genIdx = (draftStartPos - promptLen) + i + 1;
      const truth = sequenceForStream(stream, genIdx);
      const wrong = (truth + 7) % 40;
      const shouldMatch = matchRate === 1 ? true : matchRate === 0 ? false : (i % 2 === 0);
      hiddenF16[i * hidden] = shouldMatch ? truth : wrong;
    }
    return {
      hiddenF16,
      selectorProjF16: withSelector ? new Float16Array((blockSize - 1) * rank) : null,
      ms: 0.1,
    };
  };

  return {
    backend,
    maxCtxSeq: 256,
    selector,
    definition: {
      blockSize,
      dimensions: { hidden },
      mask: { id: 0 },
      taps: Array.from({ length: nTaps }, (_, i) => i),
      method: { selector: withSelector ? { rank, topK } : undefined },
    },
    reset() {},
    async ingestContext() { return 0.1; },
    async draftBlock(_noise, startPos, stream = 0) { return makeDraft(startPos, stream); },
    async stepAndDraft(_taps, _cnt, _ingestPos, _noise, draftPos, stream = 0) { return makeDraft(draftPos, stream); },
  };
}

const mockTok = {
  eosIds: new Set([99]),
  encode: () => [1, 2, 3, 4],
  decode: (ids) => Array.from(ids).join(','),
};

test('CandidateSelector computes exact bilinear predecessor*hidden*successor scores', () => {
  // 4 vocab items, rank 2
  const pred = new Float32Array([1, 0, 0, 1, 1, 1, 2, -1]);
  const succ = new Float32Array([1, 0, 0, 2, 3, 1, -1, 1]);
  const buf = new ArrayBuffer(8 + 200); // build minimal safetensors-like mock
  const mkSt = (map) => ({
    buffer: buf,
    tensors: new Map(Object.entries(map).map(([k, arr]) => [k, { name: k, dtype: 'F32', shape: [arr.length], start: 0, end: 0 }])),
  });
  // Directly construct and populate to verify exact selection math
  const sel = Object.create(CandidateSelector.prototype);
  sel.rank = 2;
  sel.topK = 2;
  sel.predecessor = pred;
  sel.successor = succ;
  sel._joint = new Float32Array(2);

  // anchor = 1 (pred = [0, 1]), hiddenProj = [1, 3] => joint = [0, 3]
  // cand 0 (succ=[1,0]): unary 1.0 + 0 = 1.0
  // cand 1 (succ=[0,2]): unary 0.5 + 6 = 6.5  <-- winner!
  const chosen = sel.select(1, 1, new Uint32Array([0, 1]), new Float32Array([1.0, 0.5]), new Float32Array([1, 3]));
  assert.deepEqual(Array.from(chosen), [1]);
  void mkSt;
});

test('topKOfParts ranks each row across its parts, negative scores too', { skip: Float16Array === Float32Array && 'no Float16Array here' }, () => {
  const half = (values) => new Float16Array(values);
  const rows = 2;
  const parts = [half([1, -2, 5, -1, -4, -3]), half([3, 5.5, -0.5, -6])];
  const { topIds, topVals } = topKOfParts(parts, rows, 3);
  assert.deepEqual(Array.from(topIds), [4, 2, 3, 3, 0, 2]);
  assert.deepEqual(Array.from(topVals), [5.5, 5, 3, -0.5, -1, -3]);
});

test('a drafter that scores its own words gives the same tokens, without the GPU head', async () => {
  const seq = (_s, idx) => (idx >= 23 ? 99 : (idx * 3 + 5) % 45);
  const prompt = [1, 2, 3, 4];
  const base = await runTargetBaseline(createMockTargetDecoder(seq), mockTok, prompt, { maxNewTokens: 40 });
  for (const withSelector of [false, true]) {
    const target = createMockTargetDecoder(seq);
    const reference = createMockTargetDecoder(seq);
    const drafter = createMockDrafter(seq, { matchRate: 1, withSelector });
    const stepAndDraft = drafter.stepAndDraft;
    drafter.stepAndDraft = async (...args) => {
      const draft = await stepAndDraft(...args);
      const slots = drafter.definition.blockSize - 1;
      return { ...draft, top: await reference.runLmHeadTopK(draft.hiddenF16, slots, withSelector ? drafter.selector.topK : 1) };
    };
    const scoredOnGpu = () => { throw new Error('the GPU scored a draft that came scored'); };
    Object.assign(target, { runLmHeadF16: scoredOnGpu, runLmHeadTopK: scoredOnGpu, runLmHeadAndSelectChain: scoredOnGpu });
    const spec = await runBlockSpeculative(target, drafter, mockTok, prompt, { maxNewTokens: 40, fixedVerifyB: 8 });
    assert.deepEqual(spec.tokens, base.tokens);
  }
});

test('runBlockSpeculative maintains 100% bit-exact greedy parity under 0%, 50%, and 100% drafter accuracy + EOS', async () => {
  const seq = (_s, idx) => (idx >= 23 ? 99 : (idx * 3 + 5) % 45);
  const baseTarget = createMockTargetDecoder(seq);
  const base = await runTargetBaseline(baseTarget, mockTok, [1, 2, 3, 4], { maxNewTokens: 40 });
  assert.equal(base.tokens.length, 24);
  assert.equal(base.tokens[base.tokens.length - 1], 99);

  for (const matchRate of [0, 0.5, 1.0]) {
    for (const withSelector of [false, true]) {
      for (const useGpuSelector of [false, true]) {
        const target = createMockTargetDecoder(seq);
        const drafter = createMockDrafter(seq, { matchRate, withSelector });
        const spec = await runBlockSpeculative(target, drafter, mockTok, [1, 2, 3, 4], {
          maxNewTokens: 40,
          adaptiveHorizon: true,
          fixedVerifyB: 8,
          useSelector: withSelector,
          useGpuSelector,
        });
        assert.deepEqual(
          spec.tokens,
          base.tokens,
          `parity failed for matchRate=${matchRate}, sel=${withSelector}, gpuSel=${useGpuSelector}`,
        );
      }
    }
  }
});

test('runPipelinedDualStream matches target-only baseline bit-for-bit on both concurrent streams', async () => {
  const seq = (s, idx) => (idx >= (s === 0 ? 18 : 25) ? 99 : (idx * (s + 2) + 3) % 40);
  const baseA = await runTargetBaseline(createMockTargetDecoder(seq), mockTok, [1, 2, 3, 4], { maxNewTokens: 40 });
  const baseB = await runTargetBaseline(createMockTargetDecoder((_, i) => seq(1, i)), mockTok, [1, 2, 3, 4], { maxNewTokens: 40 });

  const target = createMockTargetDecoder(seq);
  const drafter = createMockDrafter(seq, { matchRate: 0.5, withSelector: true, backend: 'webnn' });
  const dual = await runPipelinedDualStream(target, drafter, mockTok, [1, 2, 3, 4], [1, 2, 3, 4], {
    maxNewTokens: 40,
    fixedVerifyB: 8,
    useSelector: true,
    useGpuSelector: true,
  });

  assert.deepEqual(dual.streams[0].tokens, baseA.tokens);
  assert.deepEqual(dual.streams[1].tokens, baseB.tokens);
  assert.ok(dual.overlapSteps > 0, 'dual stream must execute overlapped GPU || ANE steps');
});
