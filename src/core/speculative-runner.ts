// Generic Lossless Speculative Decoding Runner (mirrors `magnitude-generation`).
//
// Operates on ANY `(DecoderExecutor, DraftExecutor)` pair driven by Magnitude's
// `DecoderContract` and `DraftDefinition` contracts (`DraftVariant.DFlash` and `DraftVariant.DFlash2`,
// arbitrary `selector.topK`, GPU-side `draft_select_chain` when available, WebNN ANE or
// WebGPU drafters, 1-stream or 2-stream GPU || ANE pipelining).
// Guarantees 100% bit-exact greedy parity with target-only decoding.

import type { DraftDefinition } from '../families/contracts.ts';
import type { CandidateSelector } from './draft-method.ts';
import type { TokenizerLike } from './magnitude-wasm.ts';

export interface DecoderPrefillResult {
  firstToken: number;
  tapsF16?: Float16Array;
  prefillMs: number;
}

export interface DecoderForwardResult {
  nextTokens: Uint32Array;
  tapsF16?: Float16Array;
  tapsNchwF16?: Float16Array;
  ms: number;
}

export interface TargetDecoderExecutor {
  readonly maxSeq: number;
  readonly maxBatch: number;
  readonly totalWeightBytes: number;
  pos: number;
  streamPos: number[];
  reset?(stream?: number): void;
  _gpuSel?: unknown;
  attachGpuSelector?(selector: CandidateSelector): void;
  embedTokensNchwF16(tokenIds: ArrayLike<number>): Float16Array;
  embedTokensRowMajorF16(tokenIds: ArrayLike<number>): Float16Array;
  prefill(
    promptIds: ArrayLike<number>,
    opts?: { captureTaps?: boolean; stream?: number },
  ): Promise<DecoderPrefillResult>;
  forward(
    tokenIds: ArrayLike<number>,
    startPos?: number,
    opts?: {
      captureTaps?: boolean;
      tapsNchw?: boolean;
      stream?: number;
      computeLogits?: boolean;
      onlyLastLogit?: boolean;
    },
  ): Promise<DecoderForwardResult>;
  runLmHeadF16(hiddenF16RowMajor: Float16Array, nTokens: number): Promise<{ tokenIds: Uint32Array; ms: number }>;
  runLmHeadTopK(
    hiddenF16RowMajor: Float16Array,
    nTokens: number,
    topK?: number,
  ): Promise<{ topIds: Uint32Array; topVals: Float32Array; ms: number }>;
  runLmHeadAndSelectChain?(
    hiddenF16RowMajor: Float16Array,
    selectorProjF16: Float16Array,
    anchorId: number,
    nDraft: number,
  ): Promise<{ verifyIds: Uint32Array; ms: number }>;
}

export interface DraftStepResult {
  hiddenF16: Float16Array;
  selectorProjF16: Float16Array | null;
  ms: number;
}

export interface DraftExecutor {
  readonly backend: 'webgpu' | 'webnn' | string;
  readonly definition: DraftDefinition;
  readonly maxCtxSeq: number;
  readonly selector: CandidateSelector | null;
  reset(stream?: number): void;
  ingestContext(tapsF16: Float16Array, count: number, startPos: number, stream?: number): Promise<number>;
  draftBlock(noiseEmbF16: Float16Array, startPos: number, stream?: number): Promise<DraftStepResult>;
  stepAndDraft?(
    tapsF16: Float16Array,
    cnt: number,
    ingestStartPos: number,
    noiseEmbF16: Float16Array,
    draftStartPos: number,
    stream?: number,
    opts?: { prepackedNchw?: boolean },
  ): Promise<DraftStepResult>;
}

export interface TokenEvent {
  id: number;
  text: string;
  source: string;
  stepMs: number;
}

export interface BaselineRunOptions {
  maxNewTokens?: number;
  onToken?: ((ev: TokenEvent) => void) | null;
}

export interface BaselineRunResult {
  tokens: number[];
  text: string;
  prefillMs: number;
  decodeMs: number;
  tokPerSec: number;
  msPerTok: number;
  gbps: number;
  stepTimes: number[];
}

export interface BlockEvent {
  newTokens: number[];
  newSources: string[];
  matched: number;
  acc: number;
  verifyB: number;
  blockSize: number;
  ingestMs: number;
  draftMs: number;
  aneDraftMs: number;
  lmHeadMs: number;
  gpuVerifyMs: number;
}

export interface SpeculativeRunOptions {
  maxNewTokens?: number;
  adaptiveHorizon?: boolean;
  fixedVerifyB?: number;
  useSelector?: boolean;
  useGpuSelector?: boolean;
  onBlock?: ((ev: BlockEvent) => void) | null;
}

export interface SpeculativeBreakdownMs {
  ingestAvg: number;
  draftAvg: number;
  aneDraftAvg: number;
  lmHeadAvg: number;
  gpuVerifyAvg: number;
  totalPerBlockAvg: number;
}

export interface SpeculativeRunResult {
  backend: string;
  tokens: number[];
  sources: string[];
  text: string;
  prefillMs: number;
  decodeMs: number;
  tokPerSec: number;
  msPerTok: number;
  totalSteps: number;
  avgAcceptLen: number;
  draftAcceptRate: number;
  breakdownMs: SpeculativeBreakdownMs;
}

export interface DualStreamBlockEvent {
  stream: number;
  newTokens: number[];
  newSources: string[];
  matched: number;
  acc: number;
}

export interface DualStreamRunOptions {
  maxNewTokens?: number;
  fixedVerifyB?: number;
  useSelector?: boolean;
  useGpuSelector?: boolean;
  onBlock?: ((ev: DualStreamBlockEvent) => void) | null;
}

export interface DualStreamRunResult {
  prefillMs: number;
  decodeMs: number;
  aggregateTokPerSec: number;
  perStreamTokPerSec: number;
  totalDecodeToks: number;
  overlapSteps: number;
  avgOverlapWallMs: number;
  avgGpuVerifyMs: number;
  avgAneDraftMs: number;
  avgLmHeadMs: number;
  streams: Array<{
    tokens: number[];
    text: string;
    steps: number;
    avgAcceptLen: number;
  }>;
}

interface PendingIngest {
  taps: Float16Array;
  cnt: number;
  startPos: number;
  prepackedNchw?: boolean;
}

export async function runTargetBaseline(
  targetDecoder: TargetDecoderExecutor,
  tokenizer: TokenizerLike,
  promptIds: number[],
  { maxNewTokens = 96, onToken = null }: BaselineRunOptions = {},
): Promise<BaselineRunResult> {
  const { firstToken, prefillMs } = await targetDecoder.prefill(promptIds, { captureTaps: false });
  const tokens: number[] = [firstToken];
  if (onToken) onToken({ id: firstToken, text: tokenizer.decode([firstToken]), source: 'target', stepMs: prefillMs });

  let cur = firstToken;
  const decodeT0 = performance.now();
  const stepTimes: number[] = [];

  for (let i = 1; i < maxNewTokens; i++) {
    if (tokenizer.eosIds.has(cur)) break;
    const { nextTokens, ms } = await targetDecoder.forward([cur]);
    cur = nextTokens[0];
    tokens.push(cur);
    stepTimes.push(ms);
    if (onToken) onToken({ id: cur, text: tokenizer.decode([cur]), source: 'target', stepMs: ms });
    if (tokenizer.eosIds.has(cur)) break;
  }

  const decodeMs = performance.now() - decodeT0;
  const decodeToks = Math.max(1, tokens.length - 1);
  return {
    tokens,
    text: tokenizer.decode(tokens),
    prefillMs,
    decodeMs,
    tokPerSec: (decodeToks * 1000) / decodeMs,
    msPerTok: decodeMs / decodeToks,
    gbps: (targetDecoder.totalWeightBytes / 1e9) / ((decodeMs / decodeToks) / 1000),
    stepTimes,
  };
}

function readDraftGeometry(drafter: DraftExecutor) {
  const def = drafter.definition;
  return {
    blockSize: def.blockSize,
    hidden: def.dimensions.hidden,
    maskId: def.mask.id,
    nTaps: def.taps.length,
    selectorTopK: def.method.selector?.topK ?? 16,
  };
}

/**
 * Generic single-stream lossless speculative decoding for ANY `(DecoderExecutor, DraftExecutor)`.
 * Automatically handles `DraftVariant.DFlash` (argmax readout) and `DraftVariant.DFlash2`
 * (GPU `draft_select_chain` or CPU `CandidateSelector` with arbitrary `topK`), as well as
 * fused `stepAndDraft` vs separate `ingestContext` + `draftBlock`.
 */
export async function runBlockSpeculative(
  targetDecoder: TargetDecoderExecutor,
  drafter: DraftExecutor,
  tokenizer: TokenizerLike,
  promptIds: number[],
  {
    maxNewTokens = 128,
    adaptiveHorizon = true,
    fixedVerifyB = 16,
    useSelector = true,
    useGpuSelector = true,
    onBlock = null,
  }: SpeculativeRunOptions = {},
): Promise<SpeculativeRunResult> {
  const { blockSize: B, hidden: H, maskId, nTaps, selectorTopK } = readDraftGeometry(drafter);
  const tapStride = nTaps * H;
  const hasSelector = !!(useSelector && drafter.selector);
  if (hasSelector && useGpuSelector && typeof targetDecoder.attachGpuSelector === 'function' && !targetDecoder._gpuSel) {
    targetDecoder.attachGpuSelector(drafter.selector!);
  }
  const canUseGpuSelector = !!(hasSelector && useGpuSelector && targetDecoder._gpuSel && targetDecoder.runLmHeadAndSelectChain);

  drafter.reset();
  const { firstToken, tapsF16, prefillMs } = await targetDecoder.prefill(promptIds, { captureTaps: true });
  const prefillTaps = tapsF16!;
  let prefillIngestMs = 0;
  let pendingIngest: PendingIngest | null = null;
  if (typeof drafter.stepAndDraft === 'function') {
    const lastLen = ((promptIds.length - 1) % B) + 1;
    const prefixLen = promptIds.length - lastLen;
    if (prefixLen > 0) {
      prefillIngestMs = await drafter.ingestContext(prefillTaps.subarray(0, prefixLen * tapStride), prefixLen, 0);
    }
    pendingIngest = {
      taps: prefillTaps.subarray(prefixLen * tapStride, promptIds.length * tapStride),
      cnt: lastLen,
      startPos: prefixLen,
    };
  } else {
    prefillIngestMs = await drafter.ingestContext(prefillTaps, promptIds.length, 0);
  }

  const tokens: number[] = [firstToken];
  const sources: string[] = ['target'];
  if (onBlock) {
    onBlock({
      newTokens: [firstToken],
      newSources: ['target'],
      matched: 0,
      acc: 1,
      verifyB: 1,
      blockSize: B,
      ingestMs: prefillIngestMs,
      draftMs: 0,
      aneDraftMs: 0,
      lmHeadMs: 0,
      gpuVerifyMs: prefillMs,
    });
  }

  let anchor = firstToken;
  let start = promptIds.length;
  const fullBlockIds = new Array<number>(B).fill(maskId);
  let verifyB = adaptiveHorizon ? 8 : fixedVerifyB;
  let emaAcc = 5.0;

  const decodeT0 = performance.now();
  let totalIngestMs = 0, totalDraftMs = 0, totalLmHeadMs = 0, totalGpuVerifyMs = 0;
  let totalMatched = 0, totalDrafted = 0, totalSteps = 0;
  const acceptedLengths: number[] = [];

  while (tokens.length < maxNewTokens && !tokenizer.eosIds.has(anchor)) {
    if (start + B >= targetDecoder.maxSeq || start + B >= drafter.maxCtxSeq) break;
    const curB = adaptiveHorizon ? verifyB : fixedVerifyB;
    const nDraft = curB - 1;

    fullBlockIds[0] = anchor;
    for (let i = 1; i < B; i++) fullBlockIds[i] = maskId;
    const noiseEmb = drafter.backend === 'webnn'
      ? targetDecoder.embedTokensNchwF16(fullBlockIds)
      : targetDecoder.embedTokensRowMajorF16(fullBlockIds);

    let hiddenF16: Float16Array;
    let selectorProjF16: Float16Array | null;
    let draftMs: number;
    if (pendingIngest && typeof drafter.stepAndDraft === 'function') {
      ({ hiddenF16, selectorProjF16, ms: draftMs } = await drafter.stepAndDraft(
        pendingIngest.taps, pendingIngest.cnt, pendingIngest.startPos, noiseEmb, start, 0,
        { prepackedNchw: !!pendingIngest.prepackedNchw },
      ));
      pendingIngest = null;
    } else {
      ({ hiddenF16, selectorProjF16, ms: draftMs } = await drafter.draftBlock(noiseEmb, start));
    }
    totalDraftMs += draftMs;

    const draftHiddenSlice = nDraft === B - 1 ? hiddenF16 : hiddenF16.subarray(0, nDraft * H);
    let verifyIds: ArrayLike<number>;
    let lmHeadMs: number;
    if (canUseGpuSelector && selectorProjF16) {
      const selProjSlice = nDraft === B - 1
        ? selectorProjF16
        : selectorProjF16.subarray(0, nDraft * drafter.selector!.rank);
      const chainRes = await targetDecoder.runLmHeadAndSelectChain!(draftHiddenSlice, selProjSlice, anchor, nDraft);
      verifyIds = chainRes.verifyIds;
      lmHeadMs = chainRes.ms;
    } else if (hasSelector && selectorProjF16) {
      const topRes = await targetDecoder.runLmHeadTopK(draftHiddenSlice, nDraft, selectorTopK);
      lmHeadMs = topRes.ms;
      const draftToks = drafter.selector!.select(anchor, nDraft, topRes.topIds, topRes.topVals, selectorProjF16);
      const arr = new Array<number>(curB);
      arr[0] = anchor;
      for (let i = 0; i < nDraft; i++) arr[i + 1] = draftToks[i];
      verifyIds = arr;
    } else {
      const argRes = await targetDecoder.runLmHeadF16(draftHiddenSlice, nDraft);
      lmHeadMs = argRes.ms;
      const arr = new Array<number>(curB);
      arr[0] = anchor;
      for (let i = 0; i < nDraft; i++) arr[i + 1] = argRes.tokenIds[i];
      verifyIds = arr;
    }
    totalLmHeadMs += lmHeadMs;
    totalDrafted += nDraft;

    const useGpuNchwTaps = drafter.backend === 'webnn' && typeof drafter.stepAndDraft === 'function' && targetDecoder.maxBatch === B;
    const { nextTokens, tapsF16: verifyTaps, tapsNchwF16, ms: gpuVerifyMs } = await targetDecoder.forward(
      verifyIds, start, { captureTaps: true, tapsNchw: useGpuNchwTaps },
    );
    totalGpuVerifyMs += gpuVerifyMs;

    let matched = 0;
    while (matched < nDraft && nextTokens[matched] === verifyIds[matched + 1]) matched++;
    const bonus = nextTokens[matched];
    const acc = matched + 1;

    const newTokens: number[] = [];
    const newSources: string[] = [];
    let hitEos = false;
    for (let i = 0; i < matched; i++) {
      if (tokens.length >= maxNewTokens) break;
      const tid = verifyIds[i + 1];
      tokens.push(tid); sources.push(drafter.backend);
      newTokens.push(tid); newSources.push(drafter.backend);
      if (tokenizer.eosIds.has(tid)) { hitEos = true; break; }
    }
    if (!hitEos && tokens.length < maxNewTokens) {
      tokens.push(bonus); sources.push('target');
      newTokens.push(bonus); newSources.push('target');
      if (tokenizer.eosIds.has(bonus)) hitEos = true;
    }

    totalMatched += matched;
    totalSteps++;
    acceptedLengths.push(acc);

    if (adaptiveHorizon) {
      emaAcc = 0.5 * emaAcc + 0.5 * acc;
      if (matched >= nDraft - 1 && curB < B) verifyB = B;
      else if (emaAcc >= 5.0) verifyB = B;
      else if (emaAcc >= 3.2) verifyB = Math.min(8, B);
      else verifyB = Math.min(6, B);
    }

    let ingestMs = 0;
    if (!hitEos && tokens.length < maxNewTokens) {
      if (typeof drafter.stepAndDraft === 'function') {
        pendingIngest = useGpuNchwTaps && tapsNchwF16
          ? { taps: tapsNchwF16, cnt: acc, startPos: start, prepackedNchw: true }
          : { taps: verifyTaps!.subarray(0, acc * tapStride), cnt: acc, startPos: start, prepackedNchw: false };
      } else {
        ingestMs = await drafter.ingestContext(verifyTaps!.subarray(0, acc * tapStride), acc, start);
        totalIngestMs += ingestMs;
      }
    }

    start += acc;
    targetDecoder.pos = start;
    anchor = bonus;

    if (onBlock) {
      onBlock({
        newTokens, newSources, matched, acc, verifyB: curB, blockSize: B,
        ingestMs, draftMs, aneDraftMs: draftMs, lmHeadMs, gpuVerifyMs,
      });
    }
    if (hitEos) break;
  }

  const decodeMs = performance.now() - decodeT0;
  const decodeToks = Math.max(1, tokens.length - 1);
  return {
    backend: drafter.backend,
    tokens,
    sources,
    text: tokenizer.decode(tokens),
    prefillMs: prefillMs + prefillIngestMs,
    decodeMs,
    tokPerSec: (decodeToks * 1000) / decodeMs,
    msPerTok: decodeMs / decodeToks,
    totalSteps,
    avgAcceptLen: acceptedLengths.length ? acceptedLengths.reduce((a, b) => a + b, 0) / acceptedLengths.length : 0,
    draftAcceptRate: totalDrafted ? totalMatched / totalDrafted : 0,
    breakdownMs: {
      ingestAvg: totalSteps ? totalIngestMs / totalSteps : 0,
      draftAvg: totalSteps ? totalDraftMs / totalSteps : 0,
      aneDraftAvg: totalSteps ? totalDraftMs / totalSteps : 0,
      lmHeadAvg: totalSteps ? totalLmHeadMs / totalSteps : 0,
      gpuVerifyAvg: totalSteps ? totalGpuVerifyMs / totalSteps : 0,
      totalPerBlockAvg: totalSteps ? decodeMs / totalSteps : 0,
    },
  };
}

interface DualStreamState {
  s: number;
  tokens: number[];
  sources: string[];
  anchor: number;
  start: number;
  done: boolean;
  pendingIngest: PendingIngest | null;
  verifyIds: ArrayLike<number> | null;
  steps: number;
  matched: number;
  drafted: number;
  accLens: number[];
}

/**
 * True heterogeneous 2-Stream GPU || ANE Pipelining for ANY `(DecoderExecutor, DraftExecutor)`.
 */
export async function runPipelinedDualStream(
  targetDecoder: TargetDecoderExecutor,
  drafter: DraftExecutor,
  tokenizer: TokenizerLike,
  promptIdsA: number[],
  promptIdsB: number[],
  {
    maxNewTokens = 128,
    fixedVerifyB = 16,
    useSelector = true,
    useGpuSelector = true,
    onBlock = null,
  }: DualStreamRunOptions = {},
): Promise<DualStreamRunResult> {
  if (!drafter.stepAndDraft) {
    throw new Error('runPipelinedDualStream requires a drafter supporting stepAndDraft');
  }
  const { blockSize: B, hidden: H, maskId, nTaps, selectorTopK } = readDraftGeometry(drafter);
  const tapStride = nTaps * H;
  const nDraft = fixedVerifyB - 1;
  const hasSelector = !!(useSelector && drafter.selector);
  if (hasSelector && useGpuSelector && typeof targetDecoder.attachGpuSelector === 'function' && !targetDecoder._gpuSel) {
    targetDecoder.attachGpuSelector(drafter.selector!);
  }
  const canUseGpuSelector = !!(hasSelector && useGpuSelector && targetDecoder._gpuSel && targetDecoder.runLmHeadAndSelectChain);
  const prompts = [promptIdsA, promptIdsB];

  const states: DualStreamState[] = [0, 1].map((s) => ({
    s,
    tokens: [],
    sources: [],
    anchor: 0,
    start: prompts[s].length,
    done: false,
    pendingIngest: null,
    verifyIds: null,
    steps: 0,
    matched: 0,
    drafted: 0,
    accLens: [],
  }));

  const prefillT0 = performance.now();
  for (const s of [0, 1]) {
    drafter.reset(s);
    const { firstToken, tapsF16 } = await targetDecoder.prefill(prompts[s], { captureTaps: true, stream: s });
    const ptaps = tapsF16!;
    const lastLen = ((prompts[s].length - 1) % B) + 1;
    const prefixLen = prompts[s].length - lastLen;
    if (prefixLen > 0) {
      await drafter.ingestContext(ptaps.subarray(0, prefixLen * tapStride), prefixLen, 0, s);
    }
    states[s].tokens.push(firstToken);
    states[s].sources.push('target');
    states[s].anchor = firstToken;
    states[s].pendingIngest = {
      taps: ptaps.subarray(prefixLen * tapStride, prompts[s].length * tapStride),
      cnt: lastLen,
      startPos: prefixLen,
    };
    if (tokenizer.eosIds.has(firstToken)) states[s].done = true;
  }
  const prefillMs = performance.now() - prefillT0;

  const mkNoise = (anchor: number): Float16Array => {
    const ids = new Array<number>(B).fill(maskId);
    ids[0] = anchor;
    return drafter.backend === 'webnn'
      ? targetDecoder.embedTokensNchwF16(ids)
      : targetDecoder.embedTokensRowMajorF16(ids);
  };

  const buildVerifyIds = async (st: DualStreamState, draftRes: DraftStepResult): Promise<{ verifyIds: ArrayLike<number>; lmHeadMs: number }> => {
    const hiddenSlice = nDraft === B - 1 ? draftRes.hiddenF16 : draftRes.hiddenF16.subarray(0, nDraft * H);
    if (canUseGpuSelector && draftRes.selectorProjF16) {
      const selSlice = nDraft === B - 1 ? draftRes.selectorProjF16 : draftRes.selectorProjF16.subarray(0, nDraft * drafter.selector!.rank);
      const chainRes = await targetDecoder.runLmHeadAndSelectChain!(hiddenSlice, selSlice, st.anchor, nDraft);
      return { verifyIds: chainRes.verifyIds, lmHeadMs: chainRes.ms };
    }
    let draftToks: Uint32Array;
    let lmHeadMs: number;
    if (hasSelector && draftRes.selectorProjF16) {
      const topRes = await targetDecoder.runLmHeadTopK(hiddenSlice, nDraft, selectorTopK);
      lmHeadMs = topRes.ms;
      draftToks = drafter.selector!.select(st.anchor, nDraft, topRes.topIds, topRes.topVals, draftRes.selectorProjF16);
    } else {
      const argRes = await targetDecoder.runLmHeadF16(hiddenSlice, nDraft);
      lmHeadMs = argRes.ms;
      draftToks = argRes.tokenIds;
    }
    const verifyIds = new Array<number>(fixedVerifyB);
    verifyIds[0] = st.anchor;
    for (let i = 0; i < nDraft; i++) verifyIds[i + 1] = draftToks[i];
    return { verifyIds, lmHeadMs };
  };

  const useGpuNchwTaps = drafter.backend === 'webnn' && typeof drafter.stepAndDraft === 'function' && targetDecoder.maxBatch === B;

  const commitVerify = (
    st: DualStreamState,
    nextTokens: Uint32Array,
    verifyTaps: Float16Array,
    tapsNchwF16: Float16Array | null = null,
  ): void => {
    const verifyIds = st.verifyIds!;
    st.drafted += nDraft;
    let matched = 0;
    while (matched < nDraft && nextTokens[matched] === verifyIds[matched + 1]) matched++;
    const bonus = nextTokens[matched];
    const acc = matched + 1;

    const newTokens: number[] = [];
    const newSources: string[] = [];
    let hitEos = false;
    for (let i = 0; i < matched; i++) {
      if (st.tokens.length >= maxNewTokens) break;
      const tid = verifyIds[i + 1];
      st.tokens.push(tid); st.sources.push(drafter.backend);
      newTokens.push(tid); newSources.push(drafter.backend);
      if (tokenizer.eosIds.has(tid)) { hitEos = true; break; }
    }
    if (!hitEos && st.tokens.length < maxNewTokens) {
      st.tokens.push(bonus); st.sources.push('target');
      newTokens.push(bonus); newSources.push('target');
      if (tokenizer.eosIds.has(bonus)) hitEos = true;
    }

    st.matched += matched;
    st.steps++;
    st.accLens.push(acc);

    const prevStart = st.start;
    st.start += acc;
    targetDecoder.streamPos[st.s] = st.start;
    st.anchor = bonus;
    st.verifyIds = null;

    if (hitEos || st.tokens.length >= maxNewTokens || st.start + B >= targetDecoder.maxSeq || st.start + B >= drafter.maxCtxSeq) {
      st.done = true;
      st.pendingIngest = null;
    } else if (useGpuNchwTaps && tapsNchwF16) {
      st.pendingIngest = { taps: tapsNchwF16, cnt: acc, startPos: prevStart, prepackedNchw: true };
    } else {
      st.pendingIngest = { taps: verifyTaps.subarray(0, acc * tapStride), cnt: acc, startPos: prevStart, prepackedNchw: false };
    }
    if (onBlock) onBlock({ stream: st.s, newTokens, newSources, matched, acc });
  };

  const decodeT0 = performance.now();
  let totalOverlapSteps = 0, totalOverlapWallMs = 0, totalGpuMs = 0, totalAneMs = 0, totalLmMs = 0;

  for (const s of [0, 1]) {
    if (!states[s].done) {
      const p = states[s].pendingIngest!;
      const d = await drafter.stepAndDraft(p.taps, p.cnt, p.startPos, mkNoise(states[s].anchor), states[s].start, s, { prepackedNchw: !!p.prepackedNchw });
      states[s].pendingIngest = null;
      totalAneMs += d.ms;
      const { verifyIds, lmHeadMs } = await buildVerifyIds(states[s], d);
      states[s].verifyIds = verifyIds;
      totalLmMs += lmHeadMs;
      break;
    }
  }

  let cur = states[0].verifyIds ? 0 : 1;
  while (!states[0].done || !states[1].done) {
    const stCur = states[cur], other = 1 - cur, stOther = states[other];

    if (stCur.done) {
      if (!stOther.done && !stOther.verifyIds && stOther.pendingIngest) {
        const p = stOther.pendingIngest;
        const d = await drafter.stepAndDraft(p.taps, p.cnt, p.startPos, mkNoise(stOther.anchor), stOther.start, other, { prepackedNchw: !!p.prepackedNchw });
        stOther.pendingIngest = null;
        totalAneMs += d.ms;
        const { verifyIds, lmHeadMs } = await buildVerifyIds(stOther, d);
        stOther.verifyIds = verifyIds;
        totalLmMs += lmHeadMs;
      }
      cur = other;
      continue;
    }

    if (!stCur.verifyIds && stCur.pendingIngest) {
      const p = stCur.pendingIngest;
      const d = await drafter.stepAndDraft(p.taps, p.cnt, p.startPos, mkNoise(stCur.anchor), stCur.start, cur, { prepackedNchw: !!p.prepackedNchw });
      stCur.pendingIngest = null;
      totalAneMs += d.ms;
      const { verifyIds, lmHeadMs } = await buildVerifyIds(stCur, d);
      stCur.verifyIds = verifyIds;
      totalLmMs += lmHeadMs;
    }

    if (!stOther.done && stOther.pendingIngest) {
      const pOther = stOther.pendingIngest;
      const noiseOther = mkNoise(stOther.anchor);
      const tStep = performance.now();
      const gpuP = targetDecoder.forward(stCur.verifyIds!, stCur.start, { captureTaps: true, tapsNchw: useGpuNchwTaps, stream: cur });
      const aneP = drafter.stepAndDraft(pOther.taps, pOther.cnt, pOther.startPos, noiseOther, stOther.start, other, { prepackedNchw: !!pOther.prepackedNchw });
      const [gpuRes, aneRes] = await Promise.all([gpuP, aneP]);
      totalOverlapWallMs += performance.now() - tStep;
      totalOverlapSteps++;
      totalGpuMs += gpuRes.ms;
      totalAneMs += aneRes.ms;

      stOther.pendingIngest = null;
      commitVerify(stCur, gpuRes.nextTokens, gpuRes.tapsF16!, gpuRes.tapsNchwF16 ?? null);
      const { verifyIds, lmHeadMs } = await buildVerifyIds(stOther, aneRes);
      stOther.verifyIds = verifyIds;
      totalLmMs += lmHeadMs;
      cur = other;
    } else {
      const gpuRes = await targetDecoder.forward(stCur.verifyIds!, stCur.start, { captureTaps: true, tapsNchw: useGpuNchwTaps, stream: cur });
      totalGpuMs += gpuRes.ms;
      commitVerify(stCur, gpuRes.nextTokens, gpuRes.tapsF16!, gpuRes.tapsNchwF16 ?? null);
    }
  }

  const decodeMs = performance.now() - decodeT0;
  const totalDecodeToks = Math.max(1, states[0].tokens.length - 1) + Math.max(1, states[1].tokens.length - 1);
  return {
    prefillMs,
    decodeMs,
    aggregateTokPerSec: (totalDecodeToks * 1000) / decodeMs,
    perStreamTokPerSec: (totalDecodeToks * 500) / decodeMs,
    totalDecodeToks,
    overlapSteps: totalOverlapSteps,
    avgOverlapWallMs: totalOverlapSteps ? totalOverlapWallMs / totalOverlapSteps : 0,
    avgGpuVerifyMs: (states[0].steps + states[1].steps) ? totalGpuMs / (states[0].steps + states[1].steps) : 0,
    avgAneDraftMs: (states[0].steps + states[1].steps) ? totalAneMs / (states[0].steps + states[1].steps) : 0,
    avgLmHeadMs: (states[0].steps + states[1].steps) ? totalLmMs / (states[0].steps + states[1].steps) : 0,
    streams: states.map((st) => ({
      tokens: st.tokens,
      text: tokenizer.decode(st.tokens),
      steps: st.steps,
      avgAcceptLen: st.accLens.length ? st.accLens.reduce((a, b) => a + b, 0) / st.accLens.length : 0,
    })),
  };
}

export interface ContinuousDualStreamOptions {
  maxNewTokens?: number;
  adaptiveHorizon?: boolean;
  fixedVerifyB?: number;
  useSelector?: boolean;
  useGpuSelector?: boolean;
  onPromptStart?: ((ev: { stream: number; promptIndex: number; promptTokens: number; prefillMs: number }) => void) | null;
  onBlock?: ((ev: { stream: number; promptIndex: number; newTokens: number[]; newSources: string[]; matched: number; acc: number }) => void) | null;
  onPromptDone?: ((ev: { stream: number; promptIndex: number; tokens: number[]; text: string; avgAcceptLen: number }) => void) | null;
}

export interface ContinuousDualStreamResult {
  totalPrefillMs: number;
  decodeMs: number;
  wallMs: number;
  aggregateTokPerSec: number;
  totalDecodeToks: number;
  overlapSteps: number;
  avgOverlapWallMs: number;
  avgGpuVerifyMs: number;
  avgAneDraftMs: number;
  avgLmHeadMs: number;
  prompts: Array<{
    promptIndex: number;
    stream: number;
    tokens: number;
    promptTokens: number;
    prefillMs: number;
    avgAcceptLen: number;
    text: string;
  }>;
}

/**
 * Continuous-batching 2-stream pipelined speculative decoder (`GPU verify A || ANE draft B`).
 * Eliminates pair barriers: the moment either stream finishes a prompt, it immediately pulls
 * the next prompt from the queue so both streams stay overlapped across the full workload,
 * with per-stream adaptive verify horizon.
 */
export async function runContinuousDualStream(
  targetDecoder: TargetDecoderExecutor,
  drafter: DraftExecutor,
  tokenizer: TokenizerLike,
  promptIdsList: number[][],
  {
    maxNewTokens = 220,
    adaptiveHorizon = true,
    fixedVerifyB = 16,
    useSelector = true,
    useGpuSelector = true,
    onPromptStart = null,
    onBlock = null,
    onPromptDone = null,
  }: ContinuousDualStreamOptions = {},
): Promise<ContinuousDualStreamResult> {
  if (!drafter.stepAndDraft) {
    throw new Error('runContinuousDualStream requires a drafter supporting stepAndDraft');
  }
  const { blockSize: B, hidden: H, maskId, nTaps, selectorTopK } = readDraftGeometry(drafter);
  const tapStride = nTaps * H;
  const hasSelector = !!(useSelector && drafter.selector);
  if (hasSelector && useGpuSelector && typeof targetDecoder.attachGpuSelector === 'function' && !targetDecoder._gpuSel) {
    targetDecoder.attachGpuSelector(drafter.selector!);
  }
  const canUseGpuSelector = !!(hasSelector && useGpuSelector && targetDecoder._gpuSel && targetDecoder.runLmHeadAndSelectChain);
  const useGpuNchwTaps = drafter.backend === 'webnn' && typeof drafter.stepAndDraft === 'function' && targetDecoder.maxBatch === B;

  interface SlotState {
    s: number;
    promptIndex: number;
    promptTokens: number;
    prefillMs: number;
    tokens: number[];
    sources: string[];
    anchor: number;
    start: number;
    done: boolean;
    pendingIngest: PendingIngest | null;
    verifyIds: ArrayLike<number> | null;
    verifyB: number;
    emaAcc: number;
    steps: number;
    accLens: number[];
  }

  let nextQueueIdx = 0;
  let totalPrefillMs = 0;
  let totalDecodeToks = 0;
  const completedPrompts: ContinuousDualStreamResult['prompts'] = [];

  const mkEmptySlot = (s: number): SlotState => ({
    s,
    promptIndex: -1,
    promptTokens: 0,
    prefillMs: 0,
    tokens: [],
    sources: [],
    anchor: 0,
    start: 0,
    done: true,
    pendingIngest: null,
    verifyIds: null,
    verifyB: adaptiveHorizon ? Math.min(8, B) : Math.min(fixedVerifyB, B),
    emaAcc: 5.0,
    steps: 0,
    accLens: [],
  });

  const states: SlotState[] = [mkEmptySlot(0), mkEmptySlot(1)];

  const assignNextPrompt = async (s: number): Promise<boolean> => {
    if (nextQueueIdx >= promptIdsList.length) {
      states[s].done = true;
      return false;
    }
    const pIdx = nextQueueIdx++;
    const ids = promptIdsList[pIdx];
    const st = states[s];
    targetDecoder.reset?.(s);
    drafter.reset(s);
    const tP0 = performance.now();
    const { firstToken, tapsF16 } = await targetDecoder.prefill(ids, { captureTaps: true, stream: s });
    const ptaps = tapsF16!;
    const lastLen = ((ids.length - 1) % B) + 1;
    const prefixLen = ids.length - lastLen;
    if (prefixLen > 0) {
      await drafter.ingestContext(ptaps.subarray(0, prefixLen * tapStride), prefixLen, 0, s);
    }
    const pMs = performance.now() - tP0;
    totalPrefillMs += pMs;

    st.promptIndex = pIdx;
    st.promptTokens = ids.length;
    st.prefillMs = pMs;
    st.tokens = [firstToken];
    st.sources = ['target'];
    st.anchor = firstToken;
    st.start = ids.length;
    st.done = tokenizer.eosIds.has(firstToken);
    st.verifyIds = null;
    st.verifyB = adaptiveHorizon ? Math.min(8, B) : Math.min(fixedVerifyB, B);
    st.emaAcc = 5.0;
    st.steps = 0;
    st.accLens = [];
    st.pendingIngest = st.done ? null : {
      taps: ptaps.subarray(prefixLen * tapStride, ids.length * tapStride),
      cnt: lastLen,
      startPos: prefixLen,
      prepackedNchw: false,
    };

    if (onPromptStart) onPromptStart({ stream: s, promptIndex: pIdx, promptTokens: ids.length, prefillMs: pMs });
    if (onBlock) {
      onBlock({ stream: s, promptIndex: pIdx, newTokens: [firstToken], newSources: ['target'], matched: 0, acc: 1 });
    }
    return true;
  };

  const mkNoise = (anchor: number): Float16Array => {
    const ids = new Array<number>(B).fill(maskId);
    ids[0] = anchor;
    return drafter.backend === 'webnn'
      ? targetDecoder.embedTokensNchwF16(ids)
      : targetDecoder.embedTokensRowMajorF16(ids);
  };

  const buildVerifyIds = async (st: SlotState, draftRes: DraftStepResult): Promise<{ verifyIds: ArrayLike<number>; lmHeadMs: number }> => {
    const curB = adaptiveHorizon ? st.verifyB : Math.min(fixedVerifyB, B);
    const nDraft = curB - 1;
    const hiddenSlice = nDraft === B - 1 ? draftRes.hiddenF16 : draftRes.hiddenF16.subarray(0, nDraft * H);
    if (canUseGpuSelector && draftRes.selectorProjF16) {
      const selSlice = nDraft === B - 1 ? draftRes.selectorProjF16 : draftRes.selectorProjF16.subarray(0, nDraft * drafter.selector!.rank);
      const chainRes = await targetDecoder.runLmHeadAndSelectChain!(hiddenSlice, selSlice, st.anchor, nDraft);
      return { verifyIds: chainRes.verifyIds, lmHeadMs: chainRes.ms };
    }
    let draftToks: Uint32Array;
    let lmHeadMs: number;
    if (hasSelector && draftRes.selectorProjF16) {
      const topRes = await targetDecoder.runLmHeadTopK(hiddenSlice, nDraft, selectorTopK);
      lmHeadMs = topRes.ms;
      draftToks = drafter.selector!.select(st.anchor, nDraft, topRes.topIds, topRes.topVals, draftRes.selectorProjF16);
    } else {
      const argRes = await targetDecoder.runLmHeadF16(hiddenSlice, nDraft);
      lmHeadMs = argRes.ms;
      draftToks = argRes.tokenIds;
    }
    const verifyIds = new Array<number>(curB);
    verifyIds[0] = st.anchor;
    for (let i = 0; i < nDraft; i++) verifyIds[i + 1] = draftToks[i];
    return { verifyIds, lmHeadMs };
  };

  const finalizeSlot = (st: SlotState): void => {
    const text = tokenizer.decode(st.tokens);
    const avgAcceptLen = st.accLens.length ? st.accLens.reduce((a, b) => a + b, 0) / st.accLens.length : 0;
    completedPrompts.push({
      promptIndex: st.promptIndex,
      stream: st.s,
      tokens: st.tokens.length,
      promptTokens: st.promptTokens,
      prefillMs: +st.prefillMs.toFixed(1),
      avgAcceptLen: +avgAcceptLen.toFixed(2),
      text,
    });
    if (onPromptDone) {
      onPromptDone({ stream: st.s, promptIndex: st.promptIndex, tokens: st.tokens, text, avgAcceptLen });
    }
  };

  const commitVerify = (
    st: SlotState,
    nextTokens: Uint32Array,
    verifyTaps: Float16Array,
    tapsNchwF16: Float16Array | null = null,
  ): void => {
    const verifyIds = st.verifyIds!;
    const nDraft = verifyIds.length - 1;
    let matched = 0;
    while (matched < nDraft && nextTokens[matched] === verifyIds[matched + 1]) matched++;
    const bonus = nextTokens[matched];
    const acc = matched + 1;

    const newTokens: number[] = [];
    const newSources: string[] = [];
    let hitEos = false;
    for (let i = 0; i < matched; i++) {
      if (st.tokens.length >= maxNewTokens) break;
      const tid = verifyIds[i + 1];
      st.tokens.push(tid); st.sources.push(drafter.backend);
      newTokens.push(tid); newSources.push(drafter.backend);
      if (tokenizer.eosIds.has(tid)) { hitEos = true; break; }
    }
    if (!hitEos && st.tokens.length < maxNewTokens) {
      st.tokens.push(bonus); st.sources.push('target');
      newTokens.push(bonus); newSources.push('target');
      if (tokenizer.eosIds.has(bonus)) hitEos = true;
    }

    totalDecodeToks += newTokens.length;
    st.steps++;
    st.accLens.push(acc);
    if (adaptiveHorizon) {
      st.emaAcc = 0.65 * st.emaAcc + 0.35 * acc;
      if (st.emaAcc >= 6.5) st.verifyB = B;
      else if (st.emaAcc >= 4.2) st.verifyB = Math.min(12, B);
      else if (st.emaAcc >= 2.4) st.verifyB = Math.min(8, B);
      else st.verifyB = Math.min(4, B);
    }

    const prevStart = st.start;
    st.start += acc;
    targetDecoder.streamPos[st.s] = st.start;
    st.anchor = bonus;
    st.verifyIds = null;

    if (onBlock) {
      onBlock({ stream: st.s, promptIndex: st.promptIndex, newTokens, newSources, matched, acc });
    }

    if (hitEos || st.tokens.length >= maxNewTokens || st.start + B >= targetDecoder.maxSeq || st.start + B >= drafter.maxCtxSeq) {
      st.done = true;
      st.pendingIngest = null;
      finalizeSlot(st);
    } else if (useGpuNchwTaps && tapsNchwF16) {
      st.pendingIngest = { taps: tapsNchwF16, cnt: acc, startPos: prevStart, prepackedNchw: true };
    } else {
      st.pendingIngest = { taps: verifyTaps.subarray(0, acc * tapStride), cnt: acc, startPos: prevStart, prepackedNchw: false };
    }
  };

  const wallT0 = performance.now();
  await assignNextPrompt(0);
  await assignNextPrompt(1);

  let activeDecodeMs = 0;
  let totalOverlapSteps = 0, totalOverlapWallMs = 0, totalGpuMs = 0, totalAneMs = 0, totalLmMs = 0;
  let totalVerifySteps = 0;

  // Prime Stream 0 with an initial draft
  if (!states[0].done && states[0].pendingIngest) {
    const tD0 = performance.now();
    const p = states[0].pendingIngest;
    const d = await drafter.stepAndDraft(p.taps, p.cnt, p.startPos, mkNoise(states[0].anchor), states[0].start, 0, { prepackedNchw: !!p.prepackedNchw });
    states[0].pendingIngest = null;
    totalAneMs += d.ms;
    const { verifyIds, lmHeadMs } = await buildVerifyIds(states[0], d);
    states[0].verifyIds = verifyIds;
    totalLmMs += lmHeadMs;
    activeDecodeMs += performance.now() - tD0;
  }

  let cur = states[0].verifyIds ? 0 : 1;
  while (!states[0].done || !states[1].done || nextQueueIdx < promptIdsList.length) {
    // Immediately refill any finished stream from the prompt queue (continuous batching!)
    for (const s of [0, 1]) {
      if (states[s].done && nextQueueIdx < promptIdsList.length) {
        await assignNextPrompt(s);
      }
    }
    if (states[0].done && states[1].done) break;

    const stCur = states[cur], other = 1 - cur, stOther = states[other];
    if (stCur.done) {
      cur = other;
      continue;
    }

    const tIter = performance.now();
    if (!stCur.verifyIds && stCur.pendingIngest) {
      const p = stCur.pendingIngest;
      const d = await drafter.stepAndDraft(p.taps, p.cnt, p.startPos, mkNoise(stCur.anchor), stCur.start, cur, { prepackedNchw: !!p.prepackedNchw });
      stCur.pendingIngest = null;
      totalAneMs += d.ms;
      const { verifyIds, lmHeadMs } = await buildVerifyIds(stCur, d);
      stCur.verifyIds = verifyIds;
      totalLmMs += lmHeadMs;
    }

    if (!stOther.done && stOther.pendingIngest) {
      const pOther = stOther.pendingIngest;
      const noiseOther = mkNoise(stOther.anchor);
      const tStep = performance.now();
      const gpuP = targetDecoder.forward(stCur.verifyIds!, stCur.start, { captureTaps: true, tapsNchw: useGpuNchwTaps, stream: cur });
      const aneP = drafter.stepAndDraft(pOther.taps, pOther.cnt, pOther.startPos, noiseOther, stOther.start, other, { prepackedNchw: !!pOther.prepackedNchw });
      const [gpuRes, aneRes] = await Promise.all([gpuP, aneP]);
      totalOverlapWallMs += performance.now() - tStep;
      totalOverlapSteps++;
      totalVerifySteps++;
      totalGpuMs += gpuRes.ms;
      totalAneMs += aneRes.ms;

      stOther.pendingIngest = null;
      commitVerify(stCur, gpuRes.nextTokens, gpuRes.tapsF16!, gpuRes.tapsNchwF16 ?? null);
      const { verifyIds, lmHeadMs } = await buildVerifyIds(stOther, aneRes);
      stOther.verifyIds = verifyIds;
      totalLmMs += lmHeadMs;
      cur = other;
    } else {
      const gpuRes = await targetDecoder.forward(stCur.verifyIds!, stCur.start, { captureTaps: true, tapsNchw: useGpuNchwTaps, stream: cur });
      totalVerifySteps++;
      totalGpuMs += gpuRes.ms;
      commitVerify(stCur, gpuRes.nextTokens, gpuRes.tapsF16!, gpuRes.tapsNchwF16 ?? null);
    }
    activeDecodeMs += performance.now() - tIter;
  }

  completedPrompts.sort((a, b) => a.promptIndex - b.promptIndex);
  const wallMs = performance.now() - wallT0;
  return {
    totalPrefillMs,
    decodeMs: activeDecodeMs,
    wallMs,
    aggregateTokPerSec: activeDecodeMs > 0 ? (totalDecodeToks * 1000) / activeDecodeMs : 0,
    totalDecodeToks,
    overlapSteps: totalOverlapSteps,
    avgOverlapWallMs: totalOverlapSteps ? totalOverlapWallMs / totalOverlapSteps : 0,
    avgGpuVerifyMs: totalVerifySteps ? totalGpuMs / totalVerifySteps : 0,
    avgAneDraftMs: totalVerifySteps ? totalAneMs / totalVerifySteps : 0,
    avgLmHeadMs: totalVerifySteps ? totalLmMs / totalVerifySteps : 0,
    prompts: completedPrompts,
  };
}
