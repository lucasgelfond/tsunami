// Generic Draft Method readout implementations mirroring `magnitude-family-contracts::DraftMethod`.
// Zero model-specific constants — reads geometry and weight names purely from `DraftDefinition`.
// Supports both `.safetensors` and `.gguf` draft artifacts.

import { readF32Tensor, readSafetensorAsF16, type GgufArtifact, type SafetensorsArtifact } from './gguf.ts';
import type { DraftSelectorDef } from '../families/contracts.ts';

export type DraftArtifact = GgufArtifact | SafetensorsArtifact;

function isGgufArtifact(artifact: DraftArtifact): artifact is GgufArtifact {
  return 'version' in artifact && 'meta' in artifact;
}

function readCodebookF16(artifact: DraftArtifact, name: string): Float16Array {
  if (isGgufArtifact(artifact)) {
    const f32 = readF32Tensor(artifact, name);
    const f16 = new Float16Array(f32.length);
    for (let i = 0; i < f32.length; i++) f16[i] = f32[i];
    return f16;
  }
  return readSafetensorAsF16(artifact, name);
}

/**
 * DFlash2 ordered CandidateSelector (`DraftMethod::DFlash2` in `magnitude-family-contracts`).
 *
 * Selects `nDraft` tokens sequentially starting from `anchorId`:
 *   score(s, k) = unary[s, k] + sum_r (predecessor[prev, r] * hiddenProj[s, r]) * successor[cand(s, k), r]
 */
/** The K best of each row of FP16 scores given in parts, best first. Halves are compared as integers in their own order, so few are converted. */
export function topKOfParts(parts: Float16Array[], rows: number, K: number): { topIds: Uint32Array; topVals: Float32Array } {
  const topIds = new Uint32Array(rows * K);
  const topVals = new Float32Array(rows * K);
  const keys = new Int32Array(K);
  for (let row = 0; row < rows; row++) {
    const base = row * K;
    keys.fill(-0x8000);
    let least = -0x8000;
    let first = 0;
    for (const part of parts) {
      const width = part.length / rows;
      const bits = new Int16Array(part.buffer, part.byteOffset + row * width * 2, width);
      for (let i = 0; i < width; i++) {
        const x = bits[i];
        const key = x >= 0 ? x : -(x & 0x7fff);
        if (key <= least) continue;
        let at = K - 1;
        while (at > 0 && keys[at - 1] < key) {
          keys[at] = keys[at - 1];
          topIds[base + at] = topIds[base + at - 1];
          topVals[base + at] = topVals[base + at - 1];
          at--;
        }
        keys[at] = key;
        topIds[base + at] = first + i;
        topVals[base + at] = part[row * width + i];
        least = keys[K - 1];
      }
      first += width;
    }
  }
  return { topIds, topVals };
}

export class CandidateSelector {
  readonly rank: number;
  readonly topK: number;
  readonly predecessor: Float16Array;
  readonly successor: Float16Array;
  private readonly _joint: Float32Array;

  constructor(artifact: DraftArtifact, selectorDef: DraftSelectorDef) {
    this.rank = selectorDef.rank;
    this.topK = selectorDef.topK;
    this.predecessor = readCodebookF16(artifact, selectorDef.predecessor);
    this.successor = readCodebookF16(artifact, selectorDef.successor);
    this._joint = new Float32Array(this.rank);
  }

  select(
    anchorId: number,
    nDraft: number,
    topIds: ArrayLike<number>,
    topVals: ArrayLike<number>,
    hiddenProjF16: ArrayLike<number>,
  ): Uint32Array {
    const R = this.rank;
    const K = this.topK;
    const predTbl = this.predecessor;
    const succTbl = this.successor;
    const joint = this._joint;
    const chosen = new Uint32Array(nDraft);

    let prev = anchorId;
    for (let s = 0; s < nDraft; s++) {
      const pOff = prev * R;
      const hOff = s * R;
      for (let r = 0; r < R; r++) {
        joint[r] = predTbl[pOff + r] * hiddenProjF16[hOff + r];
      }

      const cBase = s * K;
      let bestScore = -Infinity;
      let bestTok = topIds[cBase];
      for (let k = 0; k < K; k++) {
        const cand = topIds[cBase + k];
        const sOff = cand * R;
        let dot = 0.0;
        for (let r = 0; r < R; r++) {
          dot += joint[r] * succTbl[sOff + r];
        }
        const score = topVals[cBase + k] + dot;
        if (score > bestScore) {
          bestScore = score;
          bestTok = cand;
        }
      }
      chosen[s] = bestTok;
      prev = bestTok;
    }
    return chosen;
  }
}
