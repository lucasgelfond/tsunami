"""Rows, anchors and the tokens the float32 math drafts from them, for crates/ane/examples/check_dflash2.rs. Also writes the drafter's codebooks.

    .venv/bin/python steps.py <drafter.safetensors> <target.gguf> <codebooks.bin> <folder>
"""
import os
import sys

import numpy as np

from convert import head
from dflash2 import Draft, Reference

MASK = 124893
d = Draft(sys.argv[1])
books = [d.read(f"candidate_selector.{name}_codebook") for name in ("predecessor", "successor")]
np.concatenate(books).astype(np.float16).tofile(sys.argv[3])
vocabulary, fused, reference = head(sys.argv[2]).astype(np.float32), d.read("fc.weight"), Reference(d)
folder = sys.argv[4]
os.makedirs(folder, exist_ok=True)
rng = np.random.default_rng(1)
at = 0
embed = lambda token: vocabulary[token].tofile(f"{folder}/embed-{token}.f32")
embed(MASK)
for n, count in enumerate((40, 3, 16, 1, 7, 5, 2, 9, 300, 200, 4, 6)):
    taps = rng.standard_normal((count, d.taps_width)).astype(np.float32)
    anchor = int(rng.integers(1000, 100000))
    embed(anchor)
    x = np.stack([vocabulary[anchor]] + [vocabulary[MASK]] * (d.block - 1))
    # What the Core ML model can still hold.
    reference.k, reference.v = ([t[:, -(512 - 16):] for t in side] for side in (reference.k, reference.v)) if at else (reference.k, reference.v)
    h, selector = reference.step(taps, at, x, at + count)
    scores = h @ vocabulary.T
    tokens, before = [], anchor
    for slot in range(d.block - 1):
        top = np.argsort(-scores[slot])[:16]
        total = scores[slot][top] + books[1][top] @ (books[0][before] * selector[slot])
        before = int(top[np.argmax(total)])
        tokens.append(before)
    (taps @ fused.T).astype(np.float32).tofile(f"{folder}/rows-{n}.f32")
    np.array([anchor], np.uint32).tofile(f"{folder}/anchor-{n}.u32")
    np.array(tokens, np.uint32).tofile(f"{folder}/tokens-{n}.u32")
    at += count
