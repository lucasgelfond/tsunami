"""Checks a converted drafter against the float32 math, says where its operations run, and times it.

    .venv/bin/python check.py <drafter.safetensors> <target.gguf> <model.mlpackage> [cpu]
"""
import sys
import time
from collections import Counter

import coremltools as ct
import numpy as np
from coremltools.models.compute_plan import MLComputePlan

from convert import GIVEN, head
from dflash2 import Draft, Reference

units = ct.ComputeUnit.CPU_ONLY if "cpu" in sys.argv[4:] else ct.ComputeUnit.CPU_AND_NE
d = Draft(sys.argv[1])
began = time.time()
model = ct.models.MLModel(sys.argv[3], compute_units=units)
print(f"loaded in {time.time() - began:.1f}s")
B = d.block
S = next(i for i in model.get_spec().description.input if i.name == "k_in").type.multiArrayType.shape[3]

plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
where = Counter()
for op in plan.model_structure.program.functions["main"].block.operations:
    usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
    if usage:
        where[type(usage.preferred_compute_device).__name__] += 1
print("operations by device:", dict(where))

rng = np.random.default_rng(0)
reference = Reference(d)
vocabulary = head(sys.argv[2]).astype(np.float32)
fused = d.read("fc.weight")
half = np.float16
MASK = 124893
k, v = np.zeros((d.layers, d.kv_heads, d.head, S), half), np.zeros((d.layers, d.kv_heads, S, d.head), half)
seen = np.zeros(S, bool)
at = 0
for count in (B, B, 3, 7, 1):
    taps = rng.standard_normal((count, d.taps_width)).astype(np.float32)
    x = vocabulary[[int(rng.integers(1000, 100000))] + [MASK] * (B - 1)]
    padded = np.zeros((B, d.hidden), np.float32)
    padded[:count] = taps @ fused.T
    seen = np.concatenate([seen[B:], np.arange(B) < count])
    mask = np.concatenate([np.where(seen, 0, -1e4), np.zeros(B)]).astype(half)
    turn = lambda start: [t[None, None].astype(half) for t in d.rope(np.arange(start, start + B))]
    (cos_taps, sin_taps), (cos, sin) = turn(at), turn(at + count)
    feed = dict(context=padded.T[None, :, None].astype(half), cos_taps=cos_taps, sin_taps=sin_taps, x=(x * GIVEN).T[None, :, None].astype(half), cos=cos, sin=sin,
                mask=np.broadcast_to(mask, (1, 1, B, S + B)).copy(), k_in=k, v_in=v)
    out = model.predict(feed)
    k, v = out["k_out"].astype(half), out["v_out"].astype(half)
    h, selector = reference.step(taps, at, x, at + count)
    logits = h @ vocabulary.T
    want = np.argsort(-logits, axis=-1)[:, :16]
    scores = np.concatenate([out[f"logits_{n}"] for n in range(sum(name.startswith("logits_") for name in out))], 1)
    got = np.argsort(-scores, axis=-1)[:, :16]
    same = np.mean([len(set(a) & set(b)) / 16 for a, b in zip(got, want)])
    off = np.abs(np.take_along_axis(scores - logits, got, 1)).max()
    error = np.linalg.norm(out["selector"] - selector) / np.linalg.norm(selector)
    print(f"{count:2} new tokens: first choice the same in {np.mean(got[:, 0] == want[:, 0]):.0%}, {same:.0%} of the 16 shared, logits off by {off:.2f} at most, selector error {error:.3f}")
    at += count

times = []
for _ in range(40):
    began = time.perf_counter()
    model.predict(feed)
    times.append((time.perf_counter() - began) * 1000)
print(f"a step: median {np.median(times[5:]):.1f} ms, with Python's copies")
