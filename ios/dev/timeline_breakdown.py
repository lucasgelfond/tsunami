#!/usr/bin/env python3
"""Split decode time per token from the engine's expert read timeline.

Usage: timeline_breakdown.py timeline.csv   (from GET /api/debug/timeline on an
app launched with TSUNAMI_TIMELINE=1)

For each step (job) and streamed layer: `notice` is when the host saw the
layer's expert request, `answer` each expert handed to the GPU. Per layer:
  wait = last answer - notice        (the GPU stalled on reads/conversion)
  gpu  = next layer's notice - last answer  (GPU work until the next request)
Steps are decode steps with at least 20 noticed layers."""
import csv
import statistics
import sys
from collections import defaultdict

notice = {}                     # (step, layer) -> t
answers = defaultdict(list)     # (step, layer) -> [t]
for row in csv.DictReader(open(sys.argv[1])):
    t, kind, job, a = int(row["at_ns"]), row["kind"], int(row["job"]), int(row["a"])
    if kind == "notice":
        notice.setdefault((job, a), t)
    elif kind == "answer":
        answers[(job, a)].append(t)

steps = defaultdict(list)
for (step, layer), t in notice.items():
    steps[step].append((t, layer))

per_token, waits, gpus, firsts = [], [], [], []
for step, layers in sorted(steps.items()):
    if len(layers) < 20:
        continue
    layers.sort()
    span = layers[-1][0] - layers[0][0]
    w = g = 0
    for i, (t, layer) in enumerate(layers):
        done = max(answers.get((step, layer), [t]))
        w += done - t
        if i + 1 < len(layers):
            g += max(0, layers[i + 1][0] - done)
    per_token.append(span); waits.append(w); gpus.append(g)
    firsts.append(len(layers))

if not per_token:
    sys.exit("no decode steps with 20+ noticed layers")
ms = lambda v: statistics.median(v) / 1e6
print(f"steps {len(per_token)} · layers noticed per step {statistics.median(firsts):.0f}")
print(f"first notice -> last notice per token: {ms(per_token):.1f} ms (median)")
print(f"  waiting on experts (notice -> last landing): {ms(waits):.1f} ms")
print(f"  GPU between layers (landing -> next notice):  {ms(gpus):.1f} ms")
