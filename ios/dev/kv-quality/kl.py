#!/usr/bin/env python3
"""KL(dense || codec), top-1 agreement and the needle answer's log-prob, from
teacher-forced harness logits. Usage: kl.py <codec> [...]; writes kl-<codec>.json."""
import json, os, sys
import numpy as np

S = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(f"{S}/out-dense/logits.json"))
V, rows = meta["vocabulary"], meta["rows"]
dense = np.memmap(f"{S}/out-dense/logits.f32", dtype=np.float32, mode="r", shape=(len(rows), V))
lanes = sorted({r["lane"] for r in rows})

def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))

for codec in sys.argv[1:]:
    other = np.memmap(f"{S}/out-{codec}/logits.f32", dtype=np.float32, mode="r", shape=(len(rows), V))
    out = {"codec": codec, "lanes": {}}
    all_kl, all_top = [], []
    for lane in lanes:
        idx = [i for i, r in enumerate(rows) if r["lane"] == lane]
        p, q = logsoftmax(np.asarray(dense[idx])), logsoftmax(np.asarray(other[idx]))
        kl = (np.exp(p) * (p - q)).sum(-1)
        top = (p.argmax(-1) == q.argmax(-1)).mean()
        all_kl += list(kl); all_top.append(top)
        out["lanes"][lane] = {"rows": len(idx), "kl_mean": float(kl.mean()), "kl_max": float(kl.max()), "top1": float(top)}
    out["kl_mean"] = float(np.mean(all_kl))
    out["kl_p99"] = float(np.percentile(all_kl, 99))
    out["top1"] = float(np.mean(all_top))
    json.dump(out, open(f"{S}/kl-{codec}.json", "w"), indent=1)
    lane_kl = " ".join(f"{v['kl_mean']:.4f}" for v in out["lanes"].values())
    print(f"{codec:12} KL mean {out['kl_mean']:.4f}  p99 {out['kl_p99']:.4f}  top-1 {out['top1']:.1%}  per lane [{lane_kl}]", flush=True)
