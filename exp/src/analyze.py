#!/usr/bin/env python
"""Paired comparison of every config against the baseline (same 765 questions).
usage: python analyze.py <out_dir> [baseline=b448]  -> prints a table and writes summary.json"""
import glob
import json
import math
import os
import sys

import numpy as np

out = sys.argv[1]
base_name = sys.argv[2] if len(sys.argv) > 2 else "b448"
rng = np.random.default_rng(0)


def load(name):
    rows = [json.loads(l) for l in open(os.path.join(out, name + ".jsonl"))]
    return rows


def mcnemar_exact(b, c):
    """two-sided exact binomial test on the discordant pairs"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


base = load(base_name)
b_ok = np.array([r["ok"] for r in base])
n = len(b_ok)
summary = {}
names = sorted(os.path.basename(p)[:-6] for p in glob.glob(os.path.join(out, "*.jsonl")))
print(f"{'config':28s} {'acc%':>6s} {'diff':>6s} {'95% CI':>15s} {'lost':>5s} {'gained':>6s} {'p':>7s} {'tokens':>7s} {'kB':>8s}")
for name in names:
    rows = load(name)
    ok = np.array([r["ok"] for r in rows])
    assert len(ok) == n
    d = ok - b_ok
    idx = rng.integers(0, n, size=(10000, n))
    boot = d[idx].mean(axis=1) * 100
    lo, hi = np.percentile(boot, [2.5, 97.5])
    lost, gained = int(((b_ok == 1) & (ok == 0)).sum()), int(((b_ok == 0) & (ok == 1)).sum())
    p = mcnemar_exact(lost, gained)
    kb = float(np.mean([r["feat_bytes"] for r in rows])) / 1000
    tok = float(np.mean([r["ntok"] for r in rows]))
    extra = {}
    if "jpeg_q" in rows[0]:
        extra = dict(jpeg_q_mean=float(np.mean([r["jpeg_q"] for r in rows])),
                     jpeg_q_min=int(min(r["jpeg_q"] for r in rows)),
                     jpeg_kb_mean=float(np.mean([r["jpeg_bytes"] for r in rows])) / 1000)
    summary[name] = dict(acc=float(ok.mean() * 100), correct=int(ok.sum()), n=n, diff=float(d.mean() * 100),
                         ci=[float(lo), float(hi)], lost=lost, gained=gained, p=p, tokens=tok, feat_kb=kb, **extra)
    print(f"{name:28s} {ok.mean() * 100:6.2f} {d.mean() * 100:+6.2f} [{lo:+6.2f},{hi:+6.2f}] {lost:5d} {gained:6d} {p:7.4f} {tok:7.1f} {kb:8.1f}"
          + (f"  jpeg q={extra['jpeg_q_mean']:.1f} (min {extra['jpeg_q_min']}) {extra['jpeg_kb_mean']:.1f}kB" if extra else ""))
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
