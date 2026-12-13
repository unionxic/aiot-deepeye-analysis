#!/usr/bin/env python
"""Paired comparisons for the night runs (analyze.py is left as it is).
Same method as analyze.py: bootstrap 10,000 resamples (seed 0, fresh for every comparison), exact McNemar.
For VQA accuracy (scores in [0,1], not only 0/1) "lost"/"gained" count questions whose score went down/up
and the p-value is the exact sign test on those questions (equal to McNemar when scores are 0/1).

usage:
  python analyze2.py table <dir> <base> <cfg> [<cfg> ...]     markdown rows, each cfg against base
  python analyze2.py pairs <dir> <a>:<b> [<a>:<b> ...]        markdown rows, a against b
  python analyze2.py same <dir> <a> <b>                       number of identical answers
<cfg> may be path-like (other_dir/cfg) to pair files from another directory with the same questions.
"""
import json
import math
import os
import sys

import numpy as np


def load(d, name):
    p = name if name.endswith(".jsonl") else os.path.join(d, name + ".jsonl")
    return [json.loads(l) for l in open(p)]


def sign_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(rows, base):
    a = np.array([r["ok"] for r in rows], dtype=float)
    b = np.array([r["ok"] for r in base], dtype=float)
    assert len(a) == len(b), (len(a), len(b))
    assert all(x["i"] == y["i"] for x, y in zip(rows, base))
    d = a - b
    n = len(d)
    idx = np.random.default_rng(0).integers(0, n, size=(10000, n))
    lo, hi = np.percentile(d[idx].mean(axis=1) * 100, [2.5, 97.5])
    lost, gained = int((d < 0).sum()), int((d > 0).sum())
    diff = float(d.mean() * 100)
    r = dict(acc=float(a.mean() * 100), base=float(b.mean() * 100), n=n, diff=diff, lo=float(lo), hi=float(hi),
             lost=lost, gained=gained, p=sign_exact(lost, gained),
             noloss=bool(lo <= 0 <= hi and diff >= -1.5),
             tokens=float(np.mean([x["ntok"] for x in rows])),
             kb=float(np.mean([x["feat_bytes"] for x in rows])) / 1000)
    if "jpeg_q" in rows[0]:
        r.update(jq=float(np.mean([x["jpeg_q"] for x in rows])), jqmin=int(min(x["jpeg_q"] for x in rows)),
                 jkb=float(np.mean([x["jpeg_bytes"] for x in rows])) / 1000)
    return r


def fp(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def row(label, r, size=True):
    s = (f"| {label} | {r['acc']:.2f} | {r['diff']:+.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['lost']} | {r['gained']} "
         f"| {fp(r['p'])} | {'예' if r['noloss'] else '아니오'} |")
    if size:
        kb = f"{r['jkb']:.1f} (사진, quality 평균 {r['jq']:.1f}, 최소 {r['jqmin']})" if "jq" in r else f"{r['kb']:.1f}"
        s += f" {r['tokens']:.1f} | {kb} |"
    return s


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    if cmd == "table":
        base = load(d, sys.argv[3])
        print(f"기준 {sys.argv[3]}: {np.mean([r['ok'] for r in base]) * 100:.2f}% (n={len(base)})")
        print("| 조건 | 정답률 % | 차이 %p | 95% 신뢰구간 | 잃은 문항 | 얻은 문항 | p값 | 손실 없음 | token | 크기 kB |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name in sys.argv[4:]:
            print(row(name, paired(load(d, name), base)))
    elif cmd == "pairs":
        print("| 비교 | 앞쪽 정답률 % | 차이 %p | 95% 신뢰구간 | 잃은 문항 | 얻은 문항 | p값 | 손실 없음 기준 충족 |")
        print("|---|---|---|---|---|---|---|---|")
        for pair in sys.argv[3:]:
            a, b = pair.split(":")
            print(row(f"{a} 대 {b}", paired(load(d, a), load(d, b)), size=False))
    elif cmd == "same":
        a, b = load(d, sys.argv[3]), load(d, sys.argv[4])
        same = sum(x["pred"] == y["pred"] for x, y in zip(a, b))
        print(f"identical answers {same}/{len(a)}")
