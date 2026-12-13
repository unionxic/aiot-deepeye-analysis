#!/usr/bin/env python
"""VizWiz: how often the model answers "unanswerable", and the paired difference split by whether
"unanswerable" is among the 10 reference answers. usage: python analyze_unans.py <dir> <base> <cfg> ..."""
import json, os, sys
import numpy as np
from analyze2 import load, sign_exact, fp
from lmms_vqa_eval_metric import EvalAIAnswerProcessor
P = EvalAIAnswerProcessor()
d, base_name = sys.argv[1], sys.argv[2]
base = load(d, base_name)
has = np.array([any(P(a) == "unanswerable" for a in r["gt"]) for r in base])
maj = np.array([sum(P(a) == "unanswerable" for a in r["gt"]) >= 3 for r in base])
un = lambda rows: np.array([P(r["pred"]) == "unanswerable" for r in rows])
b_ok, b_un = np.array([r["ok"] for r in base]), un(base)
print(f"문항 {len(base)}, 정답 후보에 unanswerable이 있는 문항 {has.sum()}, 3개 이상인 문항 {maj.sum()}")
print("| 조건 | unanswerable이라 답한 수 | 기준에서만 | 이 조건에서만 | 후보에 있는 문항의 차이 %p [95% 신뢰구간] (p) | 후보에 없는 문항의 차이 %p [95% 신뢰구간] (p) |")
print("|---|---|---|---|---|---|")
def part(dv):
    n = len(dv)
    idx = np.random.default_rng(0).integers(0, n, size=(10000, n))
    lo, hi = np.percentile(dv[idx].mean(axis=1) * 100, [2.5, 97.5])
    return f"{dv.mean()*100:+.2f} [{lo:+.2f}, {hi:+.2f}] ({fp(sign_exact(int((dv<0).sum()), int((dv>0).sum())))})"
print(f"| {base_name} (기준, 정답률 {b_ok[has].mean()*100:.2f} / {b_ok[~has].mean()*100:.2f}) | {b_un.sum()} | 0 | 0 | 기준 | 기준 |")
for name in sys.argv[3:]:
    rows = load(d, name)
    ok, u = np.array([r["ok"] for r in rows]), un(rows)
    dv = ok - b_ok
    print(f"| {name} | {u.sum()} | {(b_un & ~u).sum()} | {(~b_un & u).sum()} | {part(dv[has])} | {part(dv[~has])} |")
