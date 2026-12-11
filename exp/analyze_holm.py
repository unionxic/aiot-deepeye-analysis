"""Holm correction over every condition-vs-b448 comparison that exists as jsonl.
Family (a): per model x benchmark directory. Family (b): all directories together.
p values: exact sign test / McNemar as in analyze2.py. No new runs.
usage: python analyze_holm.py <dir> [<dir> ...]"""
import glob, os, sys
import analyze2 as A


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


rows = []
for d in sys.argv[1:]:
    base = A.load(d, "b448")
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        c = os.path.basename(f)[:-6]
        if c == "b448":
            continue
        r = A.load(d, c)
        if len(r) != len(base):
            continue
        rows.append((d, c, A.paired(r, base)))
allp = holm([r["p"] for _, _, r in rows])
fam = {}
for k, (d, c, r) in enumerate(rows):
    fam.setdefault(d, []).append(k)
perdir = [None] * len(rows)
for d, ks in fam.items():
    for k, a in zip(ks, holm([rows[k][2]["p"] for k in ks])):
        perdir[k] = a
print("| 묶음 | 비교 수 | 손실 판정 (규칙) | 그중 보정 전 p<0.05 | 묶음별 Holm 뒤 p<0.05 | 전체 Holm 뒤 p<0.05 |")
print("|---|---|---|---|---|---|")
for d, ks in fam.items():
    loss = [k for k in ks if not rows[k][2]["noloss"] and rows[k][2]["diff"] < 0]
    print(f"| {d} | {len(ks)} | {len(loss)} | {sum(rows[k][2]['p'] < .05 for k in loss)} | "
          f"{sum(perdir[k] < .05 for k in loss)} | {sum(allp[k] < .05 for k in loss)} |")
print("total comparisons", len(rows))
print("\n손실 판정 가운데 Holm 뒤 유의하지 않게 되는 것 (보정 전 p<0.05였던 것만), 그리고 처음부터 p>=0.05였던 것")
print("| 묶음 | 조건 | 차이 %p | 95% 신뢰구간 | p | 묶음별 Holm p | 전체 Holm p |")
print("|---|---|---|---|---|---|---|")
for k, (d, c, r) in enumerate(rows):
    if not r["noloss"] and r["diff"] < 0 and (perdir[k] >= .05 or allp[k] >= .05):
        print(f"| {d} | {c} | {r['diff']:+.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] | {A.fp(r['p'])} | {A.fp(perdir[k])} | {A.fp(allp[k])} |")
