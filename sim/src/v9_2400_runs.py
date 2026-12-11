"""2026-12-11: the three configurations with DeepEye's battery capacity. -> ../results/V9_2400.json
Only the capacity changes (375 mAh -> 2400 mAh, DeepEye, MobiSys 2017); everything else is v7_runs.py.
30 s period, single cell and heterogeneous battery."""
import json
import params_v4 as V
import v4_runs as R4
import v7_runs as R7

MAH = 2400.0

if __name__ == "__main__":
    R4.DEV["L"]["e_ref"] *= MAH / V.L_MAH
    res = []
    for cfg in ("cloud", "split", "local"):
        for tag, pk in [p for p in R7.PACKS if p[0] in ("lco", "ph1")]:
            r = R7.job(dict(id=f"{cfg}_P30_{tag}_2400", cfg=cfg, period=30.0, pack=pk, tag=tag, hours=120))
            r.pop("log")
            res.append(r)
    json.dump(dict(mah=MAH, e_ref_wh=R4.DEV["L"]["e_ref"], runs=res), open(R4.RES + "V9_2400.json", "w"), indent=1)
