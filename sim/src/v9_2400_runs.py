"""2026-12-11: the three configurations with DeepEye's battery capacity. -> ../results/V9_2400.json
Only the capacity changes (375 mAh -> 2400 mAh, DeepEye, MobiSys 2017); everything else is v7_runs.py.
30 s period, single cell and heterogeneous battery.
2026-12-12: split inference is also run at 494.0 kB, the largest size needed to keep accuracy (exp/RESULT.md)."""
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
    R7.BURST["split"][1] = (R7.SB + V.BLE_TX_W, 494.0 * 8.0 / V.BLE_KBPS, "burst")
    for tag, pk in [p for p in R7.PACKS if p[0] in ("lco", "ph1")]:
        r = R7.job(dict(id=f"split494kB_P30_{tag}_2400", cfg="split", period=30.0, pack=pk, tag=tag, hours=120))
        r.pop("log")
        r.update(feat_kb=494.0)
        res.append(r)
    json.dump(dict(mah=MAH, e_ref_wh=R4.DEV["L"]["e_ref"], runs=res), open(R4.RES + "V9_2400.json", "w"), indent=1)
