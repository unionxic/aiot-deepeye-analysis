"""2026-12-12: how the result depends on the maximum current of the single cell. -> ../results/V10_crate.json
The reports use 2C (EEMB LP104765 datasheet). This sweep changes only that limit, for split inference at a
30 s period, single cell and heterogeneous battery, at the assumed feature size (67.856 kB) and at the
largest size needed to keep accuracy (494.0 kB); everything else is v7_runs.py. It is a sensitivity check
of the 36% (35%) gain, not a new input."""
import json
import params_v4 as V
import params_v7 as S
import v4_runs as R4
import v7_runs as R7

RATES_C = [2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]
SIZES_KB = [S.FEAT_KB, 494.0]

if __name__ == "__main__":
    res = []
    for kb in SIZES_KB:
        R7.BURST["split"][1] = (R7.SB + V.BLE_TX_W, kb * 8.0 / V.BLE_KBPS, "burst")
        for c in RATES_C:
            V.LCO_DIS_C = c
            for tag, pk in [p for p in R7.PACKS if p[0] in ("lco", "ph1")]:
                r = R7.job(dict(id=f"split{kb:g}kB_P30_{tag}_{c}C", cfg="split", period=30.0, pack=pk, tag=tag, hours=40))
                r.pop("log")
                r.update(lco_dis_c=c, feat_kb=kb)
                res.append(r)
    json.dump(dict(rates_c=RATES_C, sizes_kb=SIZES_KB, runs=res), open(R4.RES + "V10_crate.json", "w"), indent=1)
