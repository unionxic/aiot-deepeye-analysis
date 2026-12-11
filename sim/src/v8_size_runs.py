"""2026-12-11: split inference with larger transmitted features. -> ../results/V8_size.json
Only the BLE transmit time of the split configuration changes; everything else is v7_runs.py.
Sizes are mean transmitted bytes from the accuracy experiment (exp/RESULT.md):
  67.856 kB : assumed in v7 (SAGE, width 256)
  7.4 ... 1182.7 kB : widths 32 ... 5120 at 8 bits with 231 tokens (the x axis of the size figure)
  473.4 kB  : width 2048, 8-bit, VizWiz (smallest measured size without accuracy loss)
  494.0 kB  : width 2048, 8-bit, TextVQA (smallest measured size without accuracy loss)"""
import json
import params_v4 as V
import params_v7 as S
import v4_runs as R4
import v7_runs as R7

SIZES_KB = [S.FEAT_KB, 7.4, 14.8, 29.6, 59.1, 118.3, 236.5, 473.4, 494.0, 1182.7]
PACKS = [p for p in R7.PACKS if p[0] in ("lco", "ph1")]

if __name__ == "__main__":
    res = []
    for kb in SIZES_KB:
        t_ble = kb * 8.0 / V.BLE_KBPS
        R7.BURST["split"][1] = (R7.SB + V.BLE_TX_W, t_ble, "burst")
        e_req_j = (R7.REC - R7.SB) * (S.CLIP_S + R4.L_OVH_S) + V.NPU_ADD_W * S.T_ENC + V.BLE_TX_W * t_ble
        for period, ptag in ((30.0, "30"), (S.PERIOD_MAX_S, "dmax")):
            for tag, pk in PACKS:
                r = R7.job(dict(id=f"split{kb:g}kB_P{ptag}_{tag}", cfg="split", period=period, pack=pk, tag=tag,
                                hours=60 if period > 1000 else 40))
                r.pop("log")
                r.update(feat_kb=kb, t_ble_s=t_ble, e_req_j=e_req_j)
                res.append(r)
    json.dump(dict(sizes_kb=SIZES_KB, runs=res), open(R4.RES + "V8_size.json", "w"), indent=1)
