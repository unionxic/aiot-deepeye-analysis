"""2026-12-03: single on-demand scenario on device B (clip camera).
Three placements of the model x three batteries x request intervals. -> ../results/V7.json
  cloud : capture, send the photo over BLE
  split : capture, encoder on the NPU, send the features over BLE
  local : capture, whole model on the NPU (119-token answer)
The run stops at the first failed activity (a request that cannot be served, or standby dying)."""
import json, sys, time
from multiprocessing import Pool
import params as P
import params_v4 as V
import params_v7 as S
import v4_runs as R4
from sim import run, Cycle

SB, REC = R4.L_SB, R4.L_REC
BURST = {"cloud": [(SB + V.BLE_TX_W, S.T_BLE_PHOTO, "burst")],
         "split": [(SB + V.NPU_ADD_W, S.T_ENC, "burst"), (SB + V.BLE_TX_W, S.T_BLE_FEAT, "burst")],
         "local": [(SB + V.NPU_ADD_W, S.T_LOCAL, "burst")]}


def cycles(cfg, period):
    """one request cycle followed by standby cycles of at most 60 s, repeated every `period` s"""
    req = [(REC, S.CLIP_S + R4.L_OVH_S, "burst")] + BURST[cfg]
    used = sum(s[1] for s in req)
    out = [Cycle("req", req, result=True)]
    left = period - used
    while left > 1e-9:
        d = min(60.0, left)
        out.append(Cycle("idle", [(SB, d, "idle")], result=False))
        left -= d
    return out, used


def job(spec):
    t0 = time.time()
    d = R4.DEV["L"]
    cl, used = cycles(spec["cfg"], spec["period"])
    pack = R4.make_pack(d["e_ref"], spec["pack"], d["chg_c"])
    k = [0]

    def chooser(p, t):
        c = cl[k[0] % len(cl)]
        k[0] += 1
        return c
    m, log = run(pack, [(spec["hours"] * 3600.0, "use")], chooser, SB, P.LBT_FRAC * d["e_ref"], log_dt=60.0 if spec["period"] < 1000 else 300.0, stop_fail=1)
    ff = m["first_fail_s"]
    out = dict(spec=spec, life_h=None if ff is None else ff / 3600.0, fail=m.get("first_fail_name"),
               requests=m["by_name"].get("req", 0), e_full_wh=pack.e_full_wh, left_wh=m.get("first_fail_wh"),
               left_cell_wh=m.get("first_fail_cell_wh"), req_s=used, wall_s=round(time.time() - t0, 1),
               log=[(round(t / 3600.0, 4), round(e, 5)) for t, e in log] if (spec["period"] == 30.0 or spec["period"] > 1000) else None)
    print(spec["id"], "| life_h", None if ff is None else round(ff / 3600, 2), out["fail"], "| req", out["requests"],
          "| left", None if out["left_wh"] is None else round(out["left_wh"], 3), "| wall", out["wall_s"], flush=True)
    return out


PACKS = [R4.LCO, R4.MIX[2], R4.MIX[3]]          # single LCO, MixMax as is (Li-S 1C), hybrid (Li-S 1C)

if __name__ == "__main__":
    J = []
    for cfg in ("cloud", "split", "local"):
        for period in S.PERIODS_S + [S.PERIOD_DIARY_S, S.PERIOD_MAX_S]:
            for tag, pk in PACKS:
                tagp = "day" if period > 30000 else ("dmax" if period > 1000 else str(int(period)))
                J.append(dict(id=f"{cfg}_P{tagp}_{tag}", cfg=cfg, period=period, pack=pk, tag=tag,
                              hours=60 if period > 1000 else 40))
    if len(sys.argv) > 1:
        J = [x for x in J if any(a in x["id"] for a in sys.argv[1:])]
    const = dict(SB=SB, REC=REC, e_ref=R4.DEV["L"]["e_ref"], ovh_s=R4.L_OVH_S, clip_s=S.CLIP_S, npu_add_w=V.NPU_ADD_W,
                 t_enc=S.T_ENC, t_local=S.T_LOCAL, feat_kb=S.FEAT_KB, t_ble_feat=S.T_BLE_FEAT, t_ble_photo=S.T_BLE_PHOTO,
                 ble_w=V.BLE_TX_W, req_per_day=S.REQ_PER_DAY, period_diary_s=S.PERIOD_DIARY_S,
                 req_per_day_max=S.REQ_PER_DAY_MAX, req_per_day_min=S.REQ_PER_DAY_MIN,
                 e_capture_j=(REC - SB) * (S.CLIP_S + R4.L_OVH_S),
                 peak_c={"capture": REC / R4.DEV["L"]["e_ref"], "npu": (SB + V.NPU_ADD_W) / R4.DEV["L"]["e_ref"],
                         "ble": (SB + V.BLE_TX_W) / R4.DEV["L"]["e_ref"]},
                 e_add_j={"cloud": V.BLE_TX_W * S.T_BLE_PHOTO, "split": V.NPU_ADD_W * S.T_ENC + V.BLE_TX_W * S.T_BLE_FEAT,
                          "local": V.NPU_ADD_W * S.T_LOCAL})
    print(json.dumps(const, indent=1), len(J), "runs", flush=True)
    with Pool(2) as pool:
        res = pool.map(job, J, chunksize=1)
    json.dump(dict(const=const, runs=res), open(R4.RES + ("V7.json" if len(sys.argv) == 1 else "V7_part.json"), "w"))
