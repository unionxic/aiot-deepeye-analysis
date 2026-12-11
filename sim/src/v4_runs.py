"""2026-12-01 wearable-camera rerun: clip-type devices and real-cell packs. PyBaMM engine.
Glasses runs with MixMax's paper values are NOT repeated here (results/V3.json).
Usage: python3 v4_runs.py [id-substring ...]  -> ../results/V4.json"""
import json
import sys
import time
from multiprocessing import Pool

import params as P
import params_v4 as V
import build as B
from pack import Pack
from sim import run, Cycle

import os
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
LK = V.looki_model()
VM = B.MEAN_V["LCO"]
DEV = {
    "W": dict(e_ref=V.W_WH, chg_c=V.LCO_CHG_C),
    "L": dict(e_ref=V.L_MAH / 1000.0 * VM, chg_c=V.LCO_CHG_C),
}
L_SB = LK["i_s_ma"] / 1000.0 * VM                       # standby, W
L_REC = (LK["i_s_ma"] + LK["d_i_ma"]) / 1000.0 * VM     # recording, W
L_OVH_S = LK["q0_mas"] / LK["d_i_ma"]                   # fixed cost per clip as seconds of recording
CONST = dict(looki=LK, L_SB=L_SB, L_REC=L_REC, L_OVH_S=L_OVH_S, L_E=DEV["L"]["e_ref"],
             W_E=V.W_WH, W_P_BASE=V.W_P_BASE, W_P_LTE=V.W_P_LTE, W_P_STREAM=V.W_P_STREAM,
             NPU_ADD_W=V.NPU_ADD_W, T_NPU=V.T_NPU, T_BLE=V.T_BLE, BLE_TX_W=V.BLE_TX_W,
             E_AI=dict(ble=V.BLE_TX_W * V.T_BLE,
                       lte=V.LTE_TX_W * (V.LTE_PROMO_S + V.T_LTE_UP) + V.LTE_TAIL_W * (V.CLOUD_TTFT_S + V.LTE_TAIL_S),
                       short=V.NPU_ADD_W * V.T_NPU["short"], describe=V.NPU_ADD_W * V.T_NPU["describe"]),
             E_GROSS=V.E_GROSS)


def make_pack(e_ref, pk, chg_c):
    P.LCO_DIS_C = V.LCO_DIS_C
    P.LCO_CHG_C = chg_c
    if pk["kind"] == "LCO":
        return B.make_pack("LCO", None, e_ref / B.E_REF_WH, "pb")
    if pk.get("cells", "paper") == "paper":
        return B.make_pack("MIX", pk["policy"], e_ref / B.E_REF_WH, "pb",
                           lis_rate=V.LIS_PAPER[pk["lis"]], lto_rate=V.REAL["dis_c"]["LTO"])
    r = V.REAL
    cells = []
    for chem in ("LTO", "LCO", "LiS"):
        e = e_ref * P.RATIO[chem] * r["wh_l"][chem] / r["wh_l"]["LCO"]     # same volume budget
        cells.append(B.make_cell(chem, e, e * r["chg_c"][chem], r["dis_c"][chem], "pb"))
    return Pack(cells, pk["policy"])


def chunks(p, t, kind, step=60.0):
    out = []
    while t > 1e-9:
        d = min(step, t)
        out.append((p, d, kind))
        t -= d
    return out


def ai_segs(base, kind, ai):
    """segments of one AI analysis on top of `base` W. Returns (segments, seconds used)."""
    if ai in ("short", "describe"):
        return [(base + V.NPU_ADD_W, V.T_NPU[ai], "burst")], V.T_NPU[ai]
    if ai == "ble":
        return [(base + V.BLE_TX_W, V.T_BLE, "burst")], V.T_BLE
    if ai == "lte":
        t1 = V.LTE_PROMO_S + V.T_LTE_UP
        t2 = V.CLOUD_TTFT_S + V.LTE_TAIL_S
        return [(base + V.LTE_TX_W, t1, "burst"), (base + V.LTE_TAIL_W, t2, kind)], t1 + t2
    return [], 0.0


def w_cycles(ai, T, phase):
    """Body camera, Axon's 14 h duty cycle. Buffering and recording draw the same power, so the
    pattern is 13.5 h of base load and one 0.5 h live stream (phase 0/1/2: early, middle, late).
    One AI analysis every T seconds (camera frames are already there)."""
    base = V.W_P_LTE if ai == "lte" else V.W_P_BASE
    tot = V.AXON["total_h"] * 3600.0
    st0 = (1.0, 6.75, 12.5)[phase] * 3600.0
    st1 = st0 + V.AXON["stream_h"] * 3600.0
    step = T if ai != "none" else 60.0
    cyc, t = [], 0.0
    while t < tot - 1e-6:
        stream = st0 <= t < st1
        p, kind = (V.W_P_STREAM, "burst") if stream else (base, "idle")
        segs, used = ai_segs(p, kind, ai)
        segs = segs + chunks(p, step - used, kind)
        cyc.append(Cycle(("ai" if ai != "none" else "use") + ("+stream" if stream else ""), segs, result=True))
        t += step
    return cyc, base


def l_cycles(ai, period, clip):
    """AI clip camera: one clip every `period` s, one analysis per clip."""
    t_clip = clip + L_OVH_S
    segs, used = ai_segs(L_REC, "burst", ai)
    if used < t_clip:
        segs = segs + [(L_REC, t_clip - used, "burst")]
    used = max(used, t_clip)
    segs = segs + chunks(L_SB, period - used, "idle")
    return [Cycle("clip", segs, result=True)], L_SB


def job(spec):
    t0 = time.time()
    d = DEV[spec["dev"]] if spec["dev"] in DEV else None
    pk = spec["pack"]
    if spec["dev"] == "G":
        import v3_runs as R
        e_ref, chg_c = R.E0, 1.5
        cl, idle = R.scenario(spec["ai"], spec.get("phase", 0), True), R.SB
    else:
        e_ref, chg_c = d["e_ref"], d["chg_c"]
        if spec["dev"] == "W":
            if spec["work"] == "const":
                cl, idle = [Cycle("use", chunks(spec["p"], 60.0, spec.get("kind", "idle")))], spec["p"]
            else:
                cl, idle = w_cycles(spec["ai"], spec.get("T", 60.0), spec.get("phase", 1))
        else:
            cl, idle = l_cycles(spec["ai"], spec["period"], spec["clip"])
    pack = make_pack(e_ref, pk, chg_c)
    loss = V.DCDC_LOSS_REAL if (pk["kind"] == "MIX" and pk.get("cells") == "real") else 0.0
    if loss:
        f = 1.0 / (1.0 - loss)
        idle *= f
        for c in cl:
            c.segments = [(p * f, t, k) for p, t, k in c.segments]
    k = [0]

    def chooser(p, t):
        c = cl[k[0] % len(cl)]
        k[0] += 1
        return c
    tl = [(spec["hours"] * 3600.0, "use")]
    if spec.get("then_charge_min"):
        tl.append((spec["then_charge_min"] * 60.0, "charge"))
    m, log = run(pack, tl, chooser, idle, P.LBT_FRAC * e_ref, log_dt=600.0, stop_fail=None)
    m["e_full_wh"] = pack.e_full_wh
    m["cells_full_wh"] = [c.e_full_wh for c in pack.cells]
    m["switch_wh"] = getattr(pack, "switch_wh", None)
    m["peak_w"] = getattr(pack, "peak_w", None)
    out = dict(spec=spec, m=m, wall_s=round(time.time() - t0, 1))
    ff = m["first_fail_s"]
    print(spec["id"], "| e_full", round(pack.e_full_wh, 3), "| first_fail_h", None if ff is None else round(ff / 3600, 2),
          m.get("first_fail_name"), "| dead_h", None if m["dead_at_s"] is None else round(m["dead_at_s"] / 3600, 2),
          "| chg", round(m["charged_wh"], 3), "| wall", out["wall_s"], flush=True)
    return out


MIX = [("pm04", dict(kind="MIX", cells="paper", policy="maximin", lis="0.4C")),
       ("ph04", dict(kind="MIX", cells="paper", policy="hybrid", lis="0.4C")),
       ("pm1", dict(kind="MIX", cells="paper", policy="maximin", lis="1C")),
       ("ph1", dict(kind="MIX", cells="paper", policy="hybrid", lis="1C")),
       ("rm", dict(kind="MIX", cells="real", policy="maximin")),
       ("rh", dict(kind="MIX", cells="real", policy="hybrid"))]
LCO = ("lco", dict(kind="LCO"))


def specs():
    s = []
    # ---- W: checks against the vendor's own numbers ----
    for name, p, kind in (("base", V.W_P_BASE, "idle"), ("lte", V.W_P_LTE, "idle"), ("stream", V.W_P_STREAM, "idle")):
        s.append(dict(id=f"W_const_{name}_lco", dev="W", work="const", p=p, kind=kind, pack=LCO[1], hours=20))
    # ---- W: Axon duty cycle, single cell, AI path x interval ----
    s.append(dict(id="W_axon_none_T0_ph1_lco", dev="W", work="axon", ai="none", phase=1, pack=LCO[1], hours=24))
    for ai in ("ble", "lte", "short", "describe"):
        for T in (30, 60, 300, 1800):
            s.append(dict(id=f"W_axon_{ai}_T{T}_ph1_lco", dev="W", work="axon", ai=ai, T=T, phase=1, pack=LCO[1], hours=24))
    # ---- W: packs ----
    for ai, T in (("none", 0), ("ble", 60), ("short", 60), ("describe", 60), ("short", 30), ("describe", 30)):
        for ph in (0, 1, 2):
            if ph != 1:
                s.append(dict(id=f"W_axon_{ai}_T{T}_ph{ph}_lco", dev="W", work="axon", ai=ai, T=T, phase=ph, pack=LCO[1], hours=24))
            for tag, pk in MIX:
                s.append(dict(id=f"W_axon_{ai}_T{T}_ph{ph}_{tag}", dev="W", work="axon", ai=ai, T=T, phase=ph, pack=pk, hours=28))
    # ---- L: clip camera, single cell ----
    for period, clip in ((30, 5), (60, 5), (120, 9), (180, 11)):
        for ai in ("none", "ble", "short", "describe"):
            s.append(dict(id=f"L_{ai}_P{period}_lco", dev="L", work="clip", ai=ai, period=period, clip=clip, pack=LCO[1], hours=30))
    # ---- L: packs ----
    for ai, period in (("none", 60), ("ble", 60), ("short", 60), ("describe", 60), ("ble", 30), ("short", 30)):
        for tag, pk in MIX:
            s.append(dict(id=f"L_{ai}_P{period}_{tag}", dev="L", work="clip", ai=ai, period=period, clip=5, pack=pk, hours=36))
    # ---- G: glasses, Meta scenario, real-cell pack (paper-value packs are in V3.json) ----
    for ph in range(24):
        for tag, pk in MIX[4:]:
            s.append(dict(id=f"G_scen_cloud_ph{ph}_{tag}", dev="G", work="scen", ai="cloud", phase=ph, pack=pk, hours=40))
    # ---- charging: W after half a shift, 30 min on the charger ----
    for tag, pk in (LCO, MIX[2], MIX[4]):
        s.append(dict(id=f"W_chg_{tag}", dev="W", work="axon", ai="none", phase=2, pack=pk, hours=7, then_charge_min=30))
    for tag, pk in (LCO, MIX[2], MIX[4]):
        s.append(dict(id=f"L_chg_{tag}", dev="L", work="clip", ai="none", period=60, clip=5, pack=pk, hours=4.5, then_charge_min=20))
    return s


if __name__ == "__main__":
    S = specs()
    if len(sys.argv) > 1:
        S = [x for x in S if any(a in x["id"] for a in sys.argv[1:])]
    print(json.dumps(CONST, indent=1), len(S), "runs", flush=True)
    with Pool(2) as pool:
        res = pool.map(job, S, chunksize=1)
    json.dump(dict(const=CONST, runs=res), open(RES + ("V4.json" if len(sys.argv) == 1 else "V4_part.json"), "w"))
