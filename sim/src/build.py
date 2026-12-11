"""Builders: cells, packs and load cycles from params.py."""
import params as P
from pack import Pack
from sim import Cycle


def _mean_ocv(ocv, n=2000):
    pts = sorted(ocv)
    tot = 0.0
    for k in range(n):
        s = (k + 0.5) / n
        for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
            if s0 <= s <= s1:
                tot += v0 + (v1 - v0) * (s - s0) / (s1 - s0)
                break
    return tot / n


MEAN_V = {k: _mean_ocv(c["ocv"]) for k, c in P.CHEM.items()}
E_REF_WH = P.Q_REF_AH * MEAN_V["LCO"]          # energy of the single LCO reference cell


def make_cell(chem, energy_wh, chg_w, dis_rate, engine="pb", soc0=1.0):
    """dis_rate: rated max discharge as power/energy (1/h), i.e. a C-rate."""
    if engine == "pb":
        from pbwrap import PBWrap as K
    else:
        from cell import Cell as K
    c = P.CHEM[chem]
    q = energy_wh / MEAN_V[chem]
    r1 = c["r1q"] / q
    return K(chem, q, c["ocv"], c["r0q"] / q, r1, c["tau"] / r1, c["v_min"], c["v_max"],
             dis_rate, chg_w, soc0=soc0)


def make_pack(kind="LCO", policy=None, scale=1.0, engine="pb", lco_dis_c=None,
              lis_rate=None, soc0=1.0, lto_rate=None):
    """kind "LCO": single cell of the reference volume.
    kind "MIX": MixMax pack of the same volume (LTO + LCO + Li-S)."""
    e_ref = E_REF_WH * scale
    dis = P.LCO_DIS_C if lco_dis_c is None else lco_dis_c
    chg_ref = P.LCO_CHG_C * e_ref                  # W for a full-volume LCO cell
    if kind == "LCO":
        return Pack([make_cell("LCO", e_ref, chg_ref, dis, engine, soc0)], "single")
    cells = []
    for chem in ("LTO", "LCO", "LiS"):
        r = P.RATIO[chem]
        e = e_ref * r * P.E_REL[chem]
        chg = chg_ref * r * P.S_REL[chem]
        rate = dis * P.P_REL[chem] / P.E_REL[chem]
        if chem == "LiS" and lis_rate is not None:
            rate = lis_rate
        if chem == "LTO" and lto_rate is not None:
            rate = lto_rate
        cells.append(make_cell(chem, e, chg, rate, engine, soc0))
    return Pack(cells, policy or "maximin")


# ---------------- load cycles ----------------
def cyc_local(app="life", period=None, p_inf=None):
    T = P.PERIOD_S if period is None else period
    p = P.P_INF_W if p_inf is None else p_inf
    t = P.T_INF[app]
    return Cycle("local_big", [(p, t, "burst"), (P.IDLE_W, T - t, "idle")],
                 latency_s=t, accuracy=P.ACC["big_local"])


def cyc_small(period=None):
    T = P.PERIOD_S if period is None else period
    t = P.E_SMALL_J / P.P_INF_W
    return Cycle("local_small", [(P.P_INF_W, t, "burst"), (P.IDLE_W, T - t, "idle")],
                 latency_s=t, accuracy=P.ACC["small_local"])


def cyc_bt(period=None, kb=None, kbps=None, pre=None, acc=None):
    T = P.PERIOD_S if period is None else period
    kb = P.IMG_KB if kb is None else kb
    r = P.BT["kbps"] if kbps is None else kbps
    t = kb * 8.0 / r
    seg = list(pre or [])
    used = sum(s[1] for s in seg)
    seg += [(P.BT["tx_w"] + P.AWAKE_W, t, "burst"), (P.BT["tail_w"] + P.IDLE_W, P.BT["tail_s"], "idle")]
    used += t + P.BT["tail_s"]
    seg.append((P.IDLE_W, max(T - used, 0.01), "idle"))
    c = Cycle("offload_bt", seg, latency_s=t + P.SERVER_S + (used - t - P.BT["tail_s"]),
              accuracy=P.ACC["offload"] if acc is None else acc, sent_kb=kb)
    c.fits = used <= T          # False: the transfer does not finish within one capture period
    return c


def cyc_wifi(period=None, kb=None, mbps=None, psm_w=0.0, pre=None):
    """psm_w: extra power to stay associated between photos (0 = no standby cost)."""
    T = P.PERIOD_S if period is None else period
    kb = P.IMG_KB if kb is None else kb
    r = P.WIFI["mbps"] if mbps is None else mbps
    t = kb * 8.0 / (r * 1000.0)
    seg = list(pre or [])
    pre_s = sum(s[1] for s in seg)
    seg += [(P.WIFI["promo_w"] + P.AWAKE_W, P.WIFI["promo_s"], "burst"),
            (P.WIFI["tx_w"] + P.AWAKE_W, t, "burst"),
            (P.WIFI["tail_w"] + P.IDLE_W, P.WIFI["tail_s"], "idle")]
    used = pre_s + P.WIFI["promo_s"] + t + P.WIFI["tail_s"]
    seg.append((P.IDLE_W + psm_w, max(T - used, 0.01), "idle"))
    c = Cycle("offload_wifi", seg, latency_s=pre_s + P.WIFI["promo_s"] + t + P.SERVER_S,
              accuracy=P.ACC["offload"], sent_kb=kb)
    c.fits = used <= T
    return c


def cyc_lte(period=None, kb=None):
    T = P.PERIOD_S if period is None else period
    kb = P.IMG_KB if kb is None else kb
    t = kb * 8.0 / (P.LTE["mbps"] * 1000.0)
    p_tx = P.LTE["beta_w"] + P.LTE["alpha_u"] * P.LTE["mbps"]
    seg = [(P.LTE["promo_w"], P.LTE["promo_s"], "burst"), (p_tx, t, "burst"),
           (P.LTE["tail_w"], P.LTE["tail_s"], "burst")]
    used = P.LTE["promo_s"] + t + P.LTE["tail_s"]
    seg.append((P.IDLE_W, T - used, "idle"))
    return Cycle("offload_lte", seg, latency_s=P.LTE["promo_s"] + t + P.SERVER_S,
                 accuracy=P.ACC["offload"], sent_kb=kb)


def cyc_mixed_offload(period=None):
    """small on-device model first, then the same photo is sent over Bluetooth."""
    t = P.E_SMALL_J / P.P_INF_W
    c = cyc_bt(period, pre=[(P.P_INF_W, t, "burst")])
    c.name = "mixed_offload"
    return c


LOADS = {
    "local": lambda app="life": (lambda pack, t: cyc_local(app)),
    "small": lambda app="life": (lambda pack, t: cyc_small()),
    "bt": lambda app="life": (lambda pack, t: cyc_bt()),
    "wifi": lambda app="life": (lambda pack, t: cyc_wifi()),
    "lte": lambda app="life": (lambda pack, t: cyc_lte()),
}


def chooser_fixed(cyc):
    return lambda pack, t: cyc


def chooser_mixed(every=4):
    """small model on every photo; every `every`-th photo is also sent out (Bluetooth)."""
    small, off = cyc_small(), cyc_mixed_offload()
    state = {"n": 0}

    def ch(pack, t):
        state["n"] += 1
        return off if state["n"] % every == 0 else small
    return ch


def small_seg():
    """the burst of one small-model inference on the glasses"""
    return (P.P_INF_W, P.E_SMALL_J / P.P_INF_W, "burst")


def chooser_cascade(every, link="bt", **kw):
    """small model on every photo; every `every`-th photo is also sent out."""
    small = cyc_small(kw.get("period"))
    f = cyc_bt if link == "bt" else cyc_wifi
    off = f(pre=[small_seg()], **kw)
    off.name = "cascade_" + link
    state = {"n": 0}

    def ch(pack, t):
        state["n"] += 1
        return off if state["n"] % every == 0 else small
    return ch
