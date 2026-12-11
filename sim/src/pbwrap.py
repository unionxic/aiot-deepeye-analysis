"""Adapter: PyBaMM-backed cell (pb_cell.PBCell) with the interface used by pack.Pack.

All electrical integration is done by PyBaMM's Thevenin model (open source).
This wrapper only adds bookkeeping: rated-current check, loss accounting, the
no-current relaxation of the RC branch (closed form of the same equation), and a
constant-power / constant-voltage charge loop built from PyBaMM power steps.
"""
import math
from pb_cell import PBCell


class PBWrap:
    def __init__(self, name, capacity_ah, ocv_points, r0, r1, c1, v_min, v_max,
                 max_dis_c, max_chg_w, soc0=1.0):
        self.name = name
        self.q = float(capacity_ah)
        self.r0, self.r1, self.c1 = float(r0), float(r1), float(c1)
        self.v_min, self.v_max = float(v_min), float(v_max)
        self.i_max = float(max_dis_c) * self.q
        self.max_chg_w = float(max_chg_w)
        self.pb = PBCell(name, capacity_ah, ocv_points, r0, r1, c1, v_min, v_max, soc0=soc0)
        self.loss_j = 0.0
        self.out_j = 0.0
        s = self.pb.get_state()
        self.pb.set_state((1.0, 0.0, 0.0, 0.0))
        self.e_full_wh = self.pb.energy_remaining_wh()
        self.pb.set_state(s)

    @property
    def soc(self):
        return self.pb.soc()

    def ocv(self, soc=None):
        return self.pb.ocv(soc)

    def energy_wh(self):
        return self.pb.energy_remaining_wh()

    def state(self):
        return (self.pb.get_state(), self.loss_j, self.out_j)

    def restore(self, st):
        self.pb.set_state(st[0])
        self.loss_j, self.out_j = st[1], st[2]

    def empty(self):
        return self.pb.soc() <= 0.003

    def full(self):
        return self.pb.soc() >= 0.999

    def step(self, power_w, dt):
        if power_w <= 0.0:
            self.rest(dt)
            return True, self.ocv()
        st = self.state()
        e0 = self.energy_wh()
        r = self.pb.step(power_w, dt, n_out=3)
        if not r["ok"]:
            self.restore(st)
            return False, 0.0
        if r["current_a"] > self.i_max or r["soc"] <= 0.0:
            self.restore(st)
            return False, r["v_terminal"]
        self.out_j += power_w * dt
        self.loss_j += max((e0 - self.energy_wh()) * 3600.0 - power_w * dt, 0.0)
        return True, r["v_terminal"]

    def rest(self, dt):
        s, v1, i, t = self.pb.get_state()
        self.pb.set_state((s, v1 * math.exp(-dt / (self.r1 * self.c1)), 0.0, t + dt))

    def charge(self, dt, power_w=None, h=60.0):
        p = self.max_chg_w if power_w is None else min(power_w, self.max_chg_w)
        acc = 0.0
        t = 0.0
        while t < dt - 1e-9 and not self.full():
            hh = min(h, dt - t)
            pp = p
            ok = False
            while pp > 0.01 * self.max_chg_w:
                r = self.pb.step(-pp, hh, n_out=3)
                if r["ok"]:
                    ok = True
                    break
                pp *= 0.6                     # constant-voltage taper
            if not ok:
                break
            acc += pp * hh / 3600.0
            t += hh
        return acc

    def time_to_full_s(self):
        return 3600.0 * max(self.e_full_wh - self.energy_wh(), 0.0) / self.max_chg_w
