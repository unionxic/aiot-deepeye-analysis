"""1-RC Thevenin equivalent-circuit cell (pure Python, fast).

Same equations as PyBaMM's equivalent_circuit.Thevenin with constant R0, R1, C1:
    V  = OCV(soc) - I*R0 - V1          (I > 0 : discharge)
    dV1/dt  = I/C1 - V1/(R1*C1)
    dsoc/dt = -I / (3600*Q)
A step is driven by constant POWER (W). The current is solved from P = V*I.
"""
import bisect
import math


class Cell:
    def __init__(self, name, capacity_ah, ocv_points, r0, r1, c1, v_min, v_max,
                 max_dis_c, max_chg_w, soc0=1.0):
        self.name = name
        self.q = float(capacity_ah)
        pts = sorted(ocv_points)
        self._s = [p[0] for p in pts]
        self._v = [p[1] for p in pts]
        self.r0, self.r1, self.c1 = float(r0), float(r1), float(c1)
        self.v_min, self.v_max = float(v_min), float(v_max)
        self.i_max = float(max_dis_c) * self.q      # rated max discharge current (A)
        self.max_chg_w = float(max_chg_w)           # max charging power (W), CC stage
        self.soc = float(soc0)
        self.v1 = 0.0
        self.loss_j = 0.0                           # resistive loss so far (J)
        self.out_j = 0.0                            # energy delivered to load (J)
        # cumulative energy table: E(soc) = integral of OCV dq from 0 to soc (Wh)
        self._n = 2000
        self._etab = [0.0]
        hs = 1.0 / self._n
        for k in range(self._n):
            self._etab.append(self._etab[-1] + self.ocv((k + 0.5) * hs) * hs * self.q)
        self.e_full_wh = self._etab[-1]

    # ---------- helpers ----------
    def ocv(self, soc=None):
        s = self.soc if soc is None else soc
        s = min(max(s, 0.0), 1.0)
        k = bisect.bisect_right(self._s, s) - 1
        k = min(max(k, 0), len(self._s) - 2)
        s0, s1 = self._s[k], self._s[k + 1]
        v0, v1 = self._v[k], self._v[k + 1]
        return v0 + (v1 - v0) * (s - s0) / (s1 - s0)

    def energy_wh(self, soc=None):
        s = self.soc if soc is None else soc
        x = min(max(s, 0.0), 1.0) * self._n
        k = min(int(x), self._n - 1)
        return self._etab[k] + (self._etab[k + 1] - self._etab[k]) * (x - k)

    def state(self):
        return (self.soc, self.v1, self.loss_j, self.out_j)

    def restore(self, st):
        self.soc, self.v1, self.loss_j, self.out_j = st

    def empty(self):
        return self.soc <= 0.003

    def full(self):
        return self.soc >= 0.999

    # ---------- discharge ----------
    def step(self, power_w, dt, h_max=1.0):
        """Discharge at constant power for dt seconds.
        Returns (ok, v_min_seen). On failure the state is rolled back."""
        if power_w <= 0.0:
            return True, self.ocv() - self.v1
        st = self.state()
        tau = self.r1 * self.c1
        n = max(1, int(math.ceil(dt / min(h_max, max(tau / 5.0, 0.2)))))
        h = dt / n
        a = math.exp(-h / tau)
        vlow = 1e9
        for _ in range(n):
            e = self.ocv() - self.v1
            disc = e * e - 4.0 * self.r0 * power_w
            if disc < 0.0:
                self.restore(st)
                return False, 0.0
            i = (e - math.sqrt(disc)) / (2.0 * self.r0)
            v = e - i * self.r0
            if v < self.v_min or i > self.i_max:
                self.restore(st)
                return False, v
            vlow = min(vlow, v)
            # exact update of the RC branch for constant current over h
            self.loss_j += (i * i * self.r0 + self.v1 * self.v1 / self.r1) * h
            self.v1 = self.v1 * a + i * self.r1 * (1.0 - a)
            self.soc -= i * h / (3600.0 * self.q)
            self.out_j += power_w * h
            if self.soc <= 0.0:
                self.restore(st)
                return False, v
        return True, vlow

    def can_supply(self, power_w, dt):
        st = self.state()
        ok, v = self.step(power_w, dt)
        self.restore(st)
        return ok, v

    def rest(self, dt):
        """No current: the RC branch relaxes."""
        self.v1 *= math.exp(-dt / (self.r1 * self.c1))

    # ---------- charge ----------
    def charge(self, dt, power_w=None, h=5.0):
        """Constant-power charge limited by v_max (constant-voltage taper).
        Returns energy accepted at the terminals (Wh)."""
        p_set = self.max_chg_w if power_w is None else min(power_w, self.max_chg_w)
        acc = 0.0
        t = 0.0
        tau = self.r1 * self.c1
        while t < dt - 1e-9 and self.soc < 0.9995:
            hh = min(h, dt - t)
            e = self.ocv() - self.v1
            # charging current magnitude ic > 0 : V = e + ic*R0 ; P = V*ic
            ic = (-e + math.sqrt(e * e + 4.0 * self.r0 * p_set)) / (2.0 * self.r0)
            v = e + ic * self.r0
            if v > self.v_max:                       # CV stage
                ic = max((self.v_max - e) / self.r0, 0.0)
                v = self.v_max
            a = math.exp(-hh / tau)
            self.v1 = self.v1 * a + (-ic) * self.r1 * (1.0 - a)
            self.soc = min(1.0, self.soc + ic * hh / (3600.0 * self.q))
            acc += v * ic * hh / 3600.0
            t += hh
            if ic < 1e-4 * self.q:
                break
        return acc

    def time_to_full_s(self):
        """Linear estimate used by MaxiMin: remaining energy / max charging power."""
        need = self.e_full_wh - self.energy_wh()
        return 3600.0 * max(need, 0.0) / self.max_chg_w
