"""Battery pack = one or more cells + a discharge policy + best-effort charging.

Discharge policies
  single   : one cell supplies everything.
  maximin  : MixMax (MobiSys 2023, Sec. 4.3). Discharge the cell(s) whose time-to-full
             under best-effort charging is the smallest; ties share the load in
             proportion to their charging speed.
  balance  : cell balancing (the "Bal" policy MixMax compares against): the cell with the
             highest state of charge discharges first, never above its rated power.
  hybrid   : MaxiMin until the first burst that the MaxiMin split cannot supply, then
             balance until the next charge (ours; no tuning parameter).
  burst    : burst-aware variant (ours). The low-power/high-capacity cell supplies the
             load first, but never above its rated power; the remainder is given to
             the other cells by the MaxiMin rule.
Power sharing between cells is modelled as a continuous split of the load power
(time-averaged view of the high-frequency round-robin switching circuit).
"""


class Pack:
    def __init__(self, cells, policy="single", eps_s=5.0):
        self.cells = cells
        self.policy = policy
        self.eps = eps_s
        self.e_full_wh = sum(c.e_full_wh for c in cells)
        self.fallbacks = 0          # times the nominal policy split was infeasible
        self.share_j = [0.0] * len(cells)
        self.hy_margin = 1.3
        self.hy_after = "reserve"      # what hybrid uses once MixMax's condition is broken
        self._hy_burst = False

    # ---------- state ----------
    def energy_wh(self):
        return sum(c.energy_wh() for c in self.cells)

    def state(self):
        return [c.state() for c in self.cells]

    def restore(self, st):
        for c, s in zip(self.cells, st):
            c.restore(s)

    def rated_w(self, c):
        """Rated max discharge power of a cell at its present OCV."""
        return c.i_max * c.ocv()

    # ---------- discharge ----------
    def cap_w(self, c, scale=1.0):
        """Power the cell can hold in steady state: limited by its rated current and by the
        current at which the terminal voltage reaches the cut-off (V = OCV - I (R0 + R1))."""
        e = c.ocv()
        pb = getattr(c, "pb", c)
        r = pb.r0 + pb.r1
        i = min(c.i_max, max(e - pb.v_min, 0.0) / r) * scale
        return max(i * (e - i * r), 0.0)

    def _try(self, alloc, dt):
        """alloc: {index: watts}. All-or-nothing."""
        st = self.state()
        vlow = 1e9
        for k, c in enumerate(self.cells):
            p = alloc.get(k, 0.0)
            if p > 1e-9:
                ok, v = c.step(p, dt)
                if not ok:
                    self.restore(st)
                    return False, k, v
                vlow = min(vlow, v)
            else:
                c.rest(dt)
        return True, -1, vlow

    def _group(self, idx, key, eps, weight):
        """cells sorted by key; cells whose keys differ by less than eps form one group"""
        order = sorted(idx, key=key)
        groups = []
        for k in order:
            if groups and abs(key(k) - key(groups[-1][0][0])) <= eps:
                groups[-1].append((k, weight(k)))
            else:
                groups.append([(k, weight(k))])
        return groups

    def _maximin_groups(self, idx):
        """MixMax Sec. 4.3: smallest time-to-full first; ties share by charging speed"""
        return self._group(idx, lambda k: self.cells[k].time_to_full_s(), self.eps,
                           lambda k: self.cells[k].max_chg_w)

    def _balance_groups(self, idx):
        """cell balancing: highest state of charge first; ties share by capacity"""
        return self._group(idx, lambda k: -self.cells[k].soc, 0.002,
                           lambda k: self.cells[k].e_full_wh)

    def _fill(self, groups, load, scale):
        """Give the load to the groups in order. Inside a group the load is shared by weight;
        a cell never gets more than cap_w, the excess goes to the others (water-filling)."""
        rem, alloc = load, {}
        for g in groups:
            if rem <= 1e-9:
                break
            w = dict(g)
            caps = {k: self.cap_w(self.cells[k], scale.get(k, 1.0)) for k in w}
            act = [k for k in w if caps[k] > 1e-9]
            left = min(rem, sum(caps[k] for k in act))
            rem -= left
            while act and left > 1e-9:
                sw = sum(w[k] for k in act)
                clip = [k for k in act if left * w[k] / sw > caps[k]]
                if not clip:
                    for k in act:
                        alloc[k] = left * w[k] / sw
                    break
                for k in clip:
                    alloc[k] = caps[k]
                    left -= caps[k]
                    act.remove(k)
        return alloc if rem <= 1e-9 else None

    def discharge(self, load_w, dt, kind="idle"):
        """Returns (ok, v_low). ok=False means the pack cannot supply the load (state unchanged)."""
        live = [k for k, c in enumerate(self.cells) if not c.empty()]
        if not live:
            return False, 0.0
        if kind == "burst":
            self.peak_w = max(getattr(self, "peak_w", 0.0), load_w)
        pol = "single" if len(self.cells) == 1 else self.policy
        if pol == "hybrid":
            # MixMax sizes the pack so that every cell type alone can supply the maximum load
            # (Sec. 4.4, S1). Check that condition at run time with the largest load seen so
            # far: while it holds use MaxiMin, once it is broken use balancing.
            if not self._hy_burst and getattr(self, "peak_w", 0.0) > min(self.cap_w(self.cells[k]) for k in live):
                self._hy_burst = True
                self.switch_wh = self.energy_wh()
            pol = self.hy_after if self._hy_burst else "maximin"
        scale = {}
        v = 0.0
        for attempt in range(120):
            idx = [k for k in live if scale.get(k, 1.0) > 0.02]
            if not idx:
                break
            if pol == "single":
                groups = [[(idx[0], 1.0)]]
            elif pol == "maximin":
                groups = self._maximin_groups(idx)
            elif pol == "balance":
                groups = self._balance_groups(idx)
            elif pol == "reserve":         # balancing, but the highest-rate cell is used last
                hi = max(idx, key=lambda k: self.cells[k].i_max / self.cells[k].q)
                rest = [k for k in idx if k != hi]
                groups = (self._balance_groups(rest) if rest else []) + [[(hi, 1.0)]]
            elif pol == "burst":           # lowest-power cell first, the rest by MaxiMin
                low = min(idx, key=lambda k: self.cells[k].i_max / self.cells[k].q)
                groups = [[(low, 1.0)]] + self._maximin_groups([k for k in idx if k != low])
            else:
                raise ValueError(pol)
            alloc = self._fill(groups, load_w, scale)
            if alloc is None:
                break
            ok, bad, v = self._try(alloc, dt)
            if ok:
                return self._done(alloc, dt, v, first=(attempt == 0))
            scale[bad] = scale.get(bad, 1.0) * 0.9     # the cell could not hold its share: lower it and retry
        return False, v

    def _done(self, alloc, dt, v, first):
        if not first:
            self.fallbacks += 1
        for k, p in alloc.items():
            self.share_j[k] += p * dt
        return True, v

    def rest(self, dt):
        for c in self.cells:
            c.rest(dt)

    # ---------- charge (best-effort, MixMax Sec. 4.2) ----------
    def charge(self, dt, charger_w=None):
        """Every non-full cell charges at its own maximum speed. If the charger
        budget is smaller, it is split in proportion to the maximum speeds."""
        self._hy_burst = False
        acc = 0.0
        t = 0.0
        h = 30.0
        while t < dt - 1e-9:
            hh = min(h, dt - t)
            act = [c for c in self.cells if not c.full()]
            if not act:
                break
            want = sum(c.max_chg_w for c in act)
            scale = 1.0 if charger_w is None or want <= charger_w else charger_w / want
            for c in act:
                acc += c.charge(hh, c.max_chg_w * scale)
            t += hh
        return acc

    def loss_wh(self):
        return sum(c.loss_j for c in self.cells) / 3600.0
