"""Time-line simulation of a wearable camera on a battery pack.

A cycle is a list of segments (power_w, seconds, kind) where kind is "burst" or "idle".
The chooser decides, at the start of every cycle, which cycle template to run
(e.g. on-device inference, offload, or skip) and may look at the pack state.
"""


class Cycle:
    def __init__(self, name, segments, latency_s=0.0, accuracy=0.0, sent_kb=0.0, result=True):
        self.name = name
        self.segments = segments          # [(power_w, dt_s, kind)]
        self.latency_s = latency_s        # time from capture to result
        self.accuracy = accuracy          # accuracy proxy of the model that produced the result
        self.sent_kb = sent_kb            # data that left the device
        self.result = result              # False for "skip" cycles (no inference result)
        self.period = sum(s[1] for s in segments)
        self.energy_j = sum(s[0] * s[1] for s in segments)
        self.peak_w = max(s[0] for s in segments)


def run(pack, timeline, chooser, idle_w, lbt_wh, log_dt=300.0, stop_fail=None):
    """timeline: [(seconds, mode)] with mode "use" | "charge" | "off".
    Returns a dict of metrics and an energy log [(t_s, energy_wh)]."""
    t = 0.0
    m = dict(cycles=0, results=0, failed=0, dead_s=0.0, lbt_s=0.0, use_s=0.0,
             lat_sum=0.0, acc_sum=0.0, sent_kb=0.0, first_fail_s=None, dead_at_s=None,
             by_name={}, charged_wh=0.0)
    log = [(0.0, pack.energy_wh())]
    next_log = log_dt
    dead = False
    consec = 0
    stopped = False

    def tick(dt):
        nonlocal t, next_log
        e = pack.energy_wh()
        if e < lbt_wh:
            m["lbt_s"] += dt
        t += dt
        if t >= next_log:
            log.append((t, e))
            next_log = t + log_dt

    for dur, mode in timeline:
        if stopped:
            break
        end = t + dur
        if mode == "charge":
            # charge in 60 s slices so that the energy log and LBT stay accurate
            while t < end - 1e-9:
                dt = min(60.0, end - t)
                m["charged_wh"] += pack.charge(dt)
                tick(dt)
            dead = False
            continue
        if mode == "off":
            while t < end - 1e-9:
                dt = min(300.0, end - t)
                pack.rest(dt)
                tick(dt)
            continue
        # mode == "use"
        while t < end - 1e-9:
            if dead:
                dt = min(60.0, end - t)
                m["dead_s"] += dt
                m["use_s"] += dt
                tick(dt)
                continue
            cyc = chooser(pack, t)
            failed = False
            for (p, dt, kind) in cyc.segments:
                if failed and kind == "burst":
                    p, kind = idle_w, "idle"       # the rest of a failed burst is spent idle
                ok, _ = pack.discharge(p, dt, kind)
                if not ok and kind == "burst":
                    failed = True
                    ok, _ = pack.discharge(idle_w, dt, "idle")
                if not ok:
                    dead = True
                    if m["dead_at_s"] is None:
                        m["dead_at_s"] = t
                    m["dead_s"] += dt
                m["use_s"] += dt
                tick(dt)
                if dead:
                    break
            m["cycles"] += 1
            if failed or dead:
                m["failed"] += 1
                consec += 1
                if m["first_fail_s"] is None:
                    m["first_fail_s"] = t - cyc.period
                    m["first_fail_wh"] = pack.energy_wh()
                    m["first_fail_cell_wh"] = [c.energy_wh() for c in pack.cells]
                    m["first_fail_name"] = cyc.name
                if stop_fail is not None and consec >= stop_fail:
                    stopped = True
                    break
            elif cyc.result:
                consec = 0
                m["results"] += 1
                m["lat_sum"] += cyc.latency_s
                m["acc_sum"] += cyc.accuracy
                m["sent_kb"] += cyc.sent_kb
            m["by_name"][cyc.name] = m["by_name"].get(cyc.name, 0) + (0 if (failed or dead) else 1)
    log.append((t, pack.energy_wh()))
    m["mean_latency_s"] = m["lat_sum"] / m["results"] if m["results"] else float("nan")
    m["mean_accuracy"] = m["acc_sum"] / m["results"] if m["results"] else float("nan")
    m["end_energy_wh"] = pack.energy_wh()
    m["loss_wh"] = pack.loss_wh()
    m["fallbacks"] = pack.fallbacks
    m["end_s"] = t
    m["share_wh"] = [x / 3600.0 for x in pack.share_j]
    m["cell_soc"] = [c.soc for c in pack.cells]
    m["cell_wh"] = [c.energy_wh() for c in pack.cells]
    return m, log
