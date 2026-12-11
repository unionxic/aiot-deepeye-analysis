"""PBCell: one battery cell simulated with PyBaMM's Thevenin ECM, stepped with
a constant POWER per step (positive = discharge, negative = charge).

How stepping is done
--------------------
The Thevenin model is built once with options {"operating mode": "power"}
(current is an algebraic variable solved so that V*I = P). The model is
discretised and compiled once by the IDAKLU solver. The applied power and the
initial state (SoC, RC overpotential, initial current guess) are all
pybamm.InputParameter objects, so every step() is a fresh solver.solve() over
[0, dt] starting from the cell's stored state. Because the state lives in this
Python object (not in a PyBaMM Solution), roll-back on an infeasible step is
trivial: the stored state is simply not overwritten.

Equations (PyBaMM Thevenin, 1 RC, constant parameters):
    V   = OCV(SoC) - I*R0 - V1          (PyBaMM stores eta1 = -V1)
    dV1/dt  = I/C1 - V1/(R1*C1)
    dSoC/dt = -I/(3600*Q)
    V*I = P   (algebraic)
"""
import copy as _copy

import numpy as np
import pybamm


class PBCell:
    def __init__(self, name, capacity_ah, ocv_points, r0_ohm, r1_ohm, c1_farad,
                 v_min, v_max, soc0=1.0, n_rc=1, solver=None):
        if n_rc != 1:
            raise NotImplementedError("only n_rc=1 is wired up (PyBaMM supports more)")
        self.name = name
        self.capacity_ah = float(capacity_ah)
        pts = sorted(ocv_points)
        self._soc_pts = np.array([p[0] for p in pts], dtype=float)
        self._ocv_pts = np.array([p[1] for p in pts], dtype=float)
        self.r0, self.r1, self.c1 = float(r0_ohm), float(r1_ohm), float(c1_farad)
        self.v_min, self.v_max = float(v_min), float(v_max)
        self.n_rc = n_rc
        # state
        self._soc = float(soc0)
        self._v1 = 0.0          # RC voltage, positive during discharge
        self._i_last = 0.0
        self._t = 0.0
        self._build(solver)

    # ------------------------------------------------------------------ build
    def _build(self, solver):
        model = pybamm.equivalent_circuit.Thevenin(
            options={"operating mode": "power", "number of rc elements": 1})
        # initial guess for the algebraic current variable -> input, so that the
        # consistent-initialisation Newton solve picks the physical (small) root
        i_var = model.variables["Current variable [A]"]
        model.initial_conditions[i_var] = pybamm.InputParameter("I guess [A]")

        pv = pybamm.ParameterValues("ECM_Example")
        soc_x, ocv_y = self._soc_pts, self._ocv_pts

        def ocv(soc):
            # linear interpolation of the user's (soc, volts) table
            return pybamm.Interpolant(soc_x, ocv_y, soc, name="user_ocv",
                                      interpolator="linear", extrapolate=True)

        r0, r1, c1 = self.r0, self.r1, self.c1
        pv.update({
            "Cell capacity [A.h]": self.capacity_ah,
            "Nominal cell capacity [A.h]": self.capacity_ah,
            "Open-circuit voltage [V]": ocv,
            "R0 [Ohm]": lambda T, I, s: pybamm.Scalar(r0),
            "R1 [Ohm]": lambda T, I, s: pybamm.Scalar(r1),
            "C1 [F]": lambda T, I, s: pybamm.Scalar(c1),
            "Entropic change [V/K]": 0.0,
            "Lower voltage cut-off [V]": self.v_min,
            "Upper voltage cut-off [V]": self.v_max,
            "Power function [W]": "[input]",
            "Initial SoC": "[input]",
            "Element-1 initial overpotential [V]": "[input]",
        }, check_already_exists=False)
        # SoC is not clipped to [0,1] by us; disable PyBaMM SoC events so that the
        # voltage limits are the only terminating condition
        model.events = [e for e in model.events if "SoC" not in e.name]
        self.param_values = pv
        self.solver = solver or pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)
        # Simulation.build() does parameter processing + mesh + discretisation
        sim = pybamm.Simulation(model, parameter_values=pv, solver=self.solver)
        sim.build()
        self.model = sim.built_model
        self._vars = ["Voltage [V]", "SoC", "Current [A]",
                      "Element-1 overpotential [V]", "Open-circuit voltage [V]"]

    # ------------------------------------------------------------- helpers
    def ocv(self, soc=None):
        s = self._soc if soc is None else soc
        return float(np.interp(s, self._soc_pts, self._ocv_pts))

    def _i_guess(self, p):
        e = self.ocv() - self._v1
        disc = e * e - 4.0 * self.r0 * p
        if disc < 0:
            return None
        return (e - np.sqrt(disc)) / (2.0 * self.r0)

    # ------------------------------------------------------------- API
    def soc(self):
        return self._soc

    def voltage(self):
        """terminal voltage at rest (= OCV)"""
        return self.ocv()

    def energy_remaining_wh(self):
        s = self._soc
        if s <= self._soc_pts[0]:
            return 0.0
        inner = self._soc_pts[(self._soc_pts > self._soc_pts[0]) & (self._soc_pts < s)]
        x = np.concatenate([[self._soc_pts[0]], inner, [s]])
        y = np.interp(x, self._soc_pts, self._ocv_pts)
        return float(np.trapezoid(y, x) * self.capacity_ah)

    def get_state(self):
        return (self._soc, self._v1, self._i_last, self._t)

    def set_state(self, st):
        self._soc, self._v1, self._i_last, self._t = st

    def copy(self):
        """cheap copy: shares the compiled model/solver, copies the state"""
        new = _copy.copy(self)
        return new

    def step(self, power_w, dt_s, n_out=11):
        p = float(power_w)
        fail = dict(v_terminal=None, soc=self._soc, current_a=None, ok=False)
        ig = self._i_guess(p)
        if ig is None:      # P beyond max deliverable power: no real current
            return fail
        if p == 0.0:
            p = 1e-12      # avoid the degenerate I=0 Jacobian
        inputs = {"Power function [W]": p, "Initial SoC": self._soc,
                  "Element-1 initial overpotential [V]": -self._v1,
                  "I guess [A]": ig}
        t_eval = np.linspace(0.0, float(dt_s), n_out)
        try:
            sol = self.solver.solve(self.model, t_eval, inputs=inputs)
        except pybamm.SolverError as e:
            fail["error"] = str(e)
            return fail
        if sol.termination != "final time":
            fail["termination"] = sol.termination
            return fail
        V = sol["Voltage [V]"].entries
        if V.min() < self.v_min - 1e-9 or V.max() > self.v_max + 1e-9:
            return fail
        soc = float(sol["SoC"].entries[-1])
        eta1 = float(sol["Element-1 overpotential [V]"].entries[-1])
        I = float(sol["Current [A]"].entries[-1])
        # commit
        self._soc, self._v1, self._i_last = soc, -eta1, I
        self._t += float(dt_s)
        return dict(v_terminal=float(V[-1]), soc=soc, current_a=I, ok=True)
