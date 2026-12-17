"""
src/simulation/dialysis.py
==========================
Dialysis-bag artefact: what the kinetic model describes when release is measured
outside a dialysis membrane (as in Gurkan Polat & Demirel Topel 2019, 12 kDa MWCO).

Drug released by the carrier, q(t), must cross the membrane before it is measured.
With first-order membrane transport (rate k_m = ln2 / t_half) and sink conditions,

    Q_obs(t) = integral_0^t q'(s) * (1 - exp(-k_m (t - s))) ds .

t_half = 0 means no membrane (Q_obs = q). A "free drug" control (all drug in the bag
at t = 0) gives Q_obs = Q0 (1 - exp(-k_m t)), i.e. exactly the first-order model:
a first-order winner can describe the membrane rather than the carrier.
Sink conditions are an approximation (inner 2 mL vs outer 50 mL: 96 % can leave).
"""
from __future__ import annotations

import numpy as np

from src.simulation.model_recovery import TMAX

_GRID = np.linspace(0.0, TMAX, 14401)          # 0.01 h resolution over 0-144 h


def through_membrane(q, t, t_half: float) -> np.ndarray:
    """Observed cumulative release at times t for carrier release q(t) (vectorised callable)."""
    t = np.asarray(t, float)
    if t_half <= 0:
        return np.asarray(q(t), float)
    km = np.log(2.0) / t_half
    with np.errstate(all="ignore"):
        qg = np.nan_to_num(np.asarray(q(_GRID), float))
    dq = np.diff(qg)
    s = 0.5 * (_GRID[1:] + _GRID[:-1])
    lag = t[:, None] - s[None, :]
    kern = np.where(lag > 0, 1.0 - np.exp(-km * np.clip(lag, 0, None)), 0.0)
    return kern @ dq


def dialysed_scenarios(base, t_halves):
    """Wrap each carrier scenario in a membrane with every half-time in t_halves."""
    out = []
    for th in t_halves:
        for sc in base:
            f = sc["func"]
            out.append(dict(sc, name=f"{sc['name']}|t1/2={th:g}h", membrane_t_half=th,
                            func=lambda t, p, f=f, th=th: through_membrane(lambda x: f(x, p), t, th)))
    return out


def free_drug(t, q0: float, t_half: float) -> np.ndarray:
    """Membrane-only control: all drug free in the bag at t = 0."""
    return q0 * (1.0 - np.exp(-np.log(2.0) / t_half * np.asarray(t, float)))
