"""
src/simulation/design.py
========================
"Simulate before you sample": expected reliability of AICc model selection for a
PLANNED release experiment, before any data exist.

    from src.simulation.design import compare_designs
    compare_designs({"planned": [1, 2, 4, 8, 24, 48, 96, 168],
                     "denser":  [0.5, 1, 2, 3, 4, 6, 8, 12, 24, 48, 72, 96, 120, 168]},
                    nsr=0.05)

Times may be in any unit (selection is invariant to the time unit); each design is
rescaled so its last sample sits at the end of the scenario curves. Scenario curves:
* default : the generic distinct-shape family (all nine models), Q(t_last) = 10 %;
* plateau_fraction=f : plateau models that reach the fraction f of their plateau by the
  last sample (use a low f when little drug is expected to be released).
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from src.simulation.model_recovery import TMAX, build_generic_scenarios
from src.simulation.robustness import build_plateau_scenarios, simulate


def expected_recovery(times: Sequence[float], nsr: float = 0.05, noise: str = "iid",
                      plateau_fraction: float | None = None, R: int = 40, seed: int = 2026) -> pd.DataFrame:
    """Per true model: how often AICc picks it, how often it is in the DeltaAICc<=2 set."""
    t = np.sort(np.asarray([x for x in times if x > 0], float))
    if t.size < 4:
        raise ValueError("need at least 4 sampling times > 0")
    t = t / t.max() * TMAX
    scen = (build_plateau_scenarios(fractions=(plateau_fraction,)) if plateau_fraction is not None
            else build_generic_scenarios(seed=11, per_model=4))
    rng = np.random.default_rng(seed)
    rows = [r for sc in scen for r in simulate(sc, t, nsr, noise, R, rng)]
    d = pd.DataFrame(rows)
    d["correct"] = d.sel_AICc == d.true_model
    g = d.groupby("true_model")
    out = pd.DataFrame({"recovery": g.correct.mean(), "truth_in_supported": g.truth_supported.mean(),
                        "mean_supported": g.n_supported.mean()})
    out.loc["ALL"] = [d.correct.mean(), d.truth_supported.mean(), d.n_supported.mean()]
    out.attrs.update(n_points=int(t.size), nsr=nsr, noise=noise, plateau_fraction=plateau_fraction)
    return out


def compare_designs(designs: Dict[str, Sequence[float]], **kw) -> pd.DataFrame:
    """One row per design: overall recovery, coverage of the supported set, its mean size."""
    rows = {}
    for name, times in designs.items():
        r = expected_recovery(times, **kw)
        rows[name] = dict(n_points=r.attrs["n_points"], **r.loc["ALL"].to_dict())
    return pd.DataFrame(rows).T
