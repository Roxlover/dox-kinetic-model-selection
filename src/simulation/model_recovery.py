"""
src/simulation/model_recovery.py
================================
Model-recovery (identifiability) simulation for drug-release kinetic models.

Question answered
-----------------
"If the truth is model M, with release data like ours (same time range, same
noise level), how often does AICc model selection pick M - and what does it
confuse M with?"

Procedure (per scenario / noise level / sampling design / replicate)
1. take a TRUE model M with parameters fitted to one of OUR measured curves
   (pH 3.6 or pH 5.5), so curve shapes are realistic for this system;
2. evaluate it at the sampling design's time points;
3. add Gaussian noise  sigma = NSR * Q(t_max)   (NSR = noise-to-signal ratio);
4. fit all 9 models, rank by AICc, record the winner, the Akaike weight of the
   truth and the number of models within dAICc <= 2 ("supported set").

Everything is seeded; a cell is reproducible from (seed, cell_id).
"""
from __future__ import annotations

import csv
import itertools
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.features.kinetics_v2 import MODEL_ORDER, _build_specs, fit_curve
from src.simulation.fastfit import rank_models

T_ACTUAL = np.array([2, 4, 6, 8, 24, 48, 72, 96, 120, 144], float)   # hours (Gurkan Polat & Demirel Topel 2019, Sec. 2.2.4)

DESIGNS: Dict[str, np.ndarray] = {
    "actual10":   T_ACTUAL,
    "uniform10":  np.linspace(14.4, 144.0, 10),
    "log10":      np.geomspace(2.0, 144.0, 10),
    "sparse6":    np.array([6, 24, 48, 72, 96, 144], float),
    "actual+3early": np.sort(np.concatenate([T_ACTUAL, [1, 3, 5]])),
    "actual+3mid":   np.sort(np.concatenate([T_ACTUAL, [12, 36, 60]])),
    "uniform20":  np.linspace(7.2, 144.0, 20),
}
NSR_LEVELS = [0.03, 0.05, 0.10, 0.30]     # ~ our pH 3.6, pH 5.5, pH 7.4 (no outlier), pH 7.4 (raw)


def build_scenarios(time_h: Dict[float, np.ndarray], release: Dict[float, np.ndarray],
                    ph_list=(3.6, 5.5)):
    """True-model scenarios: every model with parameters fitted to our measured curves.

    ``time_h`` and ``release`` are dicts keyed by pH, so every curve is fitted on its OWN time
    vector. A single shared time array is rejected: in the primary data set the pH groups have
    different sampling times (pH 3.6 without 96 h, pH 5.5 without 144 h), and pairing one pH's
    times with another pH's values would mis-assign observations without any error."""
    if not isinstance(time_h, dict):
        raise TypeError("time_h must be a dict {pH: time vector}; a shared time array is not allowed")
    specs = _build_specs()
    scen = []
    for ph in ph_list:
        t, q = np.asarray(time_h[ph], float), np.asarray(release[ph], float)
        if t.shape != q.shape:
            raise ValueError(f"pH {ph}: {t.size} times but {q.size} release values")
        table, fits = fit_curve(t, q)
        for m in MODEL_ORDER:
            if m not in fits:
                continue
            p = list(fits[m].params.values())
            f = specs[m].func
            scen.append(dict(name=f"{m}|pH{ph}", true_model=m, shape_from=ph, params=p, func=f))
    return scen


def curves_by_ph(df, ph_list=(3.6, 5.5, 7.4)):
    """Split a long release table into per-pH (time, release) dicts, each with its own times."""
    times, rel = {}, {}
    for ph in ph_list:
        g = df[df.pH == ph]
        times[ph], rel[ph] = g.time_h.to_numpy(float), g.release_pct.to_numpy(float)
    return times, rel


def scenarios_from_frame(df, ph_list=(3.6, 5.5)):
    """Dox-derived scenarios from a long release table (per-pH time vectors)."""
    times, rel = curves_by_ph(df, ph_list)
    return build_scenarios(times, rel, ph_list=ph_list)


def run_cell(sc, design: str, nsr: float, R: int, seed: int, cell_id: int):
    t = DESIGNS[design]
    clean = sc["func"](t, sc["params"])
    q_final = float(sc["func"](np.array([T_ACTUAL.max()]), sc["params"])[0])
    sigma = nsr * q_final
    rng = np.random.default_rng([seed, cell_id])
    rows = []
    for r in range(R):
        y = clean + rng.normal(0.0, sigma, size=t.size)
        names, aicc, w = rank_models(t, y)
        j = int(np.argmin(aicc))
        d = aicc - aicc[j]
        truth_idx = names.index(sc["true_model"]) if sc["true_model"] in names else None
        rows.append(dict(
            scenario=sc["name"], true_model=sc["true_model"], shape_from=sc["shape_from"],
            design=design, n_points=t.size, nsr=nsr, rep=r,
            selected=names[j],
            w_truth=float(w[truth_idx]) if truth_idx is not None else 0.0,
            w_top=float(w[j]),
            d_truth=float(d[truth_idx]) if truth_idx is not None else np.nan,
            n_supported=int(np.sum(d <= 2.0)),
            truth_supported=bool(truth_idx is not None and d[truth_idx] <= 2.0),
        ))
    return rows


def run_all(time_h, release, out_csv: Path, R=80, seed=2026, designs=None, nsrs=None,
            log=print, scenarios=None):
    designs = designs or list(DESIGNS)
    nsrs = nsrs or NSR_LEVELS
    scen = scenarios if scenarios is not None else build_scenarios(time_h, release)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists():                    # resume support
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                done.add((r["scenario"], r["design"], float(r["nsr"])))
    fields = ["scenario", "true_model", "shape_from", "design", "n_points", "nsr", "rep",
              "selected", "w_truth", "w_top", "d_truth", "n_supported", "truth_supported"]
    new_file = not out_csv.exists()
    cells = list(itertools.product(range(len(scen)), designs, nsrs))
    t0 = time.time()
    with open(out_csv, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            wr.writeheader()
        for k, (si, d, n) in enumerate(cells):
            sc = scen[si]
            if (sc["name"], d, n) in done:
                continue
            rows = run_cell(sc, d, n, R, seed, k)
            wr.writerows(rows); f.flush()
            if k % 20 == 0:
                log(f"cell {k+1}/{len(cells)}  elapsed {time.time()-t0:6.0f}s")
    return out_csv


# ---------------------------------------------------------------------------
# Second scenario family: GENERIC curves with distinct shapes
# ---------------------------------------------------------------------------
from src.simulation.fastfit import fit_rss  # noqa: E402

TMAX = float(T_ACTUAL.max())


def _generic_curve(model: str, th: np.ndarray, qfinal: float = 10.0):
    """Return func(t_hours) with Q(TMAX) = qfinal, shape given by normalised parameters th."""
    from src.features.kinetics_v2 import _bl_inverse
    def g(tn):
        if model == "Zero-order":       return tn
        if model == "Higuchi":          return np.sqrt(tn)
        if model == "First-order":      return 1 - np.exp(-th[0] * tn)
        if model == "Hixson-Crowell":   return 1 - np.clip(1 - th[0] * tn, 0, 1) ** 3
        if model == "Baker-Lonsdale":   return _bl_inverse(th[0] * tn)
        if model == "Korsmeyer-Peppas": return np.power(tn, th[0])
        if model == "Weibull":          return 1 - np.exp(-np.power(tn / th[0], th[1]))
        if model == "Gompertz":         return np.exp(-th[0] * np.power(tn, -th[1]))
        if model == "Peppas-Sahlin":    return np.power(tn, 0.43) + th[0] * np.power(tn, 0.86)
        raise KeyError(model)
    g1 = float(g(np.array([1.0]))[0])
    return (lambda t: qfinal / g1 * g(np.asarray(t, float) / TMAX)), g1


def build_generic_scenarios(seed=11, per_model=4):
    rng = np.random.default_rng(seed)
    draw = {
        "First-order":      lambda: [np.exp(rng.uniform(np.log(0.6), np.log(5.0)))],
        "Hixson-Crowell":   lambda: [rng.uniform(0.3, 0.95)],
        "Baker-Lonsdale":   lambda: [rng.uniform(0.03, 0.45)],
        "Korsmeyer-Peppas": lambda: [rng.uniform(0.25, 1.0)],
        "Weibull":          lambda: [np.exp(rng.uniform(np.log(0.15), np.log(1.5))), np.exp(rng.uniform(np.log(0.5), np.log(2.0)))],
        "Gompertz":         lambda: [np.exp(rng.uniform(np.log(0.2), np.log(3.0))), rng.uniform(0.3, 1.5)],
        "Peppas-Sahlin":    lambda: [rng.uniform(-0.5, 1.5)],
        "Zero-order":       lambda: [], "Higuchi": lambda: [],
    }
    scen = []
    for m in MODEL_ORDER:
        n_draw = 1 if m in ("Zero-order", "Higuchi") else per_model
        got = 0
        while got < n_draw:
            th = np.array(draw[m]())
            f, g1 = _generic_curve(m, th)
            if m in ("First-order", "Hixson-Crowell", "Baker-Lonsdale", "Weibull", "Gompertz") and not (0.3 <= g1 <= 0.995):
                continue
            scen.append(dict(name=f"{m}|generic{got+1}", true_model=m, shape_from=0.0, params=[], theta=list(map(float, th)), func=lambda t, p, f=f: f(t)))
            got += 1
    return scen


def separation(sc, t=T_ACTUAL):
    """Noise-free distance (as % of Q_final) between the truth and the closest OTHER model."""
    clean = sc["func"](t, sc["params"])
    qf = float(sc["func"](np.array([TMAX]), sc["params"])[0])
    best = np.inf; who = None
    for m in MODEL_ORDER:
        if m == sc["true_model"]:
            continue
        rss = fit_rss(m, t, clean)
        if rss < best: best, who = rss, m
    return float(np.sqrt(best / len(t)) / qf), who
