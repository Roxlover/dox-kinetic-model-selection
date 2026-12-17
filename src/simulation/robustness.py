"""
src/simulation/robustness.py
============================
Robustness checks for the model-recovery simulation.

1. Selection criterion: AICc vs BIC vs R2 vs adjusted R2 on the SAME fits
   (adjusted R2 as in DDSolver: 1 - (n-1)/(n-p) * (1-R2), p = fitted parameters).
2. Noise model: besides i.i.d. Gaussian noise (sigma = NSR * Q(t_max)),
   * proportional : sigma_i = NSR * Q(t_i)  (constant CV, floor 0.1*sigma)
   * ar1          : AR(1) errors over the sampling index, rho = 0.7, marginal sd sigma
                    (drifting baseline / carried-over error in cumulative release).
3. Plateau fraction: plateau models generated so that the curve reaches a chosen
   fraction f = Q(t_max)/Q_inf of its plateau (Q_inf = 90 %). Low f mimics our case
   (3-12 % released over 144 h), where Q_inf is not identifiable.
"""
from __future__ import annotations

import numpy as np

from src.features.kinetics_v2 import MODEL_ORDER, _bl_inverse, aicc_gaussian, akaike_weights
from src.simulation.fastfit import N_PARAMS, fit_rss
from src.simulation.model_recovery import TMAX

CRITERIA = ("AICc", "BIC", "R2", "R2adj")
NOISE_KINDS = ("iid", "proportional", "ar1")
PLATEAU_MODELS = ("First-order", "Hixson-Crowell", "Baker-Lonsdale", "Weibull", "Gompertz")


# ---- noise ------------------------------------------------------------------
def make_noise(kind: str, clean: np.ndarray, sigma: float, rng, rho: float = 0.7) -> np.ndarray:
    n = clean.size
    if kind == "iid":
        return rng.normal(0.0, sigma, n)
    if kind == "proportional":
        q_end = max(abs(float(clean[-1])), 1e-12)
        sd = np.maximum(sigma * np.abs(clean) / q_end, 0.1 * sigma)
        return rng.normal(0.0, 1.0, n) * sd
    if kind == "ar1":
        e = np.empty(n)
        e[0] = rng.normal(0.0, sigma)
        s = sigma * np.sqrt(1.0 - rho * rho)
        for i in range(1, n):
            e[i] = rho * e[i - 1] + rng.normal(0.0, s)
        return e
    raise KeyError(kind)


# ---- criteria ---------------------------------------------------------------
def score_all(t, y, models=MODEL_ORDER):
    """Fit every model once; return names, rss and number of fitted parameters."""
    names, rss, p = [], [], []
    for m in models:
        r = fit_rss(m, t, y)
        if np.isfinite(r):
            names.append(m); rss.append(r); p.append(N_PARAMS[m])
    return names, np.array(rss), np.array(p)


def criterion_values(rss, p, n, y):
    """Lower-is-better value of every criterion (R2 and R2adj are negated)."""
    k = p + 1                                             # + residual variance
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / sst
    with np.errstate(divide="ignore", invalid="ignore"):
        r2adj = np.where(n - p > 0, 1.0 - (n - 1) / (n - p) * (1.0 - r2), -np.inf)
    aicc = np.array([aicc_gaussian(r, n, int(kk)) for r, kk in zip(rss, k)])
    bic = n * np.log(np.maximum(rss, 1e-300) / n) + k * np.log(n)
    return {"AICc": aicc, "BIC": bic, "R2": -r2, "R2adj": -r2adj}


def simulate(sc, t, nsr, noise, R, rng, extra=None):
    """R noisy replicates of scenario sc on grid t; one row per replicate."""
    clean = sc["func"](t, sc["params"])
    q_final = float(sc["func"](np.array([TMAX]), sc["params"])[0])
    sigma = nsr * q_final
    rows = []
    for r in range(R):
        y = clean + make_noise(noise, clean, sigma, rng)
        names, rss, p = score_all(t, y)
        vals = criterion_values(rss, p, t.size, y)
        row = dict(scenario=sc["name"], true_model=sc["true_model"], n_points=t.size,
                   nsr=nsr, noise=noise, rep=r, **(extra or {}))
        for c in CRITERIA:
            v = np.where(np.isfinite(vals[c]), vals[c], np.inf)
            row[f"sel_{c}"] = names[int(np.argmin(v))]
        a = vals["AICc"]; w = akaike_weights(a); d = a - np.nanmin(a)
        ti = names.index(sc["true_model"]) if sc["true_model"] in names else None
        row.update(w_top=float(np.nanmax(w)),
                   w_truth=float(w[ti]) if ti is not None else 0.0,
                   n_supported=int(np.sum(d <= 2.0)),
                   truth_supported=bool(ti is not None and d[ti] <= 2.0))
        rows.append(row)
    return rows


# ---- plateau-fraction scenarios ----------------------------------------------
def _rate_for_fraction(model: str, f: float, shape: float):
    """Shape vector th such that g(1; th) = f for the generic curve family."""
    if model == "First-order":    return [-np.log(1.0 - f)]
    if model == "Hixson-Crowell": return [1.0 - (1.0 - f) ** (1.0 / 3.0)]
    if model == "Baker-Lonsdale": return [1.5 * (1.0 - (1.0 - f) ** (2.0 / 3.0)) - f]
    if model == "Weibull":        return [(-np.log(1.0 - f)) ** (-1.0 / shape), shape]
    if model == "Gompertz":       return [-np.log(f), shape]
    raise KeyError(model)


def _plateau_curve(model, th, qinf):
    def g(tn):
        if model == "First-order":    return 1 - np.exp(-th[0] * tn)
        if model == "Hixson-Crowell": return 1 - np.clip(1 - th[0] * tn, 0, 1) ** 3
        if model == "Baker-Lonsdale": return _bl_inverse(th[0] * tn)
        if model == "Weibull":        return 1 - np.exp(-np.power(tn / th[0], th[1]))
        if model == "Gompertz":
            with np.errstate(divide="ignore"):
                return np.exp(-th[0] * np.power(tn, -th[1]))
    return lambda t: qinf * g(np.asarray(t, float) / TMAX)


def build_plateau_scenarios(fractions=(0.1, 0.25, 0.5, 0.75, 0.95), per_model=4, seed=7, qinf=90.0):
    rng = np.random.default_rng(seed)
    scen = []
    for m in PLATEAU_MODELS:
        for f in fractions:
            for i in range(per_model):
                shape = (np.exp(rng.uniform(np.log(0.5), np.log(2.0))) if m == "Weibull"
                         else rng.uniform(0.3, 1.5) if m == "Gompertz" else 0.0)
                th = _rate_for_fraction(m, f, shape); fn = _plateau_curve(m, th, qinf)
                scen.append(dict(name=f"{m}|f{f:.2f}|{i+1}", true_model=m, plateau_fraction=f,
                                 params=[], theta=list(map(float, th)), func=lambda t, p, fn=fn: fn(t)))
    return scen
