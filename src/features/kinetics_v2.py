"""
src/features/kinetics_v2.py
===========================
Nonlinear least-squares fitting and information-criterion based comparison of
nine classical drug-release kinetic models.

Design decisions (all intentional, all documented in the manuscript Methods):

* Fitting is done directly in the original cumulative-release space Q (% of
  loaded drug) with bounded nonlinear least squares. No linearising transform
  is used for estimation, so there is no transformation bias.
* Time is in HOURS, exactly as sampled (Gurkan Polat & Demirel Topel 2019,
  Sec. 2.2.4). Rate constants therefore carry h^-1 (or h^-n) units.
* Every model is constrained to Q(0) = 0 (no drug is released before the
  experiment starts). The t = 0 row is a defined zero, not a measurement, so
  it is excluded from fitting and from N.
* Q_inf (plateau) is a free parameter wherever a model contains one, bounded
  to [0.5 * max(Q_obs), 100] (percent of loaded drug). It is counted in k.
  The old pipeline fixed Q_inf to the observed maximum, an uncounted
  parameter that made the comparison circular.
* Negative / near-zero measured values are kept as measured. Nothing is
  clipped, and predictions are not clipped either.
* Model comparison uses AICc (small-sample corrected AIC), Delta-AICc and
  Akaike weights. k counts the fitted parameters plus one for the residual
  variance.
* Peppas-Sahlin uses a fixed diffusional exponent m (default 0.43, spherical
  particles, Ritger & Peppas 1987), leaving k1 and k2 free.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

# ─── Baker-Lonsdale: implicit model, solved by numerical inversion ───────────
_BL_GRID_F = np.linspace(0.0, 1.0, 20001)
_BL_GRID_G = 1.5 * (1.0 - (1.0 - _BL_GRID_F) ** (2.0 / 3.0)) - _BL_GRID_F
_BL_GMAX = float(_BL_GRID_G[-1])  # = 0.5


def _bl_inverse(g: np.ndarray) -> np.ndarray:
    """F such that 1.5[1-(1-F)^(2/3)] - F = g, for g in [0, 0.5]."""
    g = np.clip(g, 0.0, _BL_GMAX)
    return np.interp(g, _BL_GRID_G, _BL_GRID_F)


# ─── Model definitions: Q(t; params), every model satisfies Q(0)=0 ───────────
def _zero_order(t, p):          # k0
    return p[0] * t

def _first_order(t, p):         # Qinf, k1
    return p[0] * (1.0 - np.exp(-p[1] * t))

def _higuchi(t, p):             # kH
    return p[0] * np.sqrt(t)

def _hixson_crowell(t, p):      # Qinf, kHC
    x = np.clip(1.0 - p[1] * t, 0.0, 1.0)
    return p[0] * (1.0 - x ** 3)

def _baker_lonsdale(t, p):      # Qinf, kBL
    return p[0] * _bl_inverse(p[1] * t)

def _korsmeyer_peppas(t, p):    # k, n
    return p[0] * np.power(t, p[1])

def _weibull(t, p):             # Qinf, tau, beta
    return p[0] * (1.0 - np.exp(-np.power(t / p[1], p[2])))

def _gompertz(t, p):            # Qinf, a, b   Q = Qinf*exp(-a * t^-b)
    return p[0] * np.exp(-p[1] * np.power(t, -p[2]))

def _make_peppas_sahlin(m: float):
    def f(t, p):                # k1, k2
        return p[0] * np.power(t, m) + p[1] * np.power(t, 2.0 * m)
    return f


@dataclass
class ModelSpec:
    name: str
    func: Callable
    param_names: List[str]
    uses_qinf: bool
    # Given (t, Q) returns list of initial guesses
    starts: Callable
    # Given Qmax returns (lower, upper)
    bounds: Callable


def _build_specs(ps_m: float = 0.43) -> Dict[str, ModelSpec]:
    qb = lambda qm: (0.5 * max(qm, 1e-6), 100.0)

    def zo_starts(t, q):
        return [[max(q[-1] / t[-1], 1e-6)]]
    def hg_starts(t, q):
        return [[max(q[-1] / np.sqrt(t[-1]), 1e-6)]]
    def fo_starts(t, q):
        qm = max(q.max(), 1e-3)
        return [[qm * 1.1, k] for k in (1 / t.max(), 5 / t.max(), 20 / t.max())]
    def hc_starts(t, q):
        qm = max(q.max(), 1e-3)
        return [[qm * 1.5, k / t.max()] for k in (0.3, 0.6, 0.9)]
    def bl_starts(t, q):
        qm = max(q.max(), 1e-3)
        return [[qm * 1.2, k / t.max()] for k in (0.05, 0.2, 0.45)]
    def kp_starts(t, q):
        qm = max(q.max(), 1e-3)
        return [[qm / t.max() ** n, n] for n in (0.3, 0.5, 0.8)]
    def wb_starts(t, q):
        qm = max(q.max(), 1e-3)
        return [[qm * 1.1, tau, b] for tau in (t.max() / 10, t.max() / 3)
                for b in (0.5, 1.0)]
    def gp_starts(t, q):
        qm = max(q.max(), 1e-3)
        return [[qm * 1.5, a, b] for a in (1.0, 10.0) for b in (0.3, 1.0)]
    def ps_starts(t, q):
        return [[q[-1] / t[-1] ** ps_m, 0.0], [q.max() / t.max() ** ps_m * 2, -0.1]]

    return {
        "Zero-order":       ModelSpec("Zero-order", _zero_order, ["k0"], False, zo_starts,
                                      lambda qm: ([0.0], [np.inf])),
        "First-order":      ModelSpec("First-order", _first_order, ["Qinf", "k1"], True, fo_starts,
                                      lambda qm: ([qb(qm)[0], 0.0], [qb(qm)[1], np.inf])),
        "Higuchi":          ModelSpec("Higuchi", _higuchi, ["kH"], False, hg_starts,
                                      lambda qm: ([0.0], [np.inf])),
        "Hixson-Crowell":   ModelSpec("Hixson-Crowell", _hixson_crowell, ["Qinf", "kHC"], True, hc_starts,
                                      lambda qm: ([qb(qm)[0], 0.0], [qb(qm)[1], np.inf])),
        "Baker-Lonsdale":   ModelSpec("Baker-Lonsdale", _baker_lonsdale, ["Qinf", "kBL"], True, bl_starts,
                                      lambda qm: ([qb(qm)[0], 0.0], [qb(qm)[1], np.inf])),
        "Korsmeyer-Peppas": ModelSpec("Korsmeyer-Peppas", _korsmeyer_peppas, ["k", "n"], False, kp_starts,
                                      lambda qm: ([0.0, 0.05], [np.inf, 2.0])),
        "Weibull":          ModelSpec("Weibull", _weibull, ["Qinf", "tau", "beta"], True, wb_starts,
                                      lambda qm: ([qb(qm)[0], 1e-3, 0.1], [qb(qm)[1], np.inf, 5.0])),
        "Gompertz":         ModelSpec("Gompertz", _gompertz, ["Qinf", "a", "b"], True, gp_starts,
                                      lambda qm: ([qb(qm)[0], 1e-6, 0.01], [qb(qm)[1], 1e4, 5.0])),
        "Peppas-Sahlin":    ModelSpec("Peppas-Sahlin", _make_peppas_sahlin(ps_m), ["k1", "k2"], False, ps_starts,
                                      lambda qm: ([-np.inf, -np.inf], [np.inf, np.inf])),
    }


MODEL_ORDER = ["Zero-order", "First-order", "Hixson-Crowell", "Higuchi",
               "Korsmeyer-Peppas", "Weibull", "Baker-Lonsdale", "Gompertz",
               "Peppas-Sahlin"]


# ─── Information criteria ────────────────────────────────────────────────────
def aic_gaussian(rss: float, n: int, k: int) -> float:
    """AIC for least-squares with Gaussian errors. k includes the variance."""
    rss = max(rss, 1e-300)
    return n * np.log(rss / n) + 2 * k


def aicc_gaussian(rss: float, n: int, k: int) -> float:
    if n - k - 1 <= 0:
        return np.nan
    return aic_gaussian(rss, n, k) + 2.0 * k * (k + 1) / (n - k - 1)


def akaike_weights(aicc: Sequence[float]) -> np.ndarray:
    a = np.asarray(aicc, dtype=float)
    d = a - np.nanmin(a)
    w = np.where(np.isnan(d), 0.0, np.exp(-0.5 * d))
    return w / w.sum()


# ─── Fitting ─────────────────────────────────────────────────────────────────
@dataclass
class FitResult:
    model: str
    params: Dict[str, float]
    se: Dict[str, float]
    n: int
    k_params: int
    rss: float
    rmse: float
    r2: float
    aic: float
    aicc: float
    converged: bool
    q_pred: np.ndarray = field(repr=False, default=None)


def fit_model(spec: ModelSpec, t: np.ndarray, q: np.ndarray) -> Optional[FitResult]:
    """Bounded nonlinear least squares with multi-start. t, q exclude t=0."""
    qmax = float(np.max(q))
    lo, hi = spec.bounds(qmax)
    best = None
    for p0 in spec.starts(t, q):
        p0 = np.clip(p0, np.array(lo) + 1e-9, np.where(np.isinf(hi), 1e12, hi) - 1e-9)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = least_squares(lambda p: spec.func(t, p) - q, p0, bounds=(lo, hi),
                                    x_scale="jac", max_nfev=5000)
        except Exception:
            continue
        if not np.all(np.isfinite(res.fun)):
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        return None
    n = len(t)
    p = best.x
    kp = len(p)
    k = kp + 1
    rss = float(np.sum(best.fun ** 2))
    pred = spec.func(t, p)
    tss = float(np.sum((q - q.mean()) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else np.nan
    # parameter standard errors from the Jacobian
    se = {nm: np.nan for nm in spec.param_names}
    if n > kp:
        try:
            s2 = rss / (n - kp)
            cov = np.linalg.inv(best.jac.T @ best.jac) * s2
            for nm, v in zip(spec.param_names, np.sqrt(np.diag(cov))):
                se[nm] = float(v)
        except np.linalg.LinAlgError:
            pass
    return FitResult(
        model=spec.name,
        params=dict(zip(spec.param_names, map(float, p))),
        se=se, n=n, k_params=kp, rss=rss, rmse=float(np.sqrt(rss / n)), r2=float(r2),
        aic=float(aic_gaussian(rss, n, k)), aicc=float(aicc_gaussian(rss, n, k)),
        converged=bool(best.success), q_pred=pred,
    )


def _clean_curve(time: np.ndarray, q: np.ndarray):
    """Drop the defined t=0 zero. Keep every measured value as measured."""
    time = np.asarray(time, dtype=float)
    q = np.asarray(q, dtype=float)
    m = time > 0
    return time[m], q[m]


def fit_curve(time, q, ps_m: float = 0.43, models: Sequence[str] = MODEL_ORDER):
    """Fit all models to one curve. Returns (table DataFrame, dict of FitResult)."""
    t, y = _clean_curve(time, q)
    specs = _build_specs(ps_m)
    fits: Dict[str, FitResult] = {}
    for nm in models:
        r = fit_model(specs[nm], t, y)
        if r is not None:
            fits[nm] = r
    names = [n for n in models if n in fits]
    aicc = np.array([fits[n].aicc for n in names])
    w = akaike_weights(aicc)
    d = aicc - np.nanmin(aicc)
    rows = []
    for n_, wi, di in zip(names, w, d):
        f = fits[n_]
        rows.append({
            "model": n_, "n": f.n, "k_params": f.k_params,
            "R2": f.r2, "RMSE": f.rmse, "AIC": f.aic, "AICc": f.aicc,
            "dAICc": di, "weight": wi, "converged": f.converged,
            "qinf_extrapolated": bool("Qinf" in f.params and f.params["Qinf"] > 2.0 * float(np.max(y))),
            **{f"p_{k}": v for k, v in f.params.items()},
        })
    table = pd.DataFrame(rows).sort_values("AICc").reset_index(drop=True)
    return table, fits


# ─── Bootstrap: parameter intervals and selection stability ──────────────────
def bootstrap_curve(time, q, best_model: str, B: int = 300, seed: int = 0,
                    ps_m: float = 0.43, models: Sequence[str] = MODEL_ORDER):
    """Residual bootstrap around the AICc-best model.

    Returns (param_ci DataFrame, selection_frequency Series).
    For each replicate: y* = yhat_best + resampled residuals; refit ALL models;
    record the winner by AICc and the best-model parameters.
    """
    t, y = _clean_curve(time, q)
    table, fits = fit_curve(time, q, ps_m, models)
    best = fits[best_model]
    resid = y - best.q_pred
    # inflate for lost degrees of freedom (standard residual-bootstrap correction)
    resid = resid * np.sqrt(len(y) / max(len(y) - best.k_params, 1))
    rng = np.random.default_rng(seed)
    specs = _build_specs(ps_m)
    wins = {m: 0 for m in models}
    plist = []
    valid = 0
    for _ in range(B):
        ystar = best.q_pred + rng.choice(resid, size=len(y), replace=True)
        cand = {}
        for m in models:
            r = fit_model(specs[m], t, ystar)
            if r is not None and np.isfinite(r.aicc):
                cand[m] = r
        if not cand:
            continue
        valid += 1
        win = min(cand, key=lambda m: cand[m].aicc)
        wins[win] += 1
        if best_model in cand:
            plist.append(cand[best_model].params)
    freq = pd.Series(wins, dtype=float) / max(valid, 1)
    ci = pd.DataFrame(plist).quantile([0.025, 0.5, 0.975]).T
    ci.columns = ["ci_low", "median", "ci_high"]
    return ci, freq.sort_values(ascending=False)


# ─── Data loading: no clipping, no fillna(0) ─────────────────────────────────
DOX_DATA_MISSING = (
    "Doxorubicin release data not found: {path}\n"
    "The derived Dox case-study data (data/interim/release_long_primary.csv and release_long_all.csv) are not\n"
    "distributed with this repository, because permission to redistribute them has not been obtained from the\n"
    "authors of the original study (see data/README.md). Scripts that read these files need them to be placed in\n"
    "data/interim/; the benchmark analyses and the simulations that do not use the Dox data run without them.")


def load_release_long(path: str | Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(DOX_DATA_MISSING.format(path=path))
    df = pd.read_csv(path)
    need = {"pH", "time_h", "release_pct"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df.sort_values(["pH", "time_h"]).reset_index(drop=True)


def analyse_dataset(df: pd.DataFrame, ps_m: float = 0.43, B: int = 0, seed: int = 0):
    """Run the full comparison per pH. Returns dict[pH] -> table (+ bootstrap)."""
    out = {}
    for ph, g in df.groupby("pH"):
        table, fits = fit_curve(g["time_h"].values, g["release_pct"].values, ps_m)
        entry = {"table": table, "fits": fits, "best": table.iloc[0]["model"]}
        if B > 0:
            ci, freq = bootstrap_curve(g["time_h"].values, g["release_pct"].values,
                                       entry["best"], B=B, seed=seed, ps_m=ps_m)
            entry["boot_ci"], entry["boot_freq"] = ci, freq
        out[float(ph)] = entry
    return out
