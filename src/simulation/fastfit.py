"""
src/simulation/fastfit.py
=========================
Fast fitter used ONLY inside large simulations (model recovery).

It solves the same least-squares problem as ``kinetics_v2.fit_model`` but uses
variable projection: every model has the form  Q(t) = A * g(t; theta)  with the
amplitude A (Qinf or a rate prefactor) solved in closed form for each trial
shape vector theta, so only the shape parameters are searched (dense grid +
local refinement). Peppas-Sahlin is linear in (k1, k2) for fixed m and is solved
exactly. Time is normalised by t_max internally, so results are unit-free.

Constraints are identical to kinetics_v2:
  * Q(0) = 0 for every model
  * Qinf in [0.5*max(y), 100]   (models with a plateau)
  * amplitude >= 0 for zero-order, Higuchi, Korsmeyer-Peppas
tests/test_fastfit.py checks that the RSS agrees with the reference fitter.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from src.features.kinetics_v2 import (_bl_inverse, aicc_gaussian, akaike_weights,
                                      MODEL_ORDER)

# number of fitted parameters (amplitude + shape) per model
N_PARAMS = {"Zero-order": 1, "First-order": 2, "Hixson-Crowell": 2, "Higuchi": 1,
            "Korsmeyer-Peppas": 2, "Weibull": 3, "Baker-Lonsdale": 2,
            "Gompertz": 3, "Peppas-Sahlin": 2}

_PS_M = 0.43


# ---- basis functions g(tn; theta); tn = t / t_max in (0, 1] -----------------
def _g_fo(tn, th):   return 1.0 - np.exp(-th[..., 0:1] * tn)
def _g_hc(tn, th):   return 1.0 - np.clip(1.0 - th[..., 0:1] * tn, 0.0, 1.0) ** 3
def _g_bl(tn, th):   return _bl_inverse(th[..., 0:1] * tn)
def _g_kp(tn, th):   return np.power(tn, th[..., 0:1])
def _g_wb(tn, th):   return 1.0 - np.exp(-np.power(tn / th[..., 0:1], th[..., 1:2]))
def _g_gp(tn, th):   return np.exp(-th[..., 0:1] * np.power(tn, -th[..., 1:2]))

_GRIDS = {
    "First-order":      (_g_fo, [np.geomspace(0.05, 300, 80)]),
    "Hixson-Crowell":   (_g_hc, [np.geomspace(0.05, 80.0, 120)]),
    "Baker-Lonsdale":   (_g_bl, [np.geomspace(1e-4, 6.0, 120)]),
    "Korsmeyer-Peppas": (_g_kp, [np.linspace(0.05, 2.0, 80)]),
    "Weibull":          (_g_wb, [np.geomspace(0.003, 3.0, 30), np.geomspace(0.1, 5.0, 16)]),
    "Gompertz":         (_g_gp, [np.geomspace(1e-3, 1e3, 30), np.geomspace(0.01, 5.0, 16)]),
}
_AMP_IS_QINF = {"First-order", "Hixson-Crowell", "Baker-Lonsdale", "Weibull", "Gompertz"}


def _amp(G, y, lo, hi):
    """Closed-form amplitude for each row of G (..., n), clipped to [lo, hi]."""
    den = np.sum(G * G, axis=-1)
    a = np.where(den > 0, np.sum(G * y, axis=-1) / np.where(den > 0, den, 1), 0.0)
    return np.clip(a, lo, hi)


def _rss_grid(name, tn, y, ymax, T=None):
    g, axes = _GRIDS[name]
    mesh = np.meshgrid(*axes, indexing="ij")
    th = np.stack([m.ravel() for m in mesh], axis=-1)            # (P, d)
    with np.errstate(all="ignore"):
        G = g(tn[None, :], th)                                   # (P, n)
        if T is not None: G = G @ T.T                            # whitened basis
    lo, hi = (0.5 * max(ymax, 1e-9), 100.0) if name in _AMP_IS_QINF else (0.0, np.inf)
    A = _amp(G, y, lo, hi)
    R = A[:, None] * G - y[None, :]
    rss = np.sum(R * R, axis=1)
    rss = np.where(np.isfinite(rss), rss, np.inf)
    return th, rss, (lo, hi), g


def _rss_point(name, th, tn, y, bounds, g, T=None):
    lo, hi = bounds
    with np.errstate(all="ignore"):
        G = g(tn[None, :], np.asarray(th, float)[None, :])
        if T is not None: G = G @ T.T
    A = _amp(G, y, lo, hi)
    r = A[0] * G[0] - y
    v = float(np.sum(r * r))
    return v if np.isfinite(v) else np.inf


def fit_rss(name: str, t, y, T=None) -> float:
    """Minimum residual sum of squares of one model for one curve.

    T (n x n, optional) is a whitening transform: the residuals r are replaced by T r, which gives
    weighted least squares for a diagonal T and generalised least squares for an AR(1) transform.
    Q_inf bounds use the untransformed data."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    tn = t / t.max()
    ymax = float(y.max())
    W = (lambda v: v) if T is None else (lambda v: T @ v)
    yw = W(y)
    if name in ("Zero-order", "Higuchi"):
        x = W(tn if name == "Zero-order" else np.sqrt(tn))
        a = max(float(x @ yw) / float(x @ x), 0.0)
        return float(np.sum((a * x - yw) ** 2))
    if name == "Peppas-Sahlin":
        X = np.stack([np.power(tn, _PS_M), np.power(tn, 2 * _PS_M)], axis=1)
        if T is not None: X = T @ X
        coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
        r = X @ coef - yw
        return float(r @ r)
    y = yw
    th, rss, bounds, g = _rss_grid(name, tn, y, ymax, T)
    j = int(np.argmin(rss))
    best = float(rss[j])
    th0 = th[j]
    if np.isinf(best):
        return np.inf
    axes = _GRIDS[name][1]
    if len(axes) == 1:
        ax = axes[0]
        i = int(np.argmin(np.abs(ax - th0[0])))
        a, b = ax[max(i - 1, 0)], ax[min(i + 1, len(ax) - 1)]
        res = minimize_scalar(lambda v: _rss_point(name, [v], tn, y, bounds, g, T),
                              bounds=(a, b), method="bounded", options={"xatol": 1e-6})
        return min(best, float(res.fun))
    res = minimize(lambda p: _rss_point(name, np.abs(p), tn, y, bounds, g, T), th0,
                   method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 300})
    return min(best, float(res.fun))


def rank_models(t, y, models=MODEL_ORDER):
    """AICc ranking for one curve (t > 0 only). Returns (names, aicc, weights)."""
    n = len(t)
    aicc, names = [], []
    for m in models:
        rss = fit_rss(m, t, y)
        if not np.isfinite(rss):
            continue
        k = N_PARAMS[m] + 1
        a = aicc_gaussian(rss, n, k)
        if np.isfinite(a):
            names.append(m); aicc.append(a)
    aicc = np.array(aicc)
    return names, aicc, akaike_weights(aicc)
