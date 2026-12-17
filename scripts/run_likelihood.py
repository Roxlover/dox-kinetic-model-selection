"""Does fitting with the error model that generated the data restore selection?
    python scripts/run_likelihood.py [--R 60]

Generic scenarios, actual 10-point design, NSR 3, 5 and 10 %. For each noisy replicate the nine models are
ranked twice by AICc: once after ordinary least squares (as in the main analysis) and once after a fit that
matches the error structure:
  * proportional errors -> weighted least squares, weights 1/max(|y_i|, 0.1*max|y|) taken from the data;
  * AR(1) errors (rho = 0.7) -> generalised least squares with the Prais-Winsten transform and the true rho
    (an optimistic, oracle version of a correlated-error likelihood).
The log-determinant of the transform is the same for every model, so AICc can be compared within a method.
Output: reports/tables/likelihood_comparison.csv (+ _raw)."""
import argparse, os, sys, zlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import MODEL_ORDER, aicc_gaussian
from src.simulation.fastfit import N_PARAMS, fit_rss
from src.simulation.model_recovery import T_ACTUAL, TMAX, build_generic_scenarios
from src.simulation.robustness import make_noise
TAB = ROOT / "reports/tables"; RHO = 0.7
_SCEN = None

def scen():
    global _SCEN
    _SCEN = _SCEN or build_generic_scenarios(seed=11, per_model=4); return _SCEN

def transform(kind, y):
    n = y.size
    if kind == "proportional":
        return np.diag(1.0 / np.maximum(np.abs(y), 0.1 * np.max(np.abs(y))))
    T = np.eye(n); T[0, 0] = np.sqrt(1 - RHO ** 2)
    for i in range(1, n): T[i, i - 1] = -RHO
    return T

def select(t, y, T=None):
    names, a = [], []
    for m in MODEL_ORDER:
        r = fit_rss(m, t, y, T)
        if np.isfinite(r): names.append(m); a.append(aicc_gaussian(r, t.size, N_PARAMS[m] + 1))
    return names[int(np.nanargmin(a))]

def work(job):
    i, nsr, kind, r, seed = job; sc = scen()[i]
    rng = np.random.default_rng([seed, i, r, int(nsr * 1000), zlib.crc32(kind.encode())])
    clean = sc["func"](T_ACTUAL, sc["params"]); sigma = nsr * float(sc["func"](np.array([TMAX]), sc["params"])[0])
    y = clean + make_noise(kind, clean, sigma, rng, rho=RHO)
    return dict(true_model=sc["true_model"], nsr=nsr, noise=kind, rep=r,
                sel_ols=select(T_ACTUAL, y), sel_matched=select(T_ACTUAL, y, transform(kind, y)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--R", type=int, default=60); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    jobs = [(i, nsr, k, r, a.seed) for i in range(len(scen())) for nsr in (0.03, 0.05, 0.10)
            for k in ("proportional", "ar1") for r in range(a.R)]
    with Pool(min(8, os.cpu_count() or 1)) as p: rows = p.map(work, jobs, chunksize=20)
    D = pd.DataFrame(rows); D.to_csv(TAB / "likelihood_comparison_raw.csv", index=False)
    D["ols"] = D.sel_ols == D.true_model; D["matched"] = D.sel_matched == D.true_model
    S = D.groupby(["noise", "nsr"])[["ols", "matched"]].mean().round(3); S.to_csv(TAB / "likelihood_comparison.csv")
    print(len(D), "simulations\n", S)
