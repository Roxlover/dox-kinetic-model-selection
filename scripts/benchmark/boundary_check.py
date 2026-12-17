"""Boundary and domain diagnostics for the fitted models:  python scripts/benchmark/boundary_check.py

For the case-study curves and the 347 benchmark curves, every converged fit is checked for
  * a parameter at its bound (Q_inf at 0.5*max(Q) or 100 %, Korsmeyer-Peppas n at 0.05 or 2,
    Weibull beta at 0.1 or 5, Gompertz a or b at a bound);
  * Hixson-Crowell fits whose carrier is exhausted (k*t >= 1) before the last sample, after which
    the model is held at Q_inf;
  * Baker-Lonsdale fits that reach the end of the model domain (k*t >= 0.5, complete release);
  * Peppas-Sahlin fits with a negative relaxation coefficient k2 and those that decrease anywhere
    between the first and the last sample (non-monotone, physically implausible).
Output: reports/benchmark/boundary_check.csv (one row per curve and model) and a printed summary."""
import os, sys, warnings
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import fit_curve, load_release_long, MODEL_ORDER
BENCH = ROOT / "reports/benchmark"; M = 0.43
close = lambda a, b: np.isfinite(a) and abs(a - b) <= 1e-3 * max(1.0, abs(b))

def check(row, t, q):
    m, qm = row.model, float(np.max(q)); out = dict(at_bound=False, domain_end=False, ps_k2_negative=False, nonmonotone=False)
    out.update(qinf_upper=False, qinf_lower=False)
    if m in ("First-order", "Hixson-Crowell", "Baker-Lonsdale", "Weibull", "Gompertz"):
        out["qinf_lower"] = close(row.p_Qinf, 0.5 * qm); out["qinf_upper"] = close(row.p_Qinf, 100.0)
        out["at_bound"] |= out["qinf_lower"] or out["qinf_upper"]
    if m == "Korsmeyer-Peppas": out["at_bound"] |= close(row.p_n, 0.05) or close(row.p_n, 2.0)
    if m == "Weibull": out["at_bound"] |= close(row.p_beta, 0.1) or close(row.p_beta, 5.0)
    if m == "Gompertz": out["at_bound"] |= any(close(row.p_a, v) for v in (1e-6, 1e4)) or any(close(row.p_b, v) for v in (0.01, 5.0))
    if m == "Hixson-Crowell": out["domain_end"] = row.p_kHC * t.max() >= 1.0
    if m == "Baker-Lonsdale": out["domain_end"] = row.p_kBL * t.max() >= 0.5
    if m == "Peppas-Sahlin":
        k1, k2 = row.p_k1, row.p_k2; out["ps_k2_negative"] = k2 < 0
        tt = np.linspace(t.min(), t.max(), 400)
        out["nonmonotone"] = bool(np.any(k1 * M * tt ** (M - 1) + 2 * M * k2 * tt ** (2 * M - 1) < 0))
    return out

def work(a):
    (src, c), t, q = a
    tab, _ = fit_curve(t, q, M, list(MODEL_ORDER)); tab = tab[tab.converged == True]
    win = tab.sort_values("AICc").iloc[0].model
    return [dict(source=src, curve=c, model=r.model, winner=r.model == win, **check(r, t, q)) for r in tab.itertuples()]

if __name__ == "__main__":
    D = pd.read_csv(BENCH / "benchmark_long.csv"); jobs = []
    for (s, c), g in D.groupby(["source", "curve"]):
        g = g[g.time_h > 0].groupby("time_h", as_index=False).release_pct.mean().sort_values("time_h")
        if len(g) >= 6: jobs.append(((s, str(c)), g.time_h.values, g.release_pct.values))
    C = load_release_long(ROOT / "data/interim/release_long_primary.csv")
    for ph, g in C.groupby("pH"):
        g = g[g.time_h > 0]; jobs.append((("case study", f"pH {ph}"), g.time_h.values, g.release_pct.values))
    with Pool(min(8, os.cpu_count() or 1)) as p: out = [r for rows in p.map(work, jobs, chunksize=4) for r in rows]
    R = pd.DataFrame(out); R.to_csv(BENCH / "boundary_check.csv", index=False)
    flags = ["at_bound", "qinf_upper", "qinf_lower", "domain_end", "ps_k2_negative", "nonmonotone"]
    for lab, sub in (("all fits", R), ("AICc winners", R[R.winner])):
        print(f"\n{lab}: share of fits (%)")
        print((100 * sub.groupby("model")[flags].mean()).round(1).to_string())
    w = R[R.winner]; print("\nwinners with any flag (%):", round(100 * w[flags].any(axis=1).mean(), 1), "of", len(w))
    print(w[w.source == "case study"][["curve", "model"] + flags].to_string(index=False))
