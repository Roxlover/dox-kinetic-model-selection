"""Duration, number of points and placement varied separately:  python scripts/run_duration_design.py [--R 30]

True curves: the five plateau models with four shapes each, set to reach 25 % of their plateau at 144 h
(the regime of the case study), Q_inf = 90 %. Each curve is sampled with
  duration D = 72, 144, 288 or 576 h  x  n = 6, 10 or 20 points  x  uniform or log-spaced times
(log-spaced from D/72 to D, so the first point is at 2 h for D = 144 h). The noise SD is fixed in absolute
terms, 5 % of the true release at 144 h, so a longer experiment does not get larger noise.
Output: reports/tables/duration_design.csv (+ _raw)."""
import argparse, itertools, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.simulation.robustness import build_plateau_scenarios, simulate
TAB = ROOT / "reports/tables"
DURATIONS, POINTS, PLACEMENT, NSR = (72, 144, 288, 576), (6, 10, 20), ("uniform", "log"), 0.05
_SCEN = None

def scen():
    global _SCEN
    _SCEN = _SCEN or build_plateau_scenarios(fractions=(0.25,)); return _SCEN

def times(D, n, kind):
    return np.linspace(D / n, D, n) if kind == "uniform" else np.geomspace(D / 72, D, n)

def work(job):
    i, D, n, kind, R, seed = job; sc = scen()[i]
    rng = np.random.default_rng([seed, i, D, n, PLACEMENT.index(kind)])
    t = times(D, n, kind); f_end = float(sc["func"](np.array([D]), None)[0]) / 90.0
    return [dict(r, duration_h=D, placement=kind, plateau_fraction_at_end=f_end)
            for r in simulate(sc, t, NSR, "iid", R, rng)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--R", type=int, default=30); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    jobs = [(i, D, n, k, a.R, a.seed) for i in range(len(scen())) for D, n, k in itertools.product(DURATIONS, POINTS, PLACEMENT)]
    with Pool(min(8, os.cpu_count() or 1)) as p: rows = [r for rr in p.map(work, jobs, chunksize=4) for r in rr]
    d = pd.DataFrame(rows); d.to_csv(TAB / "duration_design_raw.csv", index=False)
    d["correct"] = d.sel_AICc == d.true_model
    S = (d.groupby(["duration_h", "n_points", "placement"])
           .agg(recovery=("correct", "mean"), truth_supported=("truth_supported", "mean"),
                plateau_fraction=("plateau_fraction_at_end", "median")).round(3).reset_index())
    S.to_csv(TAB / "duration_design.csv", index=False)
    print(len(d), "simulations\n", S.to_string(index=False))
