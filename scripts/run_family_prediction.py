"""Equation-family recovery and prediction error:  python scripts/run_family_prediction.py [--R 20]

1. Family recovery, from the existing data-derived simulations (reports/tables/model_recovery_raw.csv):
   a selection counts as correct when the selected model is in the same family as the true one.
     power law      Zero-order, Higuchi, Korsmeyer-Peppas, Peppas-Sahlin  (KP nests Zero-order and Higuchi;
                    Peppas-Sahlin adds a second power term)
     exponential    First-order, Weibull                                   (Weibull nests First-order)
     shrinking      Hixson-Crowell, Baker-Lonsdale                         (finite depletion of the carrier)
     sigmoidal      Gompertz
   and, coarser, plateau vs no plateau.
2. Prediction error: new replicates of the data-derived scenarios on the actual design are fitted with the
   reference fitter; the AICc winner's curve is compared with the noise-free truth on a dense grid inside
   the sampled range (2-144 h) and when extrapolated to 288 h. RMSE is given in % of the true Q(144 h).
Outputs: reports/tables/family_recovery.csv, reports/tables/prediction_error.csv (+ _raw)."""
import argparse, os, sys, warnings, zlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import fit_curve, load_release_long, _build_specs, MODEL_ORDER
from src.simulation.model_recovery import scenarios_from_frame, T_ACTUAL, NSR_LEVELS
TAB = ROOT / "reports/tables"
FAMILY = {"Zero-order": "power law", "Higuchi": "power law", "Korsmeyer-Peppas": "power law", "Peppas-Sahlin": "power law",
          "First-order": "exponential", "Weibull": "exponential",
          "Hixson-Crowell": "shrinking", "Baker-Lonsdale": "shrinking", "Gompertz": "sigmoidal"}
PLATEAU = {m: FAMILY[m] != "power law" for m in FAMILY}
T_IN = np.linspace(T_ACTUAL.min(), T_ACTUAL.max(), 200); T_OUT = np.linspace(T_ACTUAL.max(), 2 * T_ACTUAL.max(), 100)

def family_table():
    d = pd.read_csv(TAB / "model_recovery_raw.csv"); d = d[d.design == "actual10"]
    d["exact"] = d.selected == d.true_model
    d["family"] = d.selected.map(FAMILY) == d.true_model.map(FAMILY)
    d["plateau"] = d.selected.map(PLATEAU) == d.true_model.map(PLATEAU)
    out = d.groupby("nsr")[["exact", "family", "plateau"]].mean()
    fam_sizes = pd.Series(FAMILY).value_counts()
    out.loc["chance"] = [1 / 9, float(sum((s / 9) ** 2 for s in fam_sizes)), (4 / 9) ** 2 + (5 / 9) ** 2]
    return out

_SPECS = None
_SCEN = None
def _scenarios():
    global _SCEN
    if _SCEN is None:
        df = load_release_long(ROOT / "data/interim/release_long_primary.csv")
        _SCEN = scenarios_from_frame(df)
    return _SCEN
def _pred(fits, m, t):
    global _SPECS
    _SPECS = _SPECS or _build_specs()
    sp = _SPECS[m]; return sp.func(np.asarray(t, float), [fits[m].params[k] for k in sp.param_names])

def work(job):
    i, nsr, r, seed = job; sc = _scenarios()[i]
    rng = np.random.default_rng([seed, r, int(nsr * 1000), zlib.crc32(sc["name"].encode())])
    clean = sc["func"](T_ACTUAL, sc["params"]); qf = float(clean[-1])
    y = clean + rng.normal(0.0, nsr * qf, T_ACTUAL.size)
    tab, fits = fit_curve(T_ACTUAL, y); tab = tab[tab.converged == True].sort_values("AICc")
    win = tab.iloc[0].model
    true_in, true_out = sc["func"](T_IN, sc["params"]), sc["func"](T_OUT, sc["params"])
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)) / qf * 100)
    row = dict(scenario=sc["name"], true_model=sc["true_model"], nsr=nsr, rep=r, selected=win,
               correct=win == sc["true_model"],
               rmse_in_winner=rmse(_pred(fits, win, T_IN), true_in), rmse_out_winner=rmse(_pred(fits, win, T_OUT), true_out))
    if sc["true_model"] in fits:
        row.update(rmse_in_true=rmse(_pred(fits, sc["true_model"], T_IN), true_in),
                   rmse_out_true=rmse(_pred(fits, sc["true_model"], T_OUT), true_out))
    return row

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--R", type=int, default=20); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    F = family_table(); F.round(3).to_csv(TAB / "family_recovery.csv"); print("recovery on the actual design:\n", F.round(3))
    jobs = [(i, nsr, r, a.seed) for i in range(len(_scenarios())) for nsr in NSR_LEVELS for r in range(a.R)]
    with Pool(min(8, os.cpu_count() or 1)) as p: rows = p.map(work, jobs, chunksize=8)
    P = pd.DataFrame(rows); P.to_csv(TAB / "prediction_error_raw.csv", index=False)
    S = P.groupby(["nsr", "correct"])[["rmse_in_winner", "rmse_out_winner", "rmse_in_true", "rmse_out_true"]].median().round(2)
    S.to_csv(TAB / "prediction_error.csv"); print("\nmedian RMSE (% of Q(144 h)) by NSR and whether the winner was correct:\n", S)
    print("\nrecovery in these replicates:", P.groupby("nsr").correct.mean().round(3).to_dict())
