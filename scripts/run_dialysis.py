"""
python scripts/run_dialysis.py [--R 40] [--summary-only]
Does AICc recover the CARRIER model when release is measured through a dialysis membrane?

Generic carrier scenarios (30) x membrane half-time 0 / 1 / 3 / 8 / 24 h, actual 10-point design,
iid noise NSR 3 %. Plus a free-drug control (membrane only, first-order by construction).
Writes reports/tables/dialysis_raw.csv, dialysis_*.csv and reports/figures/dialysis_membrane.png.
"""
import argparse, itertools, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulation.dialysis import dialysed_scenarios, free_drug
from src.simulation.model_recovery import DESIGNS, build_generic_scenarios
from src.simulation.robustness import simulate
OUT = ROOT / "reports/tables"; FIG = ROOT / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
T_HALVES = [0, 1, 3, 8, 24]
NSR = 0.03
_CACHE = {}


def _scen():
    # closures cannot be pickled: every worker rebuilds the (seeded) scenarios
    if "s" not in _CACHE:
        base = build_generic_scenarios(seed=11, per_model=4)
        free = [dict(name=f"free-drug|t1/2={th:g}h", true_model="First-order", membrane_t_half=th, params=[],
                     func=lambda t, p, th=th: free_drug(t, 50.0, th)) for th in T_HALVES if th > 0]
        _CACHE["s"] = dialysed_scenarios(base, T_HALVES) + free
    return _CACHE["s"]


def _cell(args):
    k, si, R = args
    sc = _scen()[si]
    rng = np.random.default_rng([SEED, 3, k])
    extra = dict(design="actual10", membrane_t_half=sc["membrane_t_half"],
                 carrier="free drug" if sc["name"].startswith("free") else sc["true_model"])
    return simulate(sc, DESIGNS["actual10"], NSR, "iid", R, rng, extra)


def summarize(d):
    car = d[d.carrier != "free drug"].copy()
    car["ok"] = car.sel_AICc == car.true_model
    acc = car.groupby("membrane_t_half").agg(carrier_recovered=("ok", "mean"),
                                            truth_in_supported=("truth_supported", "mean"),
                                            mean_supported=("n_supported", "mean"))
    sel = pd.crosstab(car.membrane_t_half, car.sel_AICc, normalize="index")
    by = car.pivot_table(index="true_model", columns="membrane_t_half", values="ok", aggfunc="mean")
    free = pd.crosstab(d[d.carrier == "free drug"].membrane_t_half,
                       d[d.carrier == "free drug"].sel_AICc, normalize="index")
    acc.round(3).to_csv(OUT / "dialysis_recovery_by_half_time.csv")
    sel.round(3).to_csv(OUT / "dialysis_selected_by_half_time.csv")
    by.round(3).to_csv(OUT / "dialysis_recovery_by_carrier_model.csv")
    free.round(3).to_csv(OUT / "dialysis_free_drug_control.csv")
    pd.set_option("display.width", 200)
    for x in (acc, sel, by, free):
        print(x.round(3).to_string(), "\n")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(acc.index, acc.carrier_recovered, "o-", label="carrier model selected")
    ax[0].plot(acc.index, acc.truth_in_supported, "s--", label="carrier model in ΔAICc≤2 set")
    ax[0].axhline(1 / 9, color="grey", ls=":", lw=1)
    ax[0].set_xlabel("membrane half-time (h)"); ax[0].set_ylabel("share of replicates"); ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_title("A  Carrier model recovery", loc="left")
    top = sel.loc[:, sel.max().sort_values(ascending=False).index[:5]]
    top.plot(kind="bar", stacked=True, ax=ax[1], width=0.7, legend=True)
    ax[1].set_xlabel("membrane half-time (h)"); ax[1].set_ylabel("share of selections")
    ax[1].set_title("B  Models selected by AICc", loc="left"); ax[1].legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    plt.tight_layout(); plt.savefig(FIG / "dialysis_membrane.png", dpi=200); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--R", type=int, default=40)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true"); a = ap.parse_args()
    f = OUT / "dialysis_raw.csv"
    if not a.summary_only:
        cells = [(k, si, a.R) for k, si in enumerate(range(len(_scen())))]
        with Pool(a.workers) as p:
            rows = [r for chunk in p.imap(_cell, cells, chunksize=2) for r in chunk]
        pd.DataFrame(rows).to_csv(f, index=False); print(f.name, len(rows), "simulations")
    summarize(pd.read_csv(f))
