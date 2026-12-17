"""
python scripts/run_robustness.py [--R 60] [--summary-only]
Writes reports/tables/robustness_{noise,plateau}_raw.csv, summary tables and figures.

A  noise model x selection criterion : generic scenarios (30), noise iid/proportional/ar1,
                                       NSR 3/5/10 %, designs actual10 + uniform20
B  plateau fraction                  : plateau models reaching 10-95 % of Q_inf at t_max,
                                       iid noise, NSR 3/10 %, designs actual10 + uniform20
"""
import argparse, itertools, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one BLAS thread per worker (inherited by spawned workers)
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulation.model_recovery import DESIGNS, build_generic_scenarios
from src.simulation.robustness import CRITERIA, NOISE_KINDS, build_plateau_scenarios, simulate
OUT = ROOT / "reports/tables"; FIG = ROOT / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
FAMILIES = {"generic": lambda: build_generic_scenarios(seed=11, per_model=4),
            "plateau": lambda: build_plateau_scenarios()}
_CACHE = {}


def _scen(family):
    # scenarios hold closures, which cannot be pickled: each worker rebuilds them (seeded)
    if family not in _CACHE:
        _CACHE[family] = FAMILIES[family]()
    return _CACHE[family]


def _cell(args):
    exp, k, family, si, design, nsr, noise, R = args
    sc = _scen(family)[si]
    rng = np.random.default_rng([SEED, exp, k])
    extra = dict(design=design)
    if "plateau_fraction" in sc:
        extra["plateau_fraction"] = sc["plateau_fraction"]
    return simulate(sc, DESIGNS[design], nsr, noise, R, rng, extra)


def run(exp, family, designs, nsrs, noises, R, out, workers):
    cells = [(exp, k, family, si, d, n, z, R) for k, (si, d, n, z) in
             enumerate(itertools.product(range(len(_scen(family))), designs, nsrs, noises))]
    with Pool(workers) as p:
        rows = [r for chunk in p.imap(_cell, cells, chunksize=4) for r in chunk]
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(out.name, len(df), "simulations")
    return df


def summarize(A, B):
    for c in CRITERIA:
        A[f"ok_{c}"] = A[f"sel_{c}"] == A.true_model; B[f"ok_{c}"] = B[f"sel_{c}"] == B.true_model
    acc = A.groupby(["design", "noise", "nsr"])[[f"ok_{c}" for c in CRITERIA]].mean()
    acc.columns = list(CRITERIA)
    acc.round(3).to_csv(OUT / "robustness_accuracy_by_criterion_noise.csv")
    amb = A.groupby(["design", "noise", "nsr"]).agg(mean_supported=("n_supported", "mean"),
                                                   truth_in_supported=("truth_supported", "mean"))
    hi = A[A.w_top >= 0.9].groupby(["design", "noise", "nsr"]).ok_AICc.agg(["mean", "size"])
    amb = amb.join(hi.rename(columns={"mean": "p_correct_if_w_ge_0.9", "size": "n_w_ge_0.9"}))
    amb.round(3).to_csv(OUT / "robustness_ambiguity_by_noise.csv")
    pf = B.groupby(["design", "nsr", "plateau_fraction"])[[f"ok_{c}" for c in CRITERIA] + ["truth_supported"]].mean()
    pf.columns = list(CRITERIA) + ["truth_in_supported"]
    pf.round(3).to_csv(OUT / "robustness_plateau_accuracy.csv")
    pm = B[B.design == "actual10"].pivot_table(index="true_model", columns=["nsr", "plateau_fraction"],
                                               values="ok_AICc", aggfunc="mean")
    pm.round(3).to_csv(OUT / "robustness_plateau_by_model_actual10.csv")
    sel = pd.concat({c: A[(A.design == "actual10") & (A.noise == "iid")][f"sel_{c}"].value_counts(normalize=True)
                     for c in CRITERIA}, axis=1).fillna(0)
    sel["truth"] = A[(A.design == "actual10") & (A.noise == "iid")].true_model.value_counts(normalize=True)
    sel.round(3).to_csv(OUT / "robustness_selection_frequency_actual10_iid.csv")
    lowf = B[(B.design == "actual10") & (B.plateau_fraction <= 0.25)]
    pd.concat({c: lowf[f"sel_{c}"].value_counts(normalize=True) for c in CRITERIA}, axis=1).fillna(0).round(3).to_csv(
        OUT / "robustness_plateau_lowfraction_selected.csv")
    pd.set_option("display.width", 200)
    print(sel.round(3).to_string())
    print(acc.round(3).to_string()); print(amb.round(3).to_string()); print(pf.round(3).to_string())

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for i, z in enumerate(NOISE_KINDS):
        s = acc.xs(("actual10", z), level=("design", "noise"))
        for c, mk in zip(CRITERIA, "osd^"):
            ax[i].plot(s.index * 100, s[c], marker=mk, label=c)
        ax[i].set_title(f"noise: {z}"); ax[i].set_xlabel("noise-to-signal (%)")
        ax[i].axhline(1 / 9, color="grey", ls=":", lw=1)
    ax[0].set_ylabel("recovery (Dox design, 10 points)"); ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "robustness_criterion_noise.png", dpi=200); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for i, n in enumerate(sorted(B.nsr.unique())):
        for d, mk in (("actual10", "o"), ("uniform20", "s")):
            s = pf.xs((d, n), level=("design", "nsr"))
            lab = {"actual10": "Dox design (10)", "uniform20": "uniform (20)"}[d]
            ax[i].plot(s.index * 100, s.AICc, marker=mk, label=f"{lab}: AICc correct")
            ax[i].plot(s.index * 100, s.truth_in_supported, marker=mk, ls="--", label=f"{lab}: truth in ΔAICc≤2 set")
        ax[i].set_title(f"NSR {n*100:.0f}%"); ax[i].set_xlabel("plateau fraction at last sample (%)")
    ax[0].set_ylabel("share of replicates"); ax[1].legend(*ax[0].get_legend_handles_labels(), fontsize=7, loc="upper left", frameon=False)
    plt.tight_layout(); plt.savefig(FIG / "robustness_plateau_fraction.png", dpi=200); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--R", type=int, default=60)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true"); a = ap.parse_args()
    fa, fb = OUT / "robustness_noise_raw.csv", OUT / "robustness_plateau_raw.csv"
    if a.summary_only:
        A, B = pd.read_csv(fa), pd.read_csv(fb)
    else:
        A = run(1, "generic", ["actual10", "uniform20"],
                [0.03, 0.05, 0.10], list(NOISE_KINDS), a.R, fa, a.workers)
        B = run(2, "plateau", ["actual10", "uniform20"], [0.03, 0.10], ["iid"],
                max(a.R * 2 // 3, 1), fb, a.workers)
    summarize(A, B)
