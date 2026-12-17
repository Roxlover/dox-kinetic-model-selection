"""
scripts/run_kinetics_v2.py
Reproduces every kinetic table/figure of the revised analysis in one command:

    python scripts/run_kinetics_v2.py            # B=300 bootstrap replicates
    python scripts/run_kinetics_v2.py --B 0      # skip the bootstrap (fast)
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import (analyse_dataset, load_release_long, fit_curve,
                                      bootstrap_curve, MODEL_ORDER)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data/interim/release_long_primary.csv"))
ap.add_argument("--B", type=int, default=300)
ap.add_argument("--seed", type=int, default=2026)
args = ap.parse_args()

OUT = ROOT / "reports" / "tables"; OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

df = load_release_long(args.data)
res = analyse_dataset(df, B=args.B, seed=args.seed)

# 1. main tables ------------------------------------------------------------
frames = []
for ph, e in res.items():
    t = e["table"].copy(); t.insert(0, "pH", ph); frames.append(t)
main = pd.concat(frames, ignore_index=True)
main.to_csv(OUT / "kinetics_v2_main.csv", index=False)

# 2. bootstrap outputs ------------------------------------------------------
if args.B > 0:
    sel = pd.DataFrame({ph: e["boot_freq"] for ph, e in res.items()}).fillna(0.0)
    sel.index.name = "model"; sel.to_csv(OUT / "kinetics_v2_selection_frequency.csv")
    ci_rows = []
    for ph, e in res.items():
        c = e["boot_ci"].copy(); c.insert(0, "param", c.index); c.insert(0, "model", e["best"])
        c.insert(0, "pH", ph); ci_rows.append(c)
    pd.concat(ci_rows).to_csv(OUT / "kinetics_v2_best_model_param_CI.csv", index=False)

# 3. sensitivity: (a) drop negative measured values, (b) Peppas-Sahlin exponent
sens = []
neg = df[df.release_pct >= 0]
for label, d, m in [("baseline (all points kept, m=0.43)", df, 0.43),
                    ("drop negative measurements", neg, 0.43),
                    ("Peppas-Sahlin m=0.45", df, 0.45),
                    ("Peppas-Sahlin m=0.50", df, 0.50)]:
    r = analyse_dataset(d, ps_m=m)
    for ph, e in r.items():
        top = e["table"].iloc[0]
        sens.append({"scenario": label, "pH": ph, "best_model": top["model"],
                     "weight": round(float(top["weight"]), 3),
                     "n": int(top["n"])})
pd.DataFrame(sens).to_csv(OUT / "kinetics_v2_sensitivity.csv", index=False)

# 4. figure -----------------------------------------------------------------
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
tt = np.linspace(0.5, df.time_h.max(), 300)
from src.features.kinetics_v2 import _build_specs
specs = _build_specs()
for ax, (ph, e) in zip(axs, res.items()):
    g = df[df.pH == ph]
    ax.plot(g.time_h, g.release_pct, "ko", label="measured")
    for m in e["table"].model[:3]:
        f = e["fits"][m]
        w = float(e["table"].set_index("model").loc[m, "weight"])
        ax.plot(tt, specs[m].func(tt, list(f.params.values())), label=f"{m} (w={w:.2f})")
    ax.axhline(0, color="grey", lw=.5); ax.set_title(f"pH {ph}")
    ax.set_xlabel("Time (h)"); ax.legend(fontsize=7)
axs[0].set_ylabel("Dox release (% of loaded)")
plt.tight_layout(); plt.savefig(FIG / "kinetics_v2_fits.png", dpi=200)
print("done ->", OUT)
