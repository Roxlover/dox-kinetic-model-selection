"""Aggregates reports/tables/model_recovery_raw.csv into tables + figures."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import MODEL_ORDER
OUT = ROOT / "reports/tables"; FIG = ROOT / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(OUT / "model_recovery_raw.csv")
d["correct"] = d.selected == d.true_model
reps = d.groupby(["scenario", "design", "nsr"]).size().min()
print("rows", len(d), "min reps per cell", reps)

# 1 accuracy by design x NSR
acc = d.pivot_table(index="design", columns="nsr", values="correct", aggfunc="mean")
acc.round(3).to_csv(OUT / "recovery_accuracy_by_design_nsr.csv")
# 2 accuracy by true model (actual design)
a10 = d[d.design == "actual10"]
byc = a10.pivot_table(index="true_model", columns="nsr", values="correct", aggfunc="mean").reindex(MODEL_ORDER)
byc.round(3).to_csv(OUT / "recovery_accuracy_by_true_model_actual10.csv")
# 3 confusion at actual10, NSR 0.05
def confusion(nsr, design="actual10"):
    s = d[(d.design == design) & (d.nsr == nsr)]
    m = pd.crosstab(s.true_model, s.selected).reindex(index=MODEL_ORDER, columns=MODEL_ORDER).fillna(0)
    return m.div(m.sum(1), axis=0)
for nsr in sorted(d.nsr.unique()):
    confusion(nsr).round(3).to_csv(OUT / f"recovery_confusion_actual10_nsr{nsr:.2f}.csv")
# 4 ambiguity
amb = d.pivot_table(index="design", columns="nsr", values="n_supported", aggfunc="mean")
cov = d.pivot_table(index="design", columns="nsr", values="truth_supported", aggfunc="mean")
amb.round(2).to_csv(OUT / "recovery_mean_supported_set_size.csv")
cov.round(3).to_csv(OUT / "recovery_truth_in_supported_set.csv")
# 5 confusable pairs
c = confusion(0.05)
pairs = [(i, j, c.loc[i, j]) for i in MODEL_ORDER for j in MODEL_ORDER if i != j and c.loc[i, j] >= 0.10]
pd.DataFrame(sorted(pairs, key=lambda x: -x[2]), columns=["true", "selected", "rate"]).round(3).to_csv(
    OUT / "recovery_confusable_pairs_nsr005.csv", index=False)
# 6 reliability of the Akaike weight
bins = [0, .3, .4, .5, .6, .7, .8, .9, 1.0001]
d["wbin"] = pd.cut(d.w_top, bins, right=False)
rel = d.groupby("wbin", observed=True).agg(n=("correct", "size"), p_correct=("correct", "mean"), mean_w=("w_top", "mean")).reset_index()
rel.round(3).to_csv(OUT / "recovery_reliability_of_akaike_weight.csv", index=False)
rel0 = d[(d.design == "actual10")].groupby("wbin", observed=True).agg(n=("correct", "size"), p_correct=("correct", "mean"), mean_w=("w_top", "mean")).reset_index()
rel0.round(3).to_csv(OUT / "recovery_reliability_of_akaike_weight_actual10.csv", index=False)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# fig 1: confusion heatmaps for 2 NSR
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, nsr in zip(axs, (0.05, 0.10)):
    if nsr not in d.nsr.unique(): continue
    c = confusion(nsr)
    im = ax.imshow(c.values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(9)); ax.set_xticklabels(MODEL_ORDER, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(9)); ax.set_yticklabels(MODEL_ORDER, fontsize=8)
    for i in range(9):
        for j in range(9):
            v = c.values[i, j]
            if v >= 0.05: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > .5 else "black")
    ax.set_xlabel("Model selected by AICc"); ax.set_ylabel("True (generating) model")
    ax.set_title(f"NSR {int(nsr*100)}%")
plt.tight_layout(); plt.savefig(FIG / "recovery_confusion.png", dpi=200); plt.close()
# fig 2: accuracy vs noise by design
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for des in acc.index:
    ax.plot([x * 100 for x in acc.columns], acc.loc[des].values, "o-", lw=2.2 if des == "actual10" else 1.2,
            label=f"{des}", alpha=1 if des == "actual10" else .8)
ax.axhline(1 / 9, color="grey", ls=":", lw=1); ax.text(3, 1 / 9 + .01, "chance (1/9)", fontsize=7, color="grey")
ax.set_xlabel("Noise-to-signal ratio (%)"); ax.set_ylabel("P(correct model selected)"); ax.set_ylim(0, 1)
ax.legend(fontsize=7); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(FIG / "recovery_accuracy_vs_noise.png", dpi=200); plt.close()
# fig 3: reliability of akaike weight, actual design only (one line per NSR; bins with < 50 cases dropped)
fig, ax = plt.subplots(figsize=(5.8, 4.8))
for nsr in sorted(d.nsr.unique()):
    s = d[(d.design == "actual10") & (d.nsr == nsr)].groupby("wbin", observed=True).agg(
        n=("correct", "size"), p=("correct", "mean"), w=("w_top", "mean"))
    s = s[s.n >= 50]
    ax.plot(s.w, s.p, "o-", ms=4, label=f"noise {int(nsr*100)} %")
ax.plot(rel0.mean_w, rel0.p_correct, "k-", lw=2.4, label="all noise levels")
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.text(.03, .085, "perfect calibration", rotation=36, rotation_mode="anchor", fontsize=7, color="grey")
ax.set_xlabel("Akaike weight of the selected model"); ax.set_ylabel("Share that is the true model")
ax.set_title("Akaike weights are overconfident\n(points below the diagonal)", fontsize=10, loc="left")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=7, frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(FIG / "recovery_weight_reliability.png", dpi=200); plt.close()
print("\naccuracy by design x NSR:\n", acc.round(2))
print("\naccuracy by true model (actual10):\n", byc.round(2))
print("\nconfusable pairs (NSR 5%):\n", pd.read_csv(OUT / "recovery_confusable_pairs_nsr005.csv").head(12))
print("\nreliability:\n", rel.round(2))
print("\nmean supported-set size:\n", amb.round(2))
