"""Manuscript-only figures:  python scripts/paper_figures.py
    reports/figures/workflow.png            study design (model-recovery loop and benchmark)
    reports/figures/design_recovery.png     sampling designs: times, recovery and supported-set coverage
    reports/figures/graphical_abstract.png  table-of-contents graphic (no specific results, as the journal asks)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.simulation.model_recovery import DESIGNS
FIG = ROOT / "reports/figures"; TAB = ROOT / "reports/tables"; FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
BLUE, GREY, ORANGE, GREEN, INK = "#2a6fdb", "#9a9a9a", "#e07b39", "#3a9d5d", "#222222"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

def box(ax, x, y, w, h, text, fc="#eef3fb", ec=BLUE, size=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)

def arrow(ax, a, b, color=INK, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}"))

# ------------------------------------------------------------------ workflow
fig, ax = plt.subplots(figsize=(12, 6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.01, 0.97, "A  Model-recovery simulation (one replicate)", fontsize=10, fontweight="bold", va="top")
steps = ["1  Choose the\ntrue model\n(one of nine)", "2  Evaluate it at\nthe sampling times\nof a design",
         "3  Add noise\nσ = NSR · Q(t_max)", "4  Fit all nine\nmodels; rank by\nAICc, BIC, R², R²adj",
         "5  Record: correct\nwinner? weight,\nsupported set"]
W, G = 0.165, 0.035
for i, t in enumerate(steps): box(ax, 0.01 + i * (W + G), 0.68, W, 0.20, t, size=8.5)
for i in range(4): arrow(ax, (0.01 + i * (W + G) + W + 0.004, 0.78), (0.01 + (i + 1) * (W + G) - 0.004, 0.78))
arrow(ax, (0.01 + 4 * (W + G) + W / 2, 0.675), (0.01 + W / 2, 0.675), color=GREY, rad=-0.15)
ax.text(0.49, 0.535, "repeat 40–80 times per scenario × design × noise level  (≈ 106,000 simulations in total)", ha="center", fontsize=8, color="#555555")
vary = ["Noise: 3–30 % of final release", "Errors: iid, proportional, AR(1)",
        "7 sampling designs (6–20 points)", "Plateau fraction reached: 10–95 %", "Dialysis membrane: t½ = 0–24 h"]
box(ax, 0.01, 0.06, 0.30, 0.40, "Conditions varied\n\n" + "\n".join("•  " + v for v in vary), fc="#f6f6f6", ec=GREY, size=8)
ax.text(0.35, 0.47, "B  Benchmark on published data", fontsize=10, fontweight="bold", va="top")
box(ax, 0.35, 0.21, 0.19, 0.19, "347 published curves\n125 studies\n(Bao et al.; Heredia et al.)", fc="#fdf1e8", ec=ORANGE)
box(ax, 0.58, 0.21, 0.19, 0.19, "Fit nine models\nobserved share of\ndominant winners", fc="#fdf1e8", ec=ORANGE)
box(ax, 0.80, 0.21, 0.18, 0.19, "Parametric bootstrap\non each curve's\ndesign and noise", fc="#fdf1e8", ec=ORANGE)
arrow(ax, (0.542, 0.305), (0.578, 0.305)); arrow(ax, (0.772, 0.305), (0.798, 0.305))
box(ax, 0.58, 0.02, 0.40, 0.13, "Compare with study-clustered 95 % CIs;\nrefit after cutting curves at 60 % release",
    fc="#ffffff", ec=ORANGE, size=8)
arrow(ax, (0.675, 0.21), (0.675, 0.152)); arrow(ax, (0.895, 0.21), (0.895, 0.152))
plt.savefig(FIG / "workflow.png", dpi=300, bbox_inches="tight"); plt.close()

# ------------------------------------------------------------------ sampling designs
acc = pd.read_csv(TAB / "recovery_accuracy_by_design_nsr.csv", index_col=0)
cov = pd.read_csv(TAB / "recovery_truth_in_supported_set.csv", index_col=0)
designs = [("actual10", "Dox design (10)", INK, 2.4), ("actual+3early", "Dox + 3 early (13)", BLUE, 1.4),
           ("actual+3mid", "Dox + 3 mid (13)", GREEN, 1.4), ("log10", "Log-spaced (10)", "#8e5bd0", 1.4),
           ("uniform10", "Uniform (10)", ORANGE, 1.4), ("uniform20", "Uniform (20)", "#c0392b", 1.4),
           ("sparse6", "Sparse (6)", GREY, 1.4)]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
for i, (key, lab, col, lw) in enumerate(designs):
    ts = DESIGNS[key]
    y = len(designs) - i
    axs[0].plot([0, 144], [y, y], color="#dddddd", lw=0.8, zorder=0)
    axs[0].scatter(ts, [y] * len(ts), s=16, color=col, zorder=2)
    x = [100 * float(c) for c in acc.columns]
    axs[1].plot(x, 100 * acc.loc[key].values, "o-", color=col, lw=lw, ms=4, label=lab)
    axs[2].plot(x, 100 * cov.loc[key].values, "o-", color=col, lw=lw, ms=4)
axs[0].set_yticks(range(len(designs), 0, -1)); axs[0].set_yticklabels([d[1] for d in designs], fontsize=8)
axs[0].set_xlabel("Sampling time (h)"); axs[0].set_xlim(-3, 148)
axs[0].set_title("A  Sampling designs", loc="left", fontsize=10)
for a, t in ((axs[1], "B  AICc selects the true model"), (axs[2], "C  Truth in the supported set")):
    a.set_xscale("log"); a.set_xticks([3, 5, 10, 30]); a.set_xticklabels(["3", "5", "10", "30"])
    a.set_xlabel("Noise, % of final release"); a.set_ylim(0, 90); a.set_ylabel("%")
    a.axhline(100 / 9, color=GREY, ls=":", lw=1); a.set_title(t, loc="left", fontsize=10); a.grid(alpha=.25)
axs[1].text(3.05, 100 / 9 + 1.5, "random pick", fontsize=7, color="#666666")
axs[1].legend(fontsize=7, frameon=False, loc="upper right")
for a in axs: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "design_recovery.png", dpi=300); plt.close()

# ------------------------------------------------------------------ graphical abstract
from src.features.kinetics_v2 import fit_curve, _build_specs
rng = np.random.default_rng(7); t = np.array([2, 4, 6, 8, 24, 48, 72, 96, 120, 144.0]); tt = np.linspace(0.3, 144, 300)
true = lambda x: 60 * (1 - np.exp(-(x / 400) ** 0.75))           # Weibull far from its plateau
y = true(t) + rng.normal(0, 0.05 * true(144), t.size)
tab, fits = fit_curve(t, y); specs = _build_specs()
top = tab[tab.converged == True].sort_values("AICc").head(4).model.tolist()
pred = {m: specs[m].func(tt, [fits[m].params[k] for k in specs[m].param_names]) for m in top}
fig = plt.figure(figsize=(10, 3.6))
a1 = fig.add_axes([0.04, 0.17, 0.25, 0.66]); a2 = fig.add_axes([0.42, 0.17, 0.25, 0.66]); a3 = fig.add_axes([0.72, 0.05, 0.27, 0.9])
a1.set_ylim(0, 1.15 * true(144)); a2.set_ylim(0, 1.15 * true(144))
a1.plot(tt, true(tt), color=INK, lw=2); a1.set_title("True release (known)", fontsize=10)
a2.scatter(t, y, color=INK, s=18, zorder=3)
for m, c in zip(top, [BLUE, GREEN, ORANGE, "#8e5bd0"]):
    a2.plot(tt, pred[m], color=c, lw=1.3, label=m)
a2.set_title("Ten noisy points, several good fits", fontsize=10); a2.legend(fontsize=6.5, frameon=False, loc="upper left")
for a in (a1, a2):
    a.set_xlabel("Time"); a.set_ylabel("Cumulative release"); a.set_xticks([]); a.set_yticks([])
    a.spines[["top", "right"]].set_visible(False)
fig.add_artist(FancyArrowPatch((0.305, 0.5), (0.37, 0.5), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16, color=INK))
fig.text(0.337, 0.57, "sample\n+ noise", ha="center", fontsize=8)
a3.axis("off"); a3.set_xlim(0, 1); a3.set_ylim(0, 1)
box(a3, 0.02, 0.62, 0.96, 0.30, "Does the best-fitting model\nrecover the true one?", fc="#eef3fb", ec=BLUE, size=7.5, bold=True)
box(a3, 0.02, 0.10, 0.96, 0.42, "Simulation of nine release models\n+ 347 published release curves\n\n"
    "→ report all supported models,\n    not a single winner", fc="#fdf1e8", ec=ORANGE, size=6.5)
plt.savefig(FIG / "graphical_abstract.png", dpi=300); plt.close()
print("saved workflow.png, design_recovery.png, graphical_abstract.png")
