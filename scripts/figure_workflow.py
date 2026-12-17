"""Fig. 1 (study design), drawn at its printed size (17 cm wide):  python scripts/figure_workflow.py
-> reports/figures/workflow.png"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
INK, MUTED = "#1f2933", "#5f6b7a"
A_FILL, A_EDGE, A_BADGE = "#e8f0fc", "#2f6fd6", "#2f6fd6"
B_FILL, B_EDGE, B_BADGE = "#fdeee3", "#d9772b", "#d9772b"
CHIP = "#f2f4f7"

def box(ax, x, y, w, h, text, fill, edge, size=8.2, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018",
                                fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight=weight, linespacing=1.25)

def badge(ax, x, y, n, color):
    ax.add_patch(plt.Circle((x, y), 0.017, color=color, zorder=5))
    ax.text(x, y - 0.001, str(n), ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", zorder=6)

def arrow(ax, a, b, color=INK, rad=0.0, lw=1.1):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

fig = plt.figure(figsize=(6.7, 4.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# ---- A: model-recovery simulation
ax.text(0.02, 0.965, "A", fontsize=11, fontweight="bold", va="top", color=INK)
ax.text(0.055, 0.962, "Model-recovery simulation under the design and noise of the Dox experiment", fontsize=10, fontweight="bold", va="top", color=INK)
steps = ["Choose a true\nmodel (1 of 9)",
         "Evaluate it at the\ndesign's sampling\ntimes",
         "Add noise\n$\\sigma = \\mathrm{NSR}\\cdot Q(t_{\\max})$",
         "Fit all 9 models;\nrank by AICc, BIC,\n$R^2$ and $R^2_{\\mathrm{adj}}$",
         "Record: true model\nselected? Akaike\nweight, supported set"]
W, G, Y, H = 0.172, 0.0225, 0.705, 0.19
for i, s in enumerate(steps):
    x = 0.02 + i * (W + G)
    box(ax, x, Y, W, H, s, A_FILL, A_EDGE)
    badge(ax, x + 0.018, Y + H - 0.02, i + 1, A_BADGE)
    if i < 4: arrow(ax, (x + W + 0.002, Y + H / 2), (x + W + G - 0.002, Y + H / 2))
x1, x5 = 0.02 + W / 2, 0.02 + 4 * (W + G) + W / 2
arrow(ax, (x5, Y - 0.005), (x1, Y - 0.005), color=MUTED, rad=-0.12, lw=1.0)
ax.text(0.5, 0.60, "repeated 40–80 times for every scenario, design and noise level (≈ 106,000 simulations)",
        ha="center", va="center", fontsize=8, color=MUTED, style="italic")
ax.text(0.02, 0.515, "Conditions varied:", fontsize=8.6, fontweight="bold", va="center", color=INK)
chips = ["noise 3–30 %", "error structure", "7 designs", "plateau 10–95 %",
         "duration 72–576 h", "dialysis $t_{1/2}$ 0–24 h"]
r = fig.canvas.get_renderer(); cx = 0.19; row_y = 0.515
for c in chips:
    txt = ax.text(0, 0, c, fontsize=7.6, color=INK, va="center", ha="center")
    w = txt.get_window_extent(r).width / fig.bbox.width + 0.016
    if cx + w > 0.99: cx, row_y = 0.19, row_y - 0.062
    ax.add_patch(FancyBboxPatch((cx, row_y - 0.024), w, 0.048, boxstyle="round,pad=0,rounding_size=0.02",
                                fc=CHIP, ec="#c9d0d9", lw=0.8))
    txt.set_position((cx + w / 2, row_y)); cx += w + 0.007

# ---- B: published curves
ax.plot([0.02, 0.98], [0.425, 0.425], color="#d5dbe3", lw=0.8)
ax.text(0.02, 0.395, "B", fontsize=11, fontweight="bold", va="top", color=INK)
ax.text(0.055, 0.392, "External comparison with published release curves", fontsize=10, fontweight="bold", va="top", color=INK)
bsteps = ["347 curves from\n125 studies\n(Bao et al.; Heredia et al.)",
          "Fit all 9 models:\nobserved share of\ndominant winners",
          "Parametric bootstrap:\npredicted share on each\ncurve's design and noise",
          "Compare with\nstudy-clustered\n95 % CI"]
W2, G2, Y2, H2 = 0.218, 0.03, 0.115, 0.205
for i, s in enumerate(bsteps):
    x = 0.02 + i * (W2 + G2)
    box(ax, x, Y2, W2, H2, s, B_FILL, B_EDGE)
    badge(ax, x + 0.018, Y2 + H2 - 0.02, i + 1, B_BADGE)
    if i < 3: arrow(ax, (x + W2 + 0.002, Y2 + H2 / 2), (x + W2 + G2 - 0.002, Y2 + H2 / 2))
ax.text(0.02, 0.055, "Sensitivity analyses: curves cut at 60 % release; $Q_{\\infty}$ bound raised to 200 %; "
        "boundary and domain checks", fontsize=7.8, color=MUTED, va="center")
fig.savefig(FIG / "workflow.png", dpi=450); plt.close(fig)
print("saved", FIG / "workflow.png")
