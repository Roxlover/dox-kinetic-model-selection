"""Re-render every manuscript figure with larger text and higher resolution:
    python scripts/render_paper_figures.py [--scale 1.35] [--dpi 450]

The figures are placed 16 cm wide in the manuscript, so most are shrunk by a factor of two or more and their
text becomes hard to read. This runner scales every font size by --scale and saves at --dpi, then runs the
plotting scripts unchanged (summary modes only: no simulation is repeated)."""
import argparse, os, runpy, sys
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib; matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
JOBS = [("scripts/run_kinetics_v2.py", ["--B", "0"]),              # Fig. 2 (bootstrap tables are left untouched)
        ("scripts/summarize_model_recovery.py", []),             # Fig. 3, Fig. S1
        ("scripts/run_robustness.py", ["--summary-only"]),       # Fig. 4
        ("scripts/run_dialysis.py", ["--summary-only"]),         # Fig. 5
        ("scripts/benchmark/plot_validation.py", []),            # Fig. 6
        ("scripts/paper_figures.py", [])]                        # Fig. 1, Fig. 7, graphical abstract

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scale", type=float, default=1.35)
    ap.add_argument("--dpi", type=int, default=450); a = ap.parse_args()
    _set_size = FontProperties.set_size
    def set_size(self, size):
        _set_size(self, size); self._size *= a.scale
    FontProperties.set_size = set_size
    _savefig = Figure.savefig
    def savefig(self, *args, **kw):
        kw["dpi"] = a.dpi; return _savefig(self, *args, **kw)
    Figure.savefig = savefig
    sys.path.insert(0, str(ROOT))
    for script, argv in JOBS:
        print("rendering", script, flush=True)
        sys.argv = [script] + argv
        runpy.run_path(str(ROOT / script), run_name="__main__")
    # Fig. 1 is drawn at its printed size by its own script, so it is rendered without font scaling
    FontProperties.set_size = _set_size; Figure.savefig = _savefig
    print("rendering scripts/figure_workflow.py", flush=True)
    runpy.run_path(str(ROOT / "scripts/figure_workflow.py"), run_name="__main__")
