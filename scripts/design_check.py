"""
Expected reliability of kinetic model selection for planned sampling designs (before the experiment).

    python scripts/design_check.py --design actual=2,4,6,8,24,48,72,96,120,144 \
                                   --design early=0.5,1,2,4,6,8,12,24,48,72,96,144 --nsr 0.05
    python scripts/design_check.py --design actual=2,4,6,8,24,48,72,96,120,144 --plateau-fraction 0.15 --per-model

Times in any unit. --nsr = expected noise SD as a fraction of the final release.
"""
import argparse, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulation.design import compare_designs, expected_recovery

ap = argparse.ArgumentParser()
ap.add_argument("--design", action="append", required=True, help="name=t1,t2,...")
ap.add_argument("--nsr", type=float, default=0.05)
ap.add_argument("--noise", choices=["iid", "proportional", "ar1"], default="iid")
ap.add_argument("--plateau-fraction", type=float, default=None)
ap.add_argument("--R", type=int, default=40)
ap.add_argument("--per-model", action="store_true", help="also print recovery per true model")
a = ap.parse_args()

designs = {}
for d in a.design:
    name, _, ts = d.partition("=")
    designs[name] = [float(x) for x in ts.split(",") if x.strip()]
kw = dict(nsr=a.nsr, noise=a.noise, plateau_fraction=a.plateau_fraction, R=a.R)
pd.set_option("display.width", 160)
print(compare_designs(designs, **kw).round(3).to_string())
print("\nchance level (one of nine models): 0.111")
if a.per_model:
    for name, ts in designs.items():
        print(f"\n{name}:\n", expected_recovery(ts, **kw).round(3).to_string())
