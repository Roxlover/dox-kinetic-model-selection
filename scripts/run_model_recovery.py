"""
python scripts/run_model_recovery.py --R 80
Writes reports/tables/model_recovery_raw.csv (resumable).
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import load_release_long
from src.simulation.model_recovery import run_all, scenarios_from_frame

ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=80)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--data", default=str(ROOT / "data/interim/release_long_primary.csv"))
ap.add_argument("--out", default=str(ROOT / "reports/tables/model_recovery_raw.csv"))
a = ap.parse_args()

df = load_release_long(a.data)
# each pH curve is fitted on its own time vector (pH groups differ in the primary data)
run_all(None, None, Path(a.out), R=a.R, seed=a.seed, scenarios=scenarios_from_frame(df))
print("finished")
