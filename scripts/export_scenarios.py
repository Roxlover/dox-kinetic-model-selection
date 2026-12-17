"""Writes every simulation scenario and every excluded benchmark curve to CSV:
    python scripts/export_scenarios.py
-> reports/tables/scenarios.csv          family, name, true model, parameters (data-derived: fitted values;
                                         generic and plateau: shape vector on the normalized time axis t/144 h)
-> reports/benchmark/excluded_curves.csv benchmark curves not analysed, with the reason"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import load_release_long
from src.simulation.model_recovery import scenarios_from_frame, build_generic_scenarios
from src.simulation.robustness import build_plateau_scenarios

df = load_release_long(ROOT / "data/interim/release_long_primary.csv")
rows = [dict(family="data-derived", name=s["name"], true_model=s["true_model"], parameters=s["params"]) for s in scenarios_from_frame(df)]
rows += [dict(family="generic", name=s["name"], true_model=s["true_model"], parameters=s["theta"]) for s in build_generic_scenarios(seed=11, per_model=4)]
rows += [dict(family="plateau", name=s["name"], true_model=s["true_model"], parameters=s["theta"]) for s in build_plateau_scenarios()]
pd.DataFrame(rows).to_csv(ROOT / "reports/tables/scenarios.csv", index=False)

B = ROOT / "reports/benchmark"
L = pd.read_csv(B / "benchmark_long.csv"); S = pd.read_csv(B / "benchmark_selection.csv"); S["curve"] = S.curve.astype(str)
n = (L[L.time_h > 0].groupby(["source", "curve"]).time_h.nunique().rename("points").reset_index())
n["curve"] = n.curve.astype(str)
ex = n.merge(S[["source", "curve"]], how="left", indicator=True); ex = ex[ex._merge == "left_only"].drop(columns="_merge")
ex["reason"] = ex.points.map(lambda k: "fewer than 6 time points after t = 0" if k < 6 else "fit did not converge")
ex.to_csv(B / "excluded_curves.csv", index=False)
print(len(rows), "scenarios;", len(ex), "excluded curves:", ex.reason.value_counts().to_dict())
