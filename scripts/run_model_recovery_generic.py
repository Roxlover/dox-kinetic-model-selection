"""Second scenario family (generic, distinct shapes) + noise-free separation of every scenario."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.kinetics_v2 import load_release_long
from src.simulation.model_recovery import (run_all, build_generic_scenarios, scenarios_from_frame, separation)

df = load_release_long(ROOT / "data/interim/release_long_primary.csv")
gen = build_generic_scenarios(seed=11, per_model=4)
dat = scenarios_from_frame(df)
rows = []
for fam, lst in (("data-derived", dat), ("generic", gen)):
    for sc in lst:
        sep, who = separation(sc)
        rows.append(dict(family=fam, scenario=sc["name"], true_model=sc["true_model"], separation_pct_of_Qfinal=100 * sep, closest_other=who))
pd.DataFrame(rows).to_csv(ROOT / "reports/tables/recovery_scenario_separation.csv", index=False)
print(pd.DataFrame(rows).groupby("family").separation_pct_of_Qfinal.describe().round(2))
if "--sep-only" not in sys.argv:
    run_all(None, None, ROOT / "reports/tables/model_recovery_generic_raw.csv", R=60, seed=99,
            designs=["actual10", "uniform20"], nsrs=[0.03, 0.05, 0.10], scenarios=gen)
print("finished")
