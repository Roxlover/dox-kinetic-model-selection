"""R² versus Akaike weight on the published curves:  python scripts/benchmark/r2_weight.py
Refits the nine models to every benchmark curve (same preprocessing as bench.py) and records the R² and
Akaike weight of the AICc winner, the best R² of any model and the R² of the runner-up.
Output: reports/benchmark/r2_weight.csv + printed summary."""
import os, sys, warnings
os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.features.kinetics_v2 import fit_curve, MODEL_ORDER
BENCH=ROOT/"reports/benchmark"

def work(a):
    (s,c),tt,q=a
    tab,_=fit_curve(tt,q,0.43,list(MODEL_ORDER))
    tab=tab[tab.converged==True].sort_values("AICc")
    if tab.empty: return None
    top=tab.iloc[0]
    return dict(source=s,curve=c,n=len(tt),best=top.model,w_best=top.weight,r2_best=top.R2,
                r2_runner_up=tab.iloc[1].R2 if len(tab)>1 else np.nan,r2_max=tab.R2.max(),
                n_r2_above_099=int((tab.R2>0.99).sum()))

if __name__=="__main__":
    D=pd.read_csv(BENCH/"benchmark_long.csv"); jobs=[]
    for (s,c),g in D.groupby(["source","curve"]):
        g=g[g.time_h>0].groupby("time_h",as_index=False).release_pct.mean().sort_values("time_h")
        if len(g)>=6: jobs.append(((s,str(c)),g.time_h.values,g.release_pct.values))
    with Pool(min(8,os.cpu_count() or 1)) as p: out=[r for r in p.map(work,jobs,chunksize=4) if r]
    R=pd.DataFrame(out); R.to_csv(BENCH/"r2_weight.csv",index=False)
    for s,g in R.groupby("source"):
        dom=g.w_best>=0.9
        print(f"\n{s}: {len(g)} curves")
        print(f"  median R2 of AICc winner {g.r2_best.median():.4f}; R2 > 0.99: {(g.r2_best>0.99).mean():.1%}; > 0.95: {(g.r2_best>0.95).mean():.1%}")
        print(f"  among curves without a dominant model (n={(~dom).sum()}): R2 > 0.99 in {(g.r2_best[~dom]>0.99).mean():.1%}, > 0.95 in {(g.r2_best[~dom]>0.95).mean():.1%}")
        print(f"  median number of models with R2 > 0.99: {g.n_r2_above_099.median():.0f}; >= 3 models above 0.99: {(g.n_r2_above_099>=3).mean():.1%}")
        print(f"  Spearman(R2 winner, weight) = {g[['r2_best','w_best']].corr('spearman').iloc[0,1]:.2f}")
