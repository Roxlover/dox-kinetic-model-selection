"""Korsmeyer-Peppas 60 % rule, as a sensitivity analysis:  python scripts/benchmark/kp60.py

Korsmeyer-Peppas (and Higuchi) are short-time solutions, valid for Mt/Minf <= 0.6. AICc must compare
models on the SAME data, so the rule cannot be applied to one model only: every curve that exceeds
60 % release is truncated to its points <= 60 % and ALL nine models are refitted. Curves left with
fewer than 6 points are dropped. Output: reports/benchmark/kp60_selection.csv + printed summary."""
import os, sys, warnings
os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.features.kinetics_v2 import fit_curve, MODEL_ORDER
BENCH=ROOT/"reports/benchmark"; LIMIT=60.0

def work(a):
    (s,c),tt,q=a
    keep=q<=LIMIT
    if keep.sum()<6: return None
    tab,_=fit_curve(tt[keep],q[keep],0.43,list(MODEL_ORDER))
    tab=tab[tab.converged==True].sort_values("AICc"); top=tab.iloc[0]
    return dict(source=s,curve=c,n_trunc=int(keep.sum()),best_trunc=top.model,wmax_trunc=top.weight,
                nsup_trunc=int((tab.dAICc<=2).sum()))

if __name__=="__main__":
    D=pd.read_csv(BENCH/"benchmark_long.csv"); jobs=[]
    for (s,c),g in D.groupby(["source","curve"]):
        g=g[g.time_h>0].groupby("time_h",as_index=False).release_pct.mean().sort_values("time_h")
        if len(g)>=6 and g.release_pct.max()>LIMIT: jobs.append(((s,str(c)),g.time_h.values,g.release_pct.values))
    with Pool(min(8,os.cpu_count() or 1)) as p: out=[r for r in p.map(work,jobs,chunksize=2) if r]
    T=pd.DataFrame(out); S=pd.read_csv(BENCH/"benchmark_selection.csv"); S["curve"]=S.curve.astype(str)
    M=S.merge(T,on=["source","curve"]); M.to_csv(BENCH/"kp60_selection.csv",index=False)
    print(f"curves above {LIMIT:.0f} %: {len(jobs)}; with >= 6 points left: {len(M)}")
    for s,g in M.groupby("source"):
        print(f"\n{s}: {len(g)} curves, median n {g.n.median():.0f} -> {g.n_trunc.median():.0f}")
        print(f"  same winner after truncation: {(g.best==g.best_trunc).mean():.1%}")
        print(f"  share w>=0.9: {(g.wmax>=.9).mean():.1%} -> {(g.wmax_trunc>=.9).mean():.1%}")
        print(f"  share >=3 supported: {(g.n_supported>=3).mean():.1%} -> {(g.nsup_trunc>=3).mean():.1%}")
        sh=pd.DataFrame({"full":g.best.value_counts(normalize=True),"truncated":g.best_trunc.value_counts(normalize=True)}).fillna(0)
        print((sh*100).round(1).sort_values("full",ascending=False).to_string())
