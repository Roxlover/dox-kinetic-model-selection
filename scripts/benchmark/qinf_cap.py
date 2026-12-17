"""Sensitivity of the benchmark to the Q_inf <= 100 % bound:  python scripts/benchmark/qinf_cap.py

Some digitised curves end above 100 % release, which a plateau model with Q_inf <= 100 % cannot reach.
All nine models are refitted with the upper bound lifted to 200 % and the selection is compared with the
standard fit. Output: reports/benchmark/qinf_cap.csv + printed summary."""
import os, sys, warnings
os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("OMP_NUM_THREADS","1")
import pandas as pd
from pathlib import Path
from multiprocessing import Pool
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import src.features.kinetics_v2 as K
BENCH=ROOT/"reports/benchmark"; CAP=200.0

_orig=K._build_specs
def _lifted(ps_m=0.43):
    specs=_orig(ps_m)
    for sp in specs.values():
        if sp.uses_qinf:
            def bounds(qm,old=sp.bounds):
                lo,hi=old(qm); return lo,[CAP]+list(hi[1:])
            sp.bounds=bounds
    return specs
K._build_specs=_lifted

def work(a):
    (s,c),tt,q=a
    tab,_=K.fit_curve(tt,q,0.43,list(K.MODEL_ORDER))
    tab=tab[tab.converged==True].sort_values("AICc"); top=tab.iloc[0]
    return dict(source=s,curve=c,best_lift=top.model,wmax_lift=top.weight,nsup_lift=int((tab.dAICc<=2).sum()))

if __name__=="__main__":
    D=pd.read_csv(BENCH/"benchmark_long.csv"); jobs=[]
    for (s,c),g in D.groupby(["source","curve"]):
        g=g[g.time_h>0].groupby("time_h",as_index=False).release_pct.mean().sort_values("time_h")
        if len(g)>=6: jobs.append(((s,str(c)),g.time_h.values,g.release_pct.values))
    with Pool(min(8,os.cpu_count() or 1)) as p: out=p.map(work,jobs,chunksize=4)
    S=pd.read_csv(BENCH/"benchmark_selection.csv"); S["curve"]=S.curve.astype(str)
    M=S.merge(pd.DataFrame(out),on=["source","curve"]); M.to_csv(BENCH/"qinf_cap.csv",index=False)
    for s,g in M.groupby("source"):
        for lab,h in (("all curves",g),("curves above 100 %",g[g.qmax>100])):
            if h.empty: continue
            print(f"{s}, {lab} (n={len(h)}): same winner {(h.best==h.best_lift).mean():.1%}; "
                  f"w>=0.9 {(h.wmax>=.9).mean():.1%} -> {(h.wmax_lift>=.9).mean():.1%}; "
                  f"Weibull wins {(h.best=='Weibull').mean():.1%} -> {(h.best_lift=='Weibull').mean():.1%}")
