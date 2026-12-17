"""Study-clustered bootstrap of the benchmark summaries:  python scripts/benchmark/grouped_bootstrap.py [--B 2000]

Curves from the same publication are not independent (same lab, method, sampling grid), so
confidence intervals resample whole studies (DOI for Bao, reference number for Heredia).
A curve-level (naive) interval and a study-weighted estimate are reported for comparison."""
import argparse, numpy as np, pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BENCH=ROOT/"reports/benchmark"

METRICS={
    "share_wmax_ge_0.9":     lambda g: (g.wmax>=.9).mean(),
    "median_wmax":           lambda g: g.wmax.median(),
    "share_nsup_ge_3":       lambda g: (g.n_supported>=3).mean(),
    "share_aicc_eq_r2_best": lambda g: (g.best==g.best_R2).mean(),
    "share_best_weibull":    lambda g: (g.best=="Weibull").mean(),
    "twin_sim_p_wmax90":     lambda g: g.sim_p_wmax90.mean(),
    "twin_gap_sim_minus_real": lambda g: g.sim_p_wmax90.mean()-(g.wmax>=.9).mean(),
    "twin_sim_recovery_med": lambda g: g.sim_recovery.median(),
}

def load(twin="twin_results.csv"):
    S=pd.read_csv(BENCH/"benchmark_selection.csv"); T=pd.read_csv(BENCH/twin)
    for d in (S,T): d["curve"]=d.curve.astype(str)
    S["study"]=S.study.astype(str).str.strip().str.lower()
    return S.merge(T[["source","curve","sim_p_wmax90","sim_recovery"]],on=["source","curve"],how="left")

def boot(g,B,rng,cluster):
    keys=g.study.unique() if cluster else g.index.values
    parts={k:v for k,v in g.groupby("study")} if cluster else None
    out={m:[] for m in METRICS}
    for _ in range(B):
        pick=rng.choice(keys,size=len(keys),replace=True)
        s=pd.concat([parts[k] for k in pick]) if cluster else g.loc[pick]
        for m,f in METRICS.items(): out[m].append(f(s))
    return {m:np.nanpercentile(v,[2.5,97.5]) for m,v in out.items()}

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--B",type=int,default=2000); ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--twin",default="twin_results.csv",help="twin variant to merge (e.g. twin_results_truthavg.csv)")
    a=ap.parse_args(); D=load(a.twin); rows=[]
    for s,g in D.groupby("source"):
        g=g.reset_index(drop=True); rng=np.random.default_rng(a.seed)
        cl=boot(g,a.B,rng,True); nv=boot(g,a.B,rng,False)
        per_study=g.groupby("study")
        for m,f in METRICS.items():
            rows.append(dict(source=s,metric=m,curves=len(g),studies=g.study.nunique(),estimate=f(g),
                study_weighted=per_study.apply(f).mean(),
                ci_low_cluster=cl[m][0],ci_high_cluster=cl[m][1],ci_low_naive=nv[m][0],ci_high_naive=nv[m][1]))
    R=pd.DataFrame(rows); R.to_csv(BENCH/("grouped_bootstrap"+a.twin[len("twin_results"):]),index=False)
    pd.set_option("display.width",200); print(R.round(3).to_string(index=False))
