"""Parametric-bootstrap check of every benchmark curve:  python scripts/benchmark/twin.py [--R 60] [--noise iid|ar1]
iid: Gaussian noise with the curve's residual SD.  ar1: AR(1) noise with the curve's own lag-1 residual
autocorrelation (clipped to [0, 0.95]) and the same marginal SD.
--truth best: the AICc-best fit is the truth (truth inside the candidate set; optimistic).
--truth avg : the Akaike-weighted average of all fits is the truth (a curve no single model reproduces exactly)."""
import os, sys, zlib, argparse
os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np, pandas as pd, warnings
from pathlib import Path
from multiprocessing import Pool
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.features.kinetics_v2 import fit_curve, MODEL_ORDER
from src.simulation.fastfit import rank_models
from src.simulation.robustness import make_noise
BENCH=ROOT/"reports/benchmark"
R=60
def seed_of(s,c):
    # stable across processes and runs (built-in hash() is salted per process)
    return zlib.crc32(f"{s}|{c}".encode())
def work(a):
    (s,c),tt,q,R,noise,truth=a
    rng=np.random.default_rng(seed_of(s,c))
    tab,fits=fit_curve(tt,q,0.43,list(MODEL_ORDER))
    tab=tab.sort_values("AICc"); b=tab.iloc[0]; f=fits[b.model]
    sig=np.sqrt(f.rss/max(len(q)-f.k_params,1))
    e=q-f.q_pred; rho=float(np.corrcoef(e[:-1],e[1:])[0,1]) if len(e)>2 and e.std()>0 else 0.0
    dw=float(np.sum(np.diff(e)**2)/np.sum(e**2)) if np.sum(e**2)>0 else np.nan
    rho_sim=float(np.clip(np.nan_to_num(rho),0,0.95))
    mu=f.q_pred if truth=="best" else sum(r.weight*fits[r.model].q_pred for r in tab.itertuples())
    real=dict(wmax=b.weight,nsup=int((tab.dAICc<=2).sum()))
    hit=[];wm=[];ns=[]
    for _ in range(R):
        y=mu+(rng.normal(0,sig,len(q)) if noise=="iid" else make_noise("ar1",mu,sig,rng,rho_sim))
        names,aicc,w=rank_models(tt,y)
        o=np.argsort(aicc); hit.append(names[o[0]]==b.model); wm.append(w[o[0]]); ns.append(int((aicc-aicc.min()<=2).sum()))
    return dict(source=s,curve=c,n=len(q),truth=b.model,nsr=sig/q.max(),resid_rho1=rho,durbin_watson=dw,noise=noise,truth_kind=truth,
        real_wmax=real["wmax"],real_nsup=real["nsup"],sim_recovery=np.mean(hit),sim_wmax_med=np.median(wm),
        sim_p_wmax90=np.mean(np.array(wm)>=.9),sim_nsup_med=np.median(ns),sim_p_nsup3=np.mean(np.array(ns)>=3))
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--R",type=int,default=R)
    ap.add_argument("--noise",choices=["iid","ar1"],default="iid")
    ap.add_argument("--truth",choices=["best","avg"],default="best"); a=ap.parse_args()
    D=pd.read_csv(BENCH/"benchmark_long.csv"); jobs=[]
    for (s,c),g in D.groupby(["source","curve"]):
        g=g[g.time_h>0].groupby("time_h",as_index=False).release_pct.mean().sort_values("time_h")
        if len(g)>=6: jobs.append(((s,str(c)),g.time_h.values,g.release_pct.values,a.R,a.noise,a.truth))
    with Pool(min(8,os.cpu_count() or 1)) as p: out=p.map(work,jobs,chunksize=2)
    pd.DataFrame(out).to_csv(BENCH/("twin_results"+("" if a.noise=="iid" else f"_{a.noise}")+("" if a.truth=="best" else f"_truth{a.truth}")+".csv"),index=False); print("done",len(out))
