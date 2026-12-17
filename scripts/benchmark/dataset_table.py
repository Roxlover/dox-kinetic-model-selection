"""Dataset tables for the manuscript:  python scripts/benchmark/dataset_table.py
    reports/benchmark/table1_datasets.csv   one row per data source (main text, Table 1)
    reports/benchmark/tableS1_studies.csv   one row per published study (Supplementary Table S1)
Drug and carrier columns are left empty: they need the original Bao 2025 / Heredia 2022 files."""
import sys
import numpy as np, pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.features.kinetics_v2 import fit_curve, load_release_long, MODEL_ORDER
BENCH=ROOT/"reports/benchmark"

L=pd.read_csv(BENCH/"benchmark_long.csv"); S=pd.read_csv(BENCH/"benchmark_selection.csv")
S=S.merge(L.groupby(["source","curve"]).time_h.max().rename("tmax_h").reset_index(),on=["source","curve"])

# case study: same quantities from the three pH series (t = 0 excluded, as in the fits)
C=load_release_long(ROOT/"data/interim/release_long_primary.csv"); rows=[]
for ph,g in C.groupby("pH"):
    g=g[g.time_h>0]; tab,_=fit_curve(g.time_h.values,g.release_pct.values,0.43,list(MODEL_ORDER))
    tab=tab[tab.converged==True].sort_values("AICc"); top=tab.iloc[0]
    rows.append(dict(source="This study",study=f"pH {ph}",curve=str(ph),n=len(g),best=top.model,wmax=top.weight,
                     n_supported=int((tab.dAICc<=2).sum()),qmax=g.release_pct.max(),tmax_h=g.time_h.max()))
S=pd.concat([S,pd.DataFrame(rows)],ignore_index=True)

def rng(x,f="{:.0f}"): return f"{f.format(x.median())} ({f.format(x.min())}–{f.format(x.max())})"
t1=[]
for src,g in S.groupby("source",sort=False):
    t1.append({"Source":src,"Studies":g.study.nunique(),"Curves":len(g),
               "Points per curve, median (range)":rng(g.n),
               "Duration h, median (range)":rng(g.tmax_h),
               "Max release %, median (range)":rng(g.qmax),
               "Curves with w ≥ 0.9 (%)":f"{100*(g.wmax>=.9).mean():.0f}",
               "Curves with ≥ 3 supported models (%)":f"{100*(g.n_supported>=3).mean():.0f}"})
pd.DataFrame(t1).to_csv(BENCH/"table1_datasets.csv",index=False)

pub=S[S.source!="This study"]
s1=(pub.groupby(["source","study"],sort=False)
       .agg(curves=("curve","size"),n_points=("n",lambda x:f"{x.min()}–{x.max()}" if x.min()!=x.max() else str(x.min())),
            duration_h=("tmax_h",lambda x:f"{x.max():.0f}"),max_release_pct=("qmax",lambda x:f"{x.median():.0f}"),
            aicc_winner=("best",lambda x:x.mode().iloc[0]),
            dominant_curves=("wmax",lambda x:f"{(x>=.9).sum()}/{len(x)}"))
       .reset_index())
s1.insert(0,"No",np.arange(1,len(s1)+1)); s1.insert(3,"drug",""); s1.insert(4,"carrier","")
s1.to_csv(BENCH/"tableS1_studies.csv",index=False)
print(pd.DataFrame(t1).to_string(index=False)); print(f"\nTable S1: {len(s1)} studies"); print(s1.head(5).to_string(index=False))
