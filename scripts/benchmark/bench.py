"""Benchmark on published release curves:  python scripts/benchmark/bench.py [--ext DIR]
--ext must contain  pone/pone.0264825.s002.docx  (Heredia 2022, S2)  and  bao/*/mp_dataset_initial.xlsx  (Bao 2025)."""
import sys, glob, argparse, numpy as np, pandas as pd, docx, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.features.kinetics_v2 import fit_curve, MODEL_ORDER
ap=argparse.ArgumentParser(); ap.add_argument("--ext",default=str(ROOT/"data/external")); a=ap.parse_args()
E=a.ext.rstrip("/\\")+"/"
BENCH=ROOT/"reports/benchmark"; BENCH.mkdir(parents=True,exist_ok=True)
# Heredia
t=docx.Document(E+"pone/pone.0264825.s002.docx").tables[0]
H=pd.DataFrame([[c.text.strip() for c in r.cells] for r in t.rows[1:]],columns=["id","t","q","best","ref"])
H=H[H.t.str.match(r"^[\d.]+$")&H.q.str.match(r"^[\d.]+$")]
H=pd.DataFrame(dict(source="Heredia2022",curve=H.id.astype(int).astype(str),time_h=H.t.astype(float),release_pct=H.q.astype(float),study=H.ref))
B=pd.read_excel(glob.glob(E+"bao/*/mp_dataset_initial.xlsx")[0])
B=pd.DataFrame(dict(source="Bao2025",curve=B["Formulation Index"].astype(str),time_h=B.Time*24,release_pct=B.Release*100,study=B.DOI))
D=pd.concat([H,B]); D.to_csv(BENCH/"benchmark_long.csv",index=False)
print(D.groupby("source").agg(rows=("curve","size"),curves=("curve","nunique"),studies=("study","nunique")))
out=[]
for (s,c),g in D.groupby(["source","curve"]):
    g=g.sort_values("time_h"); g=g[g.time_h>0].groupby("time_h",as_index=False).release_pct.mean()
    if len(g)<6: continue
    q=g.release_pct.values; tt=g.time_h.values
    try: tab,_=fit_curve(tt,q,0.43,list(MODEL_ORDER))
    except Exception as e: continue
    tab=tab[tab.converged==True] if "converged" in tab else tab
    tab=tab.sort_values("AICc"); 
    top=tab.iloc[0]; 
    out.append(dict(source=s,curve=c,n=len(g),best=top.model,wmax=top.weight,n_supported=int((tab.dAICc<=2).sum()),
        best_R2=tab.sort_values("R2").iloc[-1].model, qmax=q.max(), study=D[(D.source==s)&(D.curve==c)].study.iloc[0]))
R=pd.DataFrame(out); R.to_csv(BENCH/"benchmark_selection.csv",index=False)
print(len(R))
for s,g in R.groupby("source"):
    print("\n",s,len(g),"curves; median n",g.n.median())
    print(" best model share:\n",(g.best.value_counts(normalize=True)*100).round(1).to_string())
    print(" wmax median %.2f; share wmax>=0.9: %.0f%%; median #supported(ΔAICc≤2): %.0f; share >=3 supported: %.0f%%; share with R2-best==AICc-best: %.0f%%"%(
      g.wmax.median(),100*(g.wmax>=0.9).mean(),g.n_supported.median(),100*(g.n_supported>=3).mean(),100*(g.best==g.best_R2).mean()))
