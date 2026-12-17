"""Validation figure: does the simulation predict what happens in published data?
    python scripts/benchmark/plot_validation.py   -> reports/figures/validation_published_curves.png
A: observed vs simulated share of curves with a dominant winner (w >= 0.9), study-clustered 95 % CIs.
B: Bao curves truncated at 60 % release - winners move to the models the plateau simulation predicts.
C: R² of the AICc winner against its Akaike weight - a high R² does not mean the model is identified (needs r2_weight.py)."""
import pandas as pd, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; BENCH=ROOT/"reports/benchmark"; FIG=ROOT/"reports/figures"; FIG.mkdir(parents=True, exist_ok=True)

G=pd.read_csv(BENCH/"grouped_bootstrap.csv").set_index(["source","metric"])
K=pd.read_csv(BENCH/"kp60_selection.csv"); K=K[K.source=="Bao2025"]

fig,ax=plt.subplots(1,3,figsize=(16,4.4),gridspec_kw=dict(width_ratios=[1,1.4,1.1]))
grey,blue="#9a9a9a","#2a6fdb"
for i,(src,lab) in enumerate([("Bao2025","Bao 2025\n314 curves, 109 studies"),("Heredia2022","Heredia 2022\n33 curves, 16 studies")]):
    for j,(m,name,col) in enumerate([("share_wmax_ge_0.9","observed",grey),("twin_sim_p_wmax90","predicted by simulation",blue)]):
        r=G.loc[(src,m)]; x=i+(j-0.5)*0.32
        ax[0].bar(x,100*r.estimate,0.3,color=col,label=name if i==0 else None)
        ax[0].errorbar(x,100*r.estimate,yerr=[[100*(r.estimate-r.ci_low_cluster)],[100*(r.ci_high_cluster-r.estimate)]],color="k",capsize=3,lw=1)
        ax[0].text(x,100*r.ci_high_cluster+1.5,f"{100*r.estimate:.0f}%",ha="center",fontsize=9)
ax[0].set_xticks([0,1]); ax[0].set_xticklabels(["Bao\n314 curves","Heredia\n33 curves"])
ax[0].set_ylabel("dominant model, w ≥ 0.9 (%)"); ax[0].set_ylim(0,65)
ax[0].set_title("A  Simulation close to observed for Bao,\noverconfident for Heredia",fontsize=10,loc="left")
ax[0].legend(fontsize=8,frameon=False,loc="upper right")

order=["Weibull","Korsmeyer-Peppas","Zero-order","Higuchi","Peppas-Sahlin","First-order","Hixson-Crowell","Gompertz","Baker-Lonsdale"]
full=K.best.value_counts(normalize=True).reindex(order).fillna(0)*100
trunc=K.best_trunc.value_counts(normalize=True).reindex(order).fillna(0)*100
y=np.arange(len(order))
ax[1].barh(y-0.2,full,0.38,color=grey,label="whole curve")
ax[1].barh(y+0.2,trunc,0.38,color=blue,label="only the part ≤ 60 % release")
for yy,a,b in zip(y,full,trunc):
    ax[1].text(max(a,b)+0.8,yy,f"{a:.0f} → {b:.0f}",va="center",fontsize=8)
ax[1].set_yticks(y); ax[1].set_yticklabels(order,fontsize=9); ax[1].invert_yaxis()
ax[1].set_xlabel("share of curves where the model wins (%)"); ax[1].set_xlim(0,48)
same=(K.best==K.best_trunc).mean()*100
ax[1].set_title(f"B  {len(K)} Bao curves cut at 60 %: winner changes in {100-same:.0f} %,\nwith shifts in line with the plateau simulation",fontsize=10,loc="left")
ax[1].legend(fontsize=8,frameon=False,loc="lower right")
RW=pd.read_csv(BENCH/"r2_weight.csv")
for src,col,lab in [("Bao2025",grey,"Bao 2025"),("Heredia2022","#e07b39","Heredia 2022")]:
    g=RW[RW.source==src]; ax[2].scatter(g.r2_best.clip(lower=0.9),g.w_best,s=12,alpha=.6,color=col,label=lab,edgecolor="none")
ax[2].axhline(0.9,color="k",ls=":",lw=1); ax[2].axvline(0.95,color="k",ls=":",lw=1)
hi=(RW.r2_best>0.95)&(RW.w_best<0.9)
ax[2].text(0.952,0.30,f"$R^2$ > 0.95 but w < 0.9:\n{hi.sum()} of {len(RW)} curves ({100*hi.mean():.0f} %)",fontsize=8,va="bottom",bbox=dict(fc="white",ec="none",alpha=.85))
ax[2].set_xlim(0.9,1.0); ax[2].set_ylim(0,1.02)
ax[2].set_xlabel("$R^2$ of the AICc winner"); ax[2].set_ylabel("Akaike weight of the winner")
ax[2].set_title("C  High $R^2$ with unresolved selection",fontsize=10,loc="left"); ax[2].legend(fontsize=8,frameon=True,loc="lower left")
for a in ax: a.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG/"validation_published_curves.png",dpi=200); plt.close()
print("saved", FIG/"validation_published_curves.png")
