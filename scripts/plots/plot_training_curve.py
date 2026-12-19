import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
names={f.name for f in fm.fontManager.ttflist}
FONT=next((n for n in ("IBM Plex Sans","Helvetica Neue","Helvetica","Arial") if n in names),"DejaVu Sans")
INK,MUTED,GRID="#161616","#525252","#E0E0E0"; BASE,OPT="#8D8D8D","#0F62FE"
plt.rcParams.update({"font.family":FONT,"font.size":13,"text.color":INK,"axes.labelcolor":MUTED,"axes.edgecolor":GRID,"xtick.color":MUTED,"ytick.color":INK,
 "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"xtick.major.size":0,"ytick.major.size":0,"axes.grid":True,"grid.color":GRID,
 "grid.linewidth":0.8,"axes.axisbelow":True,"legend.frameon":False,"figure.dpi":200,"savefig.dpi":200})
A="results/ppo_quality/"; OUT="results/figures/presentation/"
fig,ax=plt.subplots(figsize=(8.4,4.4)); ends={}
for var,col,lab in (("fp32",BASE,"Eager, fp32"),("fast",OPT,"CUDA graph, bf16, compiled")):
    curves=[]
    for s in ("","-s1","-s2"):
        rows=[json.loads(l) for l in open(A+f"ppo-quality-{var}{s}/train.jsonl")]
        t=np.cumsum([r["update_s"] for r in rows])/60
        pts=[(t[i],r["eval"]["online_boutique"]["return"]) for i,r in enumerate(rows) if "eval" in r]
        curves.append(pts); xs,ys=zip(*pts); ax.plot(xs,ys,color=col,lw=1,alpha=0.45)
    mx=np.mean([[p[0] for p in c] for c in curves],axis=0); my=np.mean([[p[1] for p in c] for c in curves],axis=0)
    ax.plot(mx,my,color=col,lw=2.5,marker="o",ms=7,markeredgecolor="white",markeredgewidth=1.5)
    ax.text(mx[-1]+0.4,my[-1],lab,va="center",ha="left"); ends[var]=(mx[-1],my[-1]); print(var, [round(x,1) for x in mx], [round(y,3) for y in my])
ax.set_xlabel("Training time in minutes"); ax.set_ylabel("Validation return"); ax.set_xlim(0,ends["fp32"][0]*1.32)
fig.tight_layout(); fig.savefig(OUT+"plot_training_curve.png"); plt.close(fig)
