import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
names={f.name for f in fm.fontManager.ttflist}
FONT=next((n for n in ("IBM Plex Sans","Helvetica Neue","Helvetica","Arial") if n in names),"DejaVu Sans")
INK,MUTED,GRID="#161616","#525252","#E0E0E0"
BASE,OPT,LIGHT,OFF="#8D8D8D","#0F62FE","#78A9FF","#E0E0E0"
plt.rcParams.update({"font.family":FONT,"font.size":13,"text.color":INK,"axes.labelcolor":MUTED,"axes.edgecolor":GRID,
 "xtick.color":MUTED,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
 "xtick.major.size":0,"ytick.major.size":0,"axes.grid":True,"grid.color":GRID,"grid.linewidth":0.8,"axes.axisbelow":True,
 "legend.frameon":False,"figure.dpi":200,"savefig.dpi":200})
OUT="results/figures/presentation/"
def fmt(v):
    return f"{v:,.0f}" if v>=10 else f"{v:g}"
def hbar_log(labels,vals,colors,w,h,name,xlabel="Steps per second",legend=None):
    fig,ax=plt.subplots(figsize=(w,h))
    y=range(len(vals))[::-1]
    ax.barh(list(y),vals,color=colors,height=0.58)
    ax.set_xscale("log"); ax.set_yticks(list(y)); ax.set_yticklabels(labels)
    ax.grid(axis="y",visible=False); ax.set_xlabel(xlabel)
    ax.set_xlim(min(vals)/3,max(vals)*60)
    for yi,v in zip(y,vals): ax.text(v*1.25,yi,fmt(v),va="center",ha="left",color=INK)
    if legend:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c,label=l) for l,c in legend],loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2)
    fig.tight_layout(); fig.savefig(OUT+name); plt.close(fig)
# 1 baselines
hbar_log(["Real cluster","Reference simulator, 1 process","Reference simulator, 12 processes"],[0.033,5280,35136],[BASE]*3,7.4,2.2,"c1_baseline.png")
# 4 ladder
hbar_log(["Real cluster","Reference simulator, 1 process","Reference simulator, 12 processes","Batched on CPU","Batched on GPU, eager","Batched on GPU, CUDA graph"],
 [0.033,5280,35136,61280,2146556,2963215],[BASE]*3+[OPT]*3,7.6,4.4,"c4_ladder.png",legend=[("Baseline",BASE),("Optimized",OPT)])
# 2 speedup by batch
fig,ax=plt.subplots(figsize=(7.3,4.2))
b=["1,024","4,096","16,384","65,536","262,144"]; s=[7.9,7.5,6.6,4.1,1.4]
ax.bar(b,s,color=OPT,width=0.58); ax.grid(axis="x",visible=False)
ax.set_xlabel("Incidents stepped at once"); ax.set_ylabel("Speedup of CUDA graph over eager")
for i,v in enumerate(s): ax.text(i,v+0.15,f"{v}x",ha="center",va="bottom")
ax.set_ylim(0,9); fig.tight_layout(); fig.savefig(OUT+"c2_speedup.png"); plt.close(fig)
# 3 PPO variants
import numpy as np
fig,ax=plt.subplots(figsize=(9.0,4.3))
var=["Eager, fp32","CUDA graph, fp32","Eager, bf16","CUDA graph, bf16"]
d={"4,096 incidents":[19103,35577,25542,65018],"16,384 incidents":[35674,45007,61648,94978]}
x=np.arange(4); wd=0.36
for k,(lab,vals) in enumerate(d.items()):
    bars=ax.bar(x+(k-0.5)*(wd+0.03),vals,wd,color=[LIGHT,OPT][k],label=lab)
    for xi,v in zip(x+(k-0.5)*(wd+0.03),vals): ax.text(xi,v+1500,f"{v/1000:.0f}k",ha="center",va="bottom")
ax.set_xticks(x); ax.set_xticklabels(var); ax.grid(axis="x",visible=False)
ax.set_ylabel("PPO transitions per second"); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_:f"{v/1000:.0f}k"))
ax.set_ylim(0,108000); ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2); fig.tight_layout(); fig.savefig(OUT+"c3_ppo.png"); plt.close(fig)
# 5 fidelity
r=json.load(open("results_real/refit.json"))["results"]
lab={"change_points_at_target":"Change log points at the broken service","target_traffic_drop":"Traffic to the broken service drops","trace_gap":"Callers see slower responses than the service reports","target_down":"Broken service is reported down","entry_latency_ratio":"Front page latency rises","own_log":"Broken service's own logs","status":"Pod status","caller_error_rate":"Callers' error rate rises","entry_error_rate":"Front page error rate rises","alerts_jaccard":"Same alerts fire","caller_log":"Callers' logs show the errors"}
f=r["fitted"]["all"]["agreement"]; rp=r["replay"]["all"]["agreement"]
keys=sorted(lab,key=lambda k:f[k])
fig,ax=plt.subplots(figsize=(7.6,4.5))
for i,k in enumerate(keys):
    ax.plot([f[k],rp[k]],[i,i],color=GRID,lw=2,zorder=1)
ax.scatter([f[k] for k in keys],range(len(keys)),s=70,color=BASE,zorder=2,label="Fitted formulas")
ax.scatter([rp[k] for k in keys],range(len(keys)),s=70,color=OPT,zorder=2,label="Replay of real recordings")
ax.set_yticks(range(len(keys))); ax.set_yticklabels([lab[k] for k in keys],fontsize=11); ax.grid(axis="y",visible=False)
ax.set_xlim(0,1.04); ax.set_xlabel("Agreement with the real cluster"); ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,fontsize=11)
fig.tight_layout(); fig.savefig(OUT+"c5_fidelity.png"); plt.close(fig)
# 6 real cluster
fig,ax=plt.subplots(figsize=(8.0,3.6))
ag=["PPO policy","PPO control","Scripted baseline"]
own=[8,7,4]; other=[12,12,8]; wrong=[4,4,12]; y=[2,1,0]
ax.barh(y,own,color=OPT,height=0.55,label="Fixed by its own repair",edgecolor="white",linewidth=2)
ax.barh(y,other,left=own,color=LIGHT,height=0.55,label="Correct without a repair",edgecolor="white",linewidth=2)
ax.barh(y,wrong,left=[a+b for a,b in zip(own,other)],color=OFF,height=0.55,label="Not correct",edgecolor="white",linewidth=2)
for yi,a,b,c in zip(y,own,other,wrong):
    ax.text(a/2,yi,str(a),ha="center",va="center",color="white"); ax.text(a+b/2,yi,str(b),ha="center",va="center",color=INK); ax.text(a+b+c/2,yi,str(c),ha="center",va="center",color=MUTED)
ax.set_yticks(y); ax.set_yticklabels(ag); ax.grid(visible=False); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
ax.set_xlabel("Real incidents"); ax.legend(loc="upper center",bbox_to_anchor=(0.35,1.22),ncol=3,fontsize=11,columnspacing=1.0,handlelength=1.2)
fig.tight_layout(); fig.savefig(OUT+"c6_real.png"); plt.close(fig)
print(FONT)
