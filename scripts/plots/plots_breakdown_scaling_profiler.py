import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
names={f.name for f in fm.fontManager.ttflist}
FONT=next((n for n in ("IBM Plex Sans","Helvetica Neue","Helvetica","Arial") if n in names),"DejaVu Sans")
INK,MUTED,GRID="#161616","#525252","#E0E0E0"; BASE,OPT,LIGHT="#8D8D8D","#0F62FE","#78A9FF"
plt.rcParams.update({"font.family":FONT,"font.size":13,"text.color":INK,"axes.labelcolor":MUTED,"axes.edgecolor":GRID,"xtick.color":MUTED,"ytick.color":INK,
 "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"xtick.major.size":0,"ytick.major.size":0,"axes.grid":True,"grid.color":GRID,
 "grid.linewidth":0.8,"axes.axisbelow":True,"legend.frameon":False,"figure.dpi":200,"savefig.dpi":200})
B="results/bench/"; OUT="results/figures/presentation/"
# step-time breakdown at 16,384 incidents
rows={(r["variant"],r["envs"]):r for r in json.load(open(B+"ppo_speed.json"))["rows"]}
print(sorted(rows))
order=[("eager fp32","Eager, fp32"),("graph fp32","CUDA graph, fp32"),("eager bf16","Eager, bf16"),("graph bf16","CUDA graph, bf16")]
fig,ax=plt.subplots(figsize=(9.0,4.3)); y=np.arange(len(order))[::-1]
parts=[("sim_s","Simulator",BASE),("policy_s","Policy",LIGHT),("learn_s","Learning",OPT)]
left=np.zeros(len(order))
for key,lab,col in parts:
    v=np.array([rows[(k,16384)][key] for k,_ in order]); ax.barh(y,v,left=left,color=col,height=0.56,label=lab,edgecolor="white",linewidth=2); left+=v
for yi,t in zip(y,left): ax.text(t+0.15,yi,f"{t:.1f} s",va="center",ha="left")
ax.set_yticks(y); ax.set_yticklabels([l for _,l in order]); ax.grid(axis="y",visible=False); ax.set_xlim(0,left.max()*1.12)
ax.set_xlabel("Seconds per PPO update at 16,384 incidents"); ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=3)
fig.tight_layout(); fig.savefig(OUT+"plot_step_time_breakdown.png"); plt.close(fig)
# scaling curve
g=json.load(open(B+"graph.json"))["rows"]; t=json.load(open(B+"throughput.json"))["ladder"]
cpu=[(r["batch"],r["steps_per_s"]) for r in t if r["level"]=="vector cpu" and r.get("batch",0)>=1024]
fig,ax=plt.subplots(figsize=(7.6,4.5))
series=[("Batched on CPU",cpu,BASE),("GPU, eager",[(r["batch"],r["eager_steps_per_s"]) for r in g],LIGHT),("GPU, CUDA graph",[(r["batch"],r["graph_steps_per_s"]) for r in g],OPT)]
for lab,pts,col in series:
    xs,ys=zip(*pts); ax.plot(xs,ys,color=col,lw=2,marker="o",ms=7,markeredgecolor="white",markeredgewidth=1.5)
    ax.text(xs[-1]*1.18,ys[-1],lab,va="center",ha="left",color=INK)
ax.set_xscale("log",base=2); ax.set_yscale("log"); ax.set_xlim(700,262144*9)
ax.set_xticks([1024,4096,16384,65536,262144]); ax.set_xticklabels(["1,024","4,096","16,384","65,536","262,144"])
ax.set_xlabel("Incidents stepped at once"); ax.set_ylabel("Steps per second")
fig.tight_layout(); fig.savefig(OUT+"plot_scaling_curve.png"); plt.close(fig); print("ok")
# profiler view: kernel launches per eager simulator step, by operation (10 profiled steps)
import re
ops=[]
for l in open(B+"top_ops_cuda.txt"):
    m=re.match(r"\s*aten::(\S+)\s",l)
    if not m: continue
    c=l.split(); calls=int(c[-1]); avg=c[-2]
    us=float(avg[:-2])*(1000 if avg.endswith("ms") else 1)
    ops.append((m.group(1).strip("_"),calls/10,us))
sim=[o for o in ops if o[0] in ("bitwise_xor","mul","bitwise_and","rshift","where","index","add","bitwise_or","copy")]
sim.sort(key=lambda o:o[1])
fig,ax=plt.subplots(figsize=(7.6,4.5))
ax.barh([o[0] for o in sim],[o[1] for o in sim],color=OPT,height=0.58); ax.grid(axis="y",visible=False)
for i,o in enumerate(sim): ax.text(o[1]+15,i,f"{o[1]:,.0f} launches, {o[2]:.0f} µs each",va="center",ha="left",fontsize=11.5)
ax.set_xlim(0,max(o[1] for o in sim)*1.55); ax.set_xlabel("GPU operations launched in one profiled step, eager")
fig.tight_layout(); fig.savefig(OUT+"plot_profiler_kernels.png"); plt.close(fig); print(sum(o[1] for o in sim))
