"""Figures for the IEEE report, at single-column width. Run from the repository root."""
import json, collections, statistics as st, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Patch
INK,MUTED,GRID="#000000","#333333","#D0D0D0"; BASE,OPT,LIGHT,OFF="#8D8D8D","#0F62FE","#78A9FF","#E0E0E0"
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","DejaVu Serif"],"font.size":8,"axes.labelsize":8,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
 "legend.fontsize":7.5,"text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":MUTED,"axes.linewidth":0.6,"xtick.color":INK,"ytick.color":INK,
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"grid.linewidth":0.5,"axes.axisbelow":True,"legend.frameon":False,
 "xtick.major.size":2,"ytick.major.size":2,"savefig.bbox":"tight","savefig.pad_inches":0.02,"pdf.fonttype":42})
W=3.45; OUT="report/figs/"
def save(fig,name): fig.savefig(OUT+name+".pdf"); plt.close(fig)
# 1 ladder
lab=["Real cluster","Reference, 1 process","Reference, 12 processes","Batched, CPU","Batched, GPU, eager","Batched, GPU, CUDA graph"]
val=[0.033,5280,35136,61280,2146556,2963215]; col=[BASE]*3+[OPT]*3
fig,ax=plt.subplots(figsize=(W,1.9)); y=range(6)[::-1]; ax.barh(list(y),val,color=col,height=0.62); ax.set_xscale("log")
ax.set_yticks(list(y)); ax.set_yticklabels(lab); ax.grid(axis="y",visible=False); ax.set_xlim(0.01,3e8); ax.set_xlabel("Steps per second")
for yi,v in zip(y,val): ax.text(v*1.3,yi,f"{v:,.0f}" if v>1 else f"{v}",va="center",fontsize=7)
ax.legend(handles=[Patch(color=BASE,label="Baseline"),Patch(color=OPT,label="Optimized")],loc="lower center",bbox_to_anchor=(0.4,1.0),ncol=2,handlelength=1); save(fig,"ladder")
# 2 breakdown
rows={(r["variant"],r["envs"]):r for r in json.load(open("results/bench/ppo_speed.json"))["rows"]}
order=[("eager fp32","Eager, fp32"),("graph fp32","CUDA graph, fp32"),("eager bf16","Eager, bf16"),("graph bf16","CUDA graph, bf16")]
fig,ax=plt.subplots(figsize=(W,1.6)); y=np.arange(4)[::-1]; left=np.zeros(4)
for key,l,c in (("sim_s","Simulator",BASE),("policy_s","Policy",LIGHT),("learn_s","Learning",OPT)):
    v=np.array([rows[(k,16384)][key] for k,_ in order]); ax.barh(y,v,left=left,color=c,height=0.6,label=l,edgecolor="white",linewidth=0.8); left+=v
for yi,t in zip(y,left): ax.text(t+0.2,yi,f"{t:.1f} s",va="center",fontsize=7)
ax.set_yticks(y); ax.set_yticklabels([l for _,l in order]); ax.grid(axis="y",visible=False); ax.set_xlim(0,left.max()*1.15); ax.set_xlabel("Seconds per PPO update (16,384 incidents)")
ax.legend(loc="lower center",bbox_to_anchor=(0.45,1.0),ncol=3,handlelength=1,columnspacing=1); save(fig,"breakdown")
# 3 scaling
g=json.load(open("results/bench/graph.json"))["rows"]; t=json.load(open("results/bench/throughput.json"))["ladder"]
cpu=[(r["batch"],r["steps_per_s"]) for r in t if r["level"]=="vector cpu" and r.get("batch",0)>=1024]
fig,ax=plt.subplots(figsize=(W,2.1))
for l,pts,c,m in (("Batched, CPU",cpu,BASE,"s"),("GPU, eager",[(r["batch"],r["eager_steps_per_s"]) for r in g],LIGHT,"o"),("GPU, CUDA graph",[(r["batch"],r["graph_steps_per_s"]) for r in g],OPT,"o")):
    xs,ys=zip(*pts); ax.plot(xs,ys,color=c,lw=1.3,marker=m,ms=3.5,label=l)
ax.set_xscale("log",base=2); ax.set_yscale("log"); ax.set_xticks([1024,4096,16384,65536,262144]); ax.set_xticklabels(["1,024","4,096","16,384","65,536","262,144"])
ax.set_xlabel("Incidents stepped at once (batch size)"); ax.set_ylabel("Steps per second"); ax.legend(loc="lower right"); save(fig,"scaling")
# 4 training curve
fig,ax=plt.subplots(figsize=(W,2.0))
for var,c,l in (("fp32",BASE,"Eager, fp32"),("fast",OPT,"CUDA graph + bf16 + compile")):
    cs=[]
    for s in ("","-s1","-s2"):
        rr=[json.loads(x) for x in open(f"results/ppo_quality/ppo-quality-{var}{s}/train.jsonl")]; tt=np.cumsum([r["update_s"] for r in rr])/60
        p=[(tt[i],r["eval"]["online_boutique"]["return"]) for i,r in enumerate(rr) if "eval" in r]; cs.append(p); ax.plot(*zip(*p),color=c,lw=0.6,alpha=0.5)
    ax.plot(np.mean([[q[0] for q in p] for p in cs],0),np.mean([[q[1] for q in p] for p in cs],0),color=c,lw=1.5,marker="o",ms=3.5,label=l)
ax.set_xlabel("Training time (minutes)"); ax.set_ylabel("Validation return"); ax.legend(loc="lower center",bbox_to_anchor=(0.45,1.0),ncol=2,handlelength=1.5,columnspacing=1); save(fig,"training")
# 5 util + memory
res={}
for n,w in (("fp32",int(20*131072/16900*2)),("fast",int(15*131072/83000*2))):
    u=[int(x) for x in open(f"results/gpu_util/{n}.util.csv").read().split() if x.strip().isdigit()]; mem=collections.defaultdict(list)
    for l in open(f"results/gpu_util/{n}.mem.csv"):
        p=l.replace(" ","").strip().split(",")
        if len(p)==2 and p[1].isdigit(): mem[p[0]].append(int(p[1]))
    own=[v for k,v in mem.items() if k not in ("1266","1637")][0]; res[n]=(st.mean(u[-(w+4):-4]),max(own)/1024)
fig,(a,b)=plt.subplots(1,2,figsize=(W,1.6))
for ax,i,yl,f,top in ((a,0,"GPU utilization (%)","{:.0f}%",100),(b,1,"Peak GPU memory (GB)","{:.1f}",4.4)):
    v=[res["fp32"][i],res["fast"][i]]; ax.bar(["Eager\nfp32","Fast"],v,color=[BASE,OPT],width=0.55); ax.grid(axis="x",visible=False); ax.set_ylabel(yl); ax.set_ylim(0,top)
    for k,x in enumerate(v): ax.text(k,x+top*0.02,f.format(x),ha="center",fontsize=7)
fig.tight_layout(w_pad=1.5); save(fig,"util")
# 6 fidelity
r=json.load(open("results_real/refit.json"))["results"]; f=r["fitted"]["all"]["agreement"]; rp=r["replay"]["all"]["agreement"]
nm={"change_points_at_target":"Change log points at target","target_traffic_drop":"Traffic to target drops","trace_gap":"Caller-side latency gap","target_down":"Target reported down","entry_latency_ratio":"Front-end latency rises","own_log":"Target's own logs","status":"Pod status","caller_error_rate":"Callers' error rate rises","entry_error_rate":"Front-end error rate rises","alerts_jaccard":"Same alerts fire","caller_log":"Callers' logs show errors"}
ks=sorted(nm,key=lambda k:f[k]); fig,ax=plt.subplots(figsize=(W,2.4))
for i,k in enumerate(ks): ax.plot([f[k],rp[k]],[i,i],color=GRID,lw=1)
ax.scatter([f[k] for k in ks],range(11),s=14,color=BASE,zorder=3,label="Fitted formulas"); ax.scatter([rp[k] for k in ks],range(11),s=14,color=OPT,zorder=3,label="Replay")
ax.set_yticks(range(11)); ax.set_yticklabels([nm[k] for k in ks]); ax.grid(axis="y",visible=False); ax.set_xlim(0,1.03); ax.set_xlabel("Agreement with the real cluster")
ax.legend(loc="lower center",bbox_to_anchor=(0.3,1.0),ncol=2,handletextpad=0.2); save(fig,"fidelity")
# 7 real cluster
fig,ax=plt.subplots(figsize=(W,1.35)); ag=["PPO (ours)","PPO control","Scripted"]; own=[8,7,4]; oth=[12,12,8]; bad=[4,4,12]; y=[2,1,0]
ax.barh(y,own,color=OPT,height=0.6,label="Own repair",edgecolor="white"); ax.barh(y,oth,left=own,color=LIGHT,height=0.6,label="Correct, no repair",edgecolor="white")
ax.barh(y,bad,left=[a+b for a,b in zip(own,oth)],color=OFF,height=0.6,label="Not correct",edgecolor="white")
for yi,a,b,c in zip(y,own,oth,bad):
    ax.text(a/2,yi,a,ha="center",va="center",color="white",fontsize=7); ax.text(a+b/2,yi,b,ha="center",va="center",fontsize=7); ax.text(a+b+c/2,yi,c,ha="center",va="center",fontsize=7)
ax.set_yticks(y); ax.set_yticklabels(ag); ax.grid(visible=False); ax.set_xlabel("Real incidents"); ax.set_xlim(0,24)
ax.legend(loc="lower center",bbox_to_anchor=(0.4,1.0),ncol=3,handlelength=1,columnspacing=0.8); save(fig,"real")
print("figures written")
