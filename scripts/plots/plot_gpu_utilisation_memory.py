import matplotlib, statistics as st, collections
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
names={f.name for f in fm.fontManager.ttflist}
FONT=next((n for n in ("IBM Plex Sans","Helvetica Neue","Helvetica","Arial") if n in names),"DejaVu Sans")
INK,MUTED,GRID="#161616","#525252","#E0E0E0"; BASE,OPT="#8D8D8D","#0F62FE"
plt.rcParams.update({"font.family":FONT,"font.size":13,"text.color":INK,"axes.labelcolor":MUTED,"axes.edgecolor":GRID,"xtick.color":INK,"ytick.color":MUTED,
 "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"xtick.major.size":0,"ytick.major.size":0,"axes.grid":True,"grid.color":GRID,
 "grid.linewidth":0.8,"axes.axisbelow":True,"figure.dpi":200,"savefig.dpi":200})
U="results/gpu_util/"; OUT="results/figures/presentation/"
# update phase: the last 20 updates of 131,072 transitions each, at the logged steady rate; two samples per second
win={"fp32":int(20*131072/16900*2), "fast":int(15*131072/83000*2)}
res={}
for n in ("fp32","fast"):
    util=[int(x) for x in open(U+n+".util.csv").read().split() if x.strip().isdigit()]
    tail=util[-(win[n]+4):-4]
    mem=collections.defaultdict(list)
    for l in open(U+n+".mem.csv"):
        p=l.replace(" ","").strip().split(",")
        if len(p)==2 and p[1].isdigit(): mem[p[0]].append(int(p[1]))
    own=[v for k,v in mem.items() if k not in ("1266","1637")][0]
    res[n]=(st.mean(tail), max(own)/1024); print(n, "window samples", len(tail), "mean util", round(st.mean(tail),1), "peak GiB", round(max(own)/1024,2))
fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.9)); labs=["Eager, fp32","CUDA graph,\nbf16, compiled"]; cols=[BASE,OPT]
for ax,idx,yl,fmt,top in ((a,0,"GPU utilisation during updates, %","{:.0f}%",100),(b,1,"Peak GPU memory of the PPO process, GB","{:.1f} GB",None)):
    vals=[res["fp32"][idx],res["fast"][idx]]; ax.bar(labs,vals,color=cols,width=0.55); ax.grid(axis="x",visible=False); ax.set_ylabel(yl,fontsize=11.5)
    ax.set_ylim(0,top or max(vals)*1.25)
    for i,v in enumerate(vals): ax.text(i,v+(top or max(vals))*0.02,fmt.format(v),ha="center",va="bottom")
fig.tight_layout(w_pad=3); fig.savefig(OUT+"plot_gpu_utilisation_memory.png"); plt.close(fig)
