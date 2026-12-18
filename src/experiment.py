"""Run each timing trial in its own process. See README for the frozen protocol."""
import sys, time, resource, json, os, platform, hashlib
from pathlib import Path
from time import perf_counter as now
START=now()
import numpy as np
import torch
from simulator import BANK, Env, DIM, scripted
from lanes import Lanes, Pool
from ppo import B,H,ActorCritic,optimize

MODES=['serial','batch','reuse','workers']
SEEDS=[947,948,949]
UPDATES=256
THRESHOLD=.60
OUT=Path(os.environ.get('OUTPUT','results'))

def setup(seed):
    torch.manual_seed(seed)
    net=ActorCritic()
    return net,torch.optim.Adam(net.parameters(),lr=.0005),np.random.default_rng(seed+10000)

def buffers():
    return (np.empty((H,B,DIM),np.float32), np.empty((H,B),np.int64),
            *(np.empty((H,B),np.float32) for _ in range(4)))

@torch.no_grad()
def collect(net,lanes,mode,rng,buf=None):
    if buf is None: buf=buffers()
    X,A,L,V,R,D=buf
    inf=env=0.
    for t in range(H):
        X[t]=lanes.x
        x=torch.from_numpy(X[t]); tick=now()
        if mode=='serial':
            logits,v=map(torch.cat,zip(*(net(row) for row in x.split(1))))
        else: logits,v=net(x)
        inf+=now()-tick
        cdf=logits.softmax(-1).numpy().cumsum(1)
        A[t]=np.minimum(23,(cdf<rng.random((B,1))).sum(1))
        L[t]=logits.log_softmax(-1)[np.arange(B),A[t]].numpy(); V[t]=v.numpy()
        tick=now(); _,R[t],D[t]=lanes.step(A[t]); env+=now()-tick
    return buf,inf,env

@torch.no_grad()
def evaluate(net,split,repeats):
    # Full factorial within each split; repeated draws measure policy stochasticity.
    bank=sum(BANK[split],[])
    cases=bank*repeats
    envs=[Env(c) for c in cases]
    draw_seed={'val':1000000,'test':2000000}[split]
    draws=np.random.default_rng(draw_seed).random((len(cases),20))
    rows=[dict(case=i%len(bank),rep=i//len(bank),faults=len(c),ret=0.,invalid=0,writes=0) for i,c in enumerate(cases)]
    for t in range(20):
        ids=[i for i,e in enumerate(envs) if not e.done]
        if not ids: break
        x=np.stack([envs[i].obs() for i in ids])
        if net=='blind': acts=[12+t%12]*len(ids)
        elif net=='scripted': acts=[scripted(z) for z in x]
        elif net=='random': acts=(24*draws[ids,t]).astype(int)
        else:
            logits,_=net(torch.from_numpy(x))
            acts=np.minimum(23,(logits.softmax(-1).numpy().cumsum(1)<draws[ids,t,None]).sum(1))
        for i,a in zip(ids,acts):
            _,r,d,info=envs[i].step(int(a)); row=rows[i]
            row['ret']+=r;row['invalid']+=int(info['invalid']);row['writes']+=int(a>=12)
            if d: row.update(success=int(info['success']),steps=t+1)
    wins=[r for r in rows if r['success']]
    avg=lambda k: sum(r[k] for r in rows)/len(rows)
    return dict(n=len(rows),wins=len(wins),success=avg('success'),ret=avg('ret'),invalid=avg('invalid')/avg('steps'),
                actions=sum(r['steps'] for r in wins)/len(wins) if wins else None,writes=avg('writes')),rows

def rss(which):
    return resource.getrusage(which).ru_maxrss / (1024**2 if sys.platform=='darwin' else 1024)

def train(mode,seed,updates=UPDATES):
    prefix=OUT/f'{mode}-{seed}'
    # Untimed, disposable one-update warm-up. Cold worker launch is counted in init.
    start=now(); n,o,g=setup(1); dummy=Lanes(0,B,B)
    b,_,_=collect(n,dummy,'batch' if mode=='workers' else mode,g); optimize(n,o,b,dummy.x)
    del n,o,g,dummy,b
    warm=now()-start; start=now()
    net,opt,rng=setup(seed); reuse=buffers() if mode=='reuse' else None
    tick=now(); lanes=Pool(B) if mode=='workers' else Lanes(0,B,B)
    launch=now()-tick; init=now()-start
    curve=[]; records=[]; total=0.; val_s=0.
    with prefix.with_suffix('.jsonl').open('w',buffering=1) as log:
        for u in range(1,updates+1):
            start=now(); buf,inf,env=collect(net,lanes,mode,rng,reuse); middle=now()
            loss=optimize(net,opt,buf,lanes.x); end=now(); total+=end-start
            row=dict(update=u,steps=B*H*u,seconds=total,inference_s=inf,env_s=env,other_s=middle-start-inf-env,update_s=end-middle,loss=loss)
            if u%32==0 or u==updates:
                tick=now(); val,_=evaluate(net,'val',8); val_s+=now()-tick
                row['val']=val; curve.append(dict(steps=B*H*u,seconds=total,**val))
            records.append(row); print(json.dumps(row,allow_nan=False),file=log)
    if mode=='workers': lanes.close()
    torch.save(net.state_dict(),prefix.with_suffix('.pt'))
    sums={k:sum(r[k] for r in records) for k in ('inference_s','env_s','other_s','update_s')}
    result=dict(mode=mode,seed=seed,train_s=total,init_s=init,launch_s=launch,warm_s=warm,validation_s=val_s,
        rss_mib=rss(resource.RUSAGE_SELF),child_mib=rss(resource.RUSAGE_CHILDREN) if mode=='workers' else 0,
        curve=curve,**sums,seconds_to_threshold=next((r['seconds'] for r in curve if r['success']>=THRESHOLD),None),
        script_s=now()-START,torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),os=platform.platform())
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(mode,seed,'seconds',round(total,3),'val',round(curve[-1]['success'],4),flush=True)

def configure():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)

if __name__=='__main__':
    configure(); OUT.mkdir(parents=True,exist_ok=True)
    train(sys.argv[1],int(sys.argv[2]))
