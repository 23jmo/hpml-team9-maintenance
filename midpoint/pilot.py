"""Small Nov 22 CPU pilot. Run from this directory; see README.md."""
import time
START=time.perf_counter()
import hashlib, json, os, platform, sys
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from simulator import Env, DIM, scenario, scripted

B,H,UPDATES = 16,32,32
EVAL_N,MODEL_SEED = 128,947
clock=time.perf_counter

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(DIM,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor,self.critic = nn.Linear(64,24),nn.Linear(64,1)
    def forward(self,x):
        z=self.body(x)
        return self.actor(z),self.critic(z).squeeze(-1)

class Stream:
    def __init__(self,base):
        self.next_seed=base
        self.envs=[self.fresh() for _ in range(B)]
        self.x=np.stack([e.obs() for e in self.envs])
    def fresh(self):
        seed=self.next_seed
        self.next_seed+=1
        return Env(scenario('train',seed))

@torch.no_grad()
def collect(net,stream,mode,rng):
    """Exactly one difference between modes: grouped vs per-row MLP forward."""
    X=np.empty((H,B,DIM),np.float32)
    A=np.empty((H,B),np.int64)
    L,V,R,D=(np.empty((H,B),np.float32) for _ in range(4))
    inference=env_time=0.
    for t in range(H):
        X[t]=stream.x
        xt=torch.from_numpy(X[t]); tick=clock()
        if mode=='serial':
            pairs=[net(row) for row in xt.split(1)]
            logits,vals=map(torch.cat,zip(*pairs))
        else:
            logits,vals=net(xt)
        inference+=clock()-tick
        # Common inverse-CDF sampling keeps random draws independent of call shape.
        p=logits.softmax(-1).numpy()
        A[t]=np.minimum(23,(p.cumsum(1)<rng.random((B,1))).sum(1))
        L[t]=logits.log_softmax(-1)[np.arange(B),A[t]].numpy(); V[t]=vals.numpy()
        tick=clock()
        for i,e in enumerate(stream.envs):
            x,r,d,_=e.step(A[t,i]); R[t,i]=r; D[t,i]=d
            if d:
                stream.envs[i]=stream.fresh(); x=stream.envs[i].obs()
            stream.x[i]=x
        env_time+=clock()-tick
    return (X,A,L,V,R,D),inference,env_time

@torch.no_grad()
def evaluate(policy):
    # RNG independent of scenario generation; same uniforms for each policy/step.
    draws=np.random.default_rng(18021).random((EVAL_N,20))
    rows=[]
    for i in range(EVAL_N):
        seed=1_000_000+i; e=Env(scenario('val',seed)); x=e.obs(); ret=invalid=0
        while not e.done:
            if policy=='random': a=int(draws[i,e.t]*24)
            elif policy=='scripted': a=scripted(x)
            elif policy=='blind_sweep': a=12+round(float(x[0])*20)%12
            else:
                logits,_=policy(torch.from_numpy(x)[None])
                a=min(23,int((logits.softmax(-1).cumsum(-1)<draws[i,e.t]).sum()))
            x,r,_,info=e.step(a); ret+=r; invalid+=info['invalid']
        rows.append((seed,info['success'],ret,invalid,e.t))
    ns=sum(r[1] for r in rows); steps=sum(r[4] for r in rows)
    return dict(episodes=len(rows),successes=ns,success_rate=ns/len(rows),mean_return=np.mean([r[2] for r in rows]),
                invalid_action_rate=sum(r[3] for r in rows)/steps,actions_per_success=(sum(r[4] for r in rows if r[1])/ns if ns else None),
                rows=rows)

def optimize(net,opt,rollout,next_obs):
    X,A,L,V,R,D=map(torch.from_numpy,rollout)
    with torch.no_grad():
        _,vnext=net(torch.from_numpy(next_obs))
        adv=torch.zeros_like(R); carry=torch.zeros(B)
        for t in reversed(range(H)):
            mask=1-D[t]
            delta=R[t]+.99*vnext*mask-V[t]
            carry=delta+.99*.95*mask*carry; adv[t]=carry; vnext=V[t]
        targets=(V+adv).flatten(); adv=adv.flatten(); adv=(adv-adv.mean())/(adv.std()+1e-8)
    X=X.flatten(0,1); A=A.flatten(); L=L.flatten()
    for epoch in range(3):
        for idx in torch.randperm(B*H).split(128):
            logits,v=net(X[idx]); dist=Categorical(logits=logits)
            ratio=(dist.log_prob(A[idx])-L[idx]).exp()
            pg=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
            loss=pg+.5*(v-targets[idx]).square().mean()-.01*dist.entropy().mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5); opt.step()
    return float(loss.detach())

def benchmark(net):
    rows=[]
    for rep in range(-2,8):
        # Warmups use the exact same workload. Alternate order between pairs.
        pair=[]
        for mode in (('serial','batched') if rep%2==0 else ('batched','serial')):
            tick=clock(); stream=Stream(600_000); rng=np.random.default_rng(249)
            init=clock()-tick; tick=clock()
            buf,inf,env=collect(net,stream,mode,rng); total=clock()-tick
            # Outside timer: hash realized obs/action/reward/terminal + final obs.
            digest=hashlib.sha256(b''.join(a.tobytes() for a in (buf[0],buf[1],buf[4],buf[5],stream.x))).hexdigest()
            row=dict(rep=rep,mode=mode,seconds=total,setup_s=init,inference_s=inf,environment_s=env,
                     handling_other_s=total-inf-env,transitions_s=B*H/total,trajectory_sha256=digest)
            rows.append(row); pair.append(digest)
        assert pair[0]==pair[1], 'mismatched realized workload'
    med={m:median(r['seconds'] for r in rows if r['rep']>=0 and r['mode']==m) for m in ('serial','batched')}
    return dict(rows=rows,median_seconds=med,transitions_per_median_second={m:B*H/t for m,t in med.items()},
                speedup=med['serial']/med['batched'],warmups_per_mode=2,repetitions_per_mode=8)

def main():
    torch.manual_seed(MODEL_SEED); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    net=ActorCritic(); opt=torch.optim.Adam(net.parameters(),lr=.0005)
    rng=np.random.default_rng(737); stream=Stream(0)
    meta=dict(provenance='New pilot generated 2026-11-22, not prior team work',hardware=Path('hardware.log').read_text(),
              python=sys.version,executable=sys.executable,os=platform.platform(),torch=torch.__version__,numpy=np.__version__,
              backend='CPU eager PyTorch',dtype='float32',torch_build=torch.__config__.show(),
              ppo=dict(gamma=.99,gae_lambda=.95,clip=.2,lr=.0005,epochs=3,minibatch=128,entropy=.01,value_coefficient=.5,grad_clip=.5),
              threads={k:os.getenv(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS')},
              intraop=torch.get_num_threads(),interop=torch.get_num_interop_threads(),parameters=sum(p.numel() for p in net.parameters()),
              envs=B,horizon=H,transitions_per_update=B*H,updates=UPDATES,model_seed=MODEL_SEED,
              initialization_seconds_since_script_entry=clock()-START)
    quality={}; curve=[]; timing=[]
    for name,policy in [('random','random'),('scripted','scripted'),('blind_sweep','blind_sweep'),('untrained',net)]: quality[name]=evaluate(policy)
    for u in range(1,UPDATES+1):
        tick=clock(); buf,inf,env=collect(net,stream,'serial',rng); collected=clock()-tick
        tick=clock(); loss=optimize(net,opt,buf,stream.x); update=clock()-tick
        timing.append(dict(update=u,collection_s=collected,mlp_forward_s=inf,environment_s=env,handling_other_s=collected-inf-env,optimizer_gae_s=update,last_minibatch_loss=loss))
        if u%8==0:
            ev=evaluate(net); curve.append(dict(transitions=u*B*H,**{k:v for k,v in ev.items() if k!='rows'}))
            print('Validation',curve[-1],flush=True)
    quality['ppo_final']=ev
    bench=benchmark(net); torch.save(net.state_dict(),'ppo_final.pt')
    report=dict(metadata=meta,validation=quality,learning_curve=curve,training_updates=timing,
                training_scenario_seed_range_inclusive=[0,stream.next_seed-1],serial_training_loop_s=sum(r['collection_s']+r['optimizer_gae_s'] for r in timing),
                benchmark=bench,final_test='reserved; not evaluated',script_duration_s_before_json_write=clock()-START)
    Path('results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for key,ev in quality.items(): print(key,{k:v for k,v in ev.items() if k!='rows'})
    print('Collection',bench['median_seconds'],bench['transitions_per_median_second'],'speedup',bench['speedup'])
    print('Seconds',report['serial_training_loop_s'],report['script_duration_s_before_json_write'])
if __name__=='__main__': main()
