"""Actor-critic and PPO update from Team 9's midpoint implementation."""
import torch
from torch import nn
from torch.distributions import Categorical
from simulator import DIM
B,H=16,32

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(DIM,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor,self.critic = nn.Linear(64,24),nn.Linear(64,1)
    def forward(self,x):
        z=self.body(x)
        return self.actor(z),self.critic(z).squeeze(-1)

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

