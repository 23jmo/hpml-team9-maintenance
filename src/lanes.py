"""Deterministic lane-local reset streams. Only observations enter the model."""
import numpy as np
from simulator import Env, scenario, DIM

class Lanes:
    def __init__(self, lo, hi, stride):
        self.seeds = list(range(lo, hi))
        self.stride = stride
        self.envs = [self.reset(i) for i in range(hi-lo)]
        self.x = np.stack([e.obs() for e in self.envs])
        self.r = np.empty(hi-lo, np.float32)
        self.d = np.empty_like(self.r)

    def reset(self, i):
        seed = self.seeds[i]
        self.seeds[i] += self.stride
        return Env(scenario('train',seed))

    def step(self, actions):
        for i, e in enumerate(self.envs):
            x, self.r[i], done, _ = e.step(actions[i])
            self.d[i] = done
            if done:
                self.envs[i] = self.reset(i)
                x = self.envs[i].obs()
            self.x[i] = x
        return self.x,self.r,self.d

def serve(pipe, lo, hi, stride):
    with pipe:
        lanes = Lanes(lo,hi,stride)
        pipe.send(lanes.x)
        while True:
            actions = pipe.recv()
            if actions is None: return
            pipe.send(lanes.step(actions))

class Pool:
    def __init__(self, size):
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        self.pipes, self.procs = [], []
        self.parts = (slice(0,size//2),slice(size//2,size))
        for part in self.parts:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=serve,args=(child,part.start,part.stop,size),daemon=True)
            proc.start(); child.close()
            self.pipes.append(parent); self.procs.append(proc)
        self.x = np.concatenate([p.recv() for p in self.pipes])
        self.r = np.empty(size,np.float32); self.d = np.empty_like(self.r)

    def step(self, actions):
        for p,sl in zip(self.pipes,self.parts): p.send(actions[sl])
        for p,sl in zip(self.pipes,self.parts): self.x[sl],self.r[sl],self.d[sl] = p.recv()
        return self.x,self.r,self.d

    def close(self):
        for p in self.pipes: p.send(None); p.close()
        for proc in self.procs:
            proc.join(10)
            if proc.exitcode != 0: raise RuntimeError('worker failed')
