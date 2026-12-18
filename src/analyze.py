"""Mechanical aggregation and checkpoint evaluation; no test-based selection."""
import csv, json, statistics as stats
from experiment import OUT,MODES,SEEDS,UPDATES,B,H,THRESHOLD,ActorCritic,setup,configure,evaluate,torch

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main():
    configure()
    runs=[json.loads((OUT/f'{m}-{s}.json').read_text()) for m in MODES for s in SEEDS]
    times={m:stats.median(r['train_s'] for r in runs if r['mode']==m) for m in MODES}
    quality={m:stats.mean(r['curve'][-1]['success'] for r in runs if r['mode']==m) for m in MODES}
    ok=[m for m in MODES[1:] if quality[m]>=quality['serial']-.02]
    chosen=min(ok or MODES[1:],key=times.get)
    write('selection.json',dict(selected=chosen,eligible=ok,median_loop_s=times,mean_final_validation=quality))
    print('Locked:',chosen,times,quality,flush=True)
    def test(model,name):
        metrics,rows=evaluate(model,'test',32)
        with (OUT/f'{name}-test.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
        return metrics
    controls={n:test(n,n) for n in ('blind','scripted','random')}
    controls['untrained']=test(setup(SEEDS[0])[0],'untrained')
    for r in runs:
        name=f"{r['mode']}-{r['seed']}"
        net=ActorCritic(); net.load_state_dict(torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True))
        r['test']=test(net,name); r['tag']='baseline' if r['mode']=='serial' else 'optimized'
        r['steps_per_s']=B*H*UPDATES/r['train_s']
    hardware='; '.join(l.strip() for l in (OUT/'hardware.txt').read_text().splitlines()[:4])
    meta=dict(hardware=hardware,updates=UPDATES,batch=B,horizon=H,threshold=THRESHOLD,device='cpu',dtype='float32',
        model='161-64-64 tanh, 24 policy logits and scalar value',parameters=sum(p.numel() for p in net.parameters()),
        gamma=.99,gae_lambda=.95,clip=.2,lr=.0005,epochs=3,minibatch=128,entropy=.01,value_coefficient=.5,grad_clip=.5)
    write('summary.json',dict(meta=meta,runs=runs,selected=chosen,controls=controls))
    print('Controls',controls)
    for r in runs: print(r['mode'],r['seed'],round(r['train_s'],3),r['test']['wins'],r['seconds_to_threshold'])
if __name__=='__main__': main()
