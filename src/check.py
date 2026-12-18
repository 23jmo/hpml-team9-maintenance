"""Independent checks of the recorded measurement and rollout files."""
import csv, json, hashlib, math
from experiment import OUT,MODES,SEEDS,B,H,UPDATES,configure,setup,collect,Pool,Lanes,buffers,optimize,torch,np

def main():
    configure()
    summary=json.loads((OUT/'summary.json').read_text())
    assert {(r['mode'],r['seed']) for r in summary['runs']}=={(m,s) for m in MODES for s in SEEDS}
    for r in summary['runs']:
        name=f"{r['mode']}-{r['seed']}"
        updates=[json.loads(line) for line in (OUT/(name+'.jsonl')).read_text().splitlines()]
        assert len(updates)==UPDATES and updates[-1]['steps']==B*H*UPDATES
        assert all(math.isfinite(u['loss']) and u['update']==i+1 for i,u in enumerate(updates))
        for k in ('env_s','inference_s','update_s','other_s'):
            assert abs(sum(u[k] for u in updates)-r[k])<1e-8
        assert abs(sum(r[k] for k in ('env_s','inference_s','update_s','other_s'))-r['train_s'])<1e-8
        with (OUT/(name+'-test.csv')).open() as f: rows=list(csv.DictReader(f))
        assert len({(x['case'],x['rep']) for x in rows})==len(rows)==46*32
        assert sum(int(x['success']) for x in rows)==r['test']['wins']
        assert abs(np.mean([float(x['ret']) for x in rows])-r['test']['ret'])<1e-9
        net,_,_=setup(r['seed']);net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True))
        assert all(torch.isfinite(p).all() for p in net.parameters())
        print(name, 'checked',len(updates),'updates and',len(rows),'test rows')
    hashes=[]
    for mode in MODES:
        net,opt,rng=setup(947); lanes=Pool(B) if mode=='workers' else Lanes(0,B,B)
        buf=buffers() if mode=='reuse' else None
        h=hashlib.sha256()
        for _ in range(3):
            b,_,_=collect(net,lanes,mode,rng,buf)
            for arr in (b[0],b[1],b[4],b[5],lanes.x): h.update(arr.tobytes())
            if mode=='reuse': assert b is buf
            optimize(net,opt,b,lanes.x)
        if mode=='workers':lanes.close()
        hashes.append(h.hexdigest());print(mode,hashes[-1])
    assert len(set(hashes))==1, '3-update trajectory mismatch; inspect numerical backend'
if __name__=='__main__': main()
