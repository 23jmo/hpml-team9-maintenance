"""Separate instrumented replay. Not part of timed trials."""
from experiment import setup, configure, collect, optimize, B, Lanes, buffers, OUT, torch
import gzip, json

def main():
    configure();OUT.mkdir(exist_ok=True,parents=True)
    for mode in ('serial','reuse'):
        net,opt,rng=setup(947); lanes=Lanes(0,B,B); buf=buffers() if mode=='reuse' else None
        b,_,_=collect(net,lanes,mode,rng,buf);optimize(net,opt,b,lanes.x)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
            with torch.profiler.record_function(mode+'_collection'):
                b,_,_=collect(net,lanes,mode,rng,buf)
            with torch.profiler.record_function('gae_and_ppo'):
                optimize(net,opt,b,lanes.x)
        path=OUT/(mode+'-trace.json');prof.export_chrome_trace(str(path))
        obj=json.loads(path.read_text());obj.pop('traceName',None)
        with gzip.open(str(path)+'.gz','wt') as f: json.dump(obj,f,separators=(',',':'))
        path.unlink(); (OUT/(mode+'-operators.txt')).write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=30))
        print(mode,len(obj['traceEvents']),'events')
if __name__=='__main__': main()
