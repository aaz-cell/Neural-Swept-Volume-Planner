"""Policies get only public inputs and the single online clock."""
from dataclasses import dataclass,asdict
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
from bench13 import start,OUT,sha
from first13 import rows,write
from time import perf_counter
import smooth13
from reserve_qp11 import backend,window,Fused,screen

def bucket(n,resolution):
    return ('fine' if resolution<.10 else 'regular')+('_long' if n>=10 else '_short')

@dataclass(frozen=True)
class Policy:
    soft: float=35.
    reserves: dict=None
    mode: str='default'
    target: float=.138
    penalty: float=0.
    only_gate: bool=False
    def first(self,g,sc,start,end,info):
        t=perf_counter()
        share=self.soft
        if self.reserves is not None:
            share=self.reserves[bucket(len(sc[2]),g.r)]['share']
        stop=start+(end-start)*(share/35.)
        f=smooth13.b3(self.target,self.penalty,deadline=stop)
        info.update(sub_ms=(stop-start)*1000,decision_ms=(perf_counter()-t)*1000)
        return f
    def second(self):
        if self.mode=='default' and self.penalty==0:return None
        if not self.penalty and self.mode in ('high','allow'):
            def gate(g,sc,name,arm,cap):
                return backend(g,sc,name,self.mode,cap)
            return gate
        class Adapt(Fused):
            reserve_correction=staticmethod(smooth13.b4(self.mode,self.penalty))
        def gate(g,sc,name,arm,cap):
            begin=perf_counter()
            blocked=screen(g,sc)[0]
            elapsed=(perf_counter()-begin)*1000
            if blocked or elapsed>=cap:
                return dict(success=0,reason='gate_cut' if blocked and elapsed<cap else 'timeout',
                          wrong=0,audit_ms=0.,pre_ms=elapsed,ms=elapsed),None
            r,p=window(g,sc,name,'axial',cap-elapsed,review=Adapt)
            elapsed2=(perf_counter()-begin)*1000
            r.update(pre_ms=elapsed,ms=elapsed2)
            if elapsed2>cap:
                r.update(success=0,reason='timeout')
                p=None
            return r,p
        return gate

def experiment(tag,splits,configs,caps=(35,),reps=1,extra=None):
    cfg={a:asdict(p) if p else None for a,p in configs.items()}
    if any(p and p.penalty for p in configs.values()):
        cfg['binary']=sha(smooth13.build())
        smooth13._native()
    cfg['analysis']=extra
    return start(tag,splits,configs,caps,reps,
        ('smooth13.py','jerk13.hpp','schedule13.py','generate13.py','audit13.py'),cfg)

def describe(path,split='dev'):
    tasks=rows(path,split)
    out=[]
    for a in sorted(next(iter(tasks.values()))):
        data=[v[a] for v in tasks.values()]
        t=[r['ms'] for r in data]
        entry=[r for r in data if r['fallback']]
        info=dict(arm=a,n=len(t),passed=sum(r['success'] for r in data),timeout=sum(r['reason']=='timeout' for r in data),
            ms=np.mean(t),p95=np.percentile(t,95),fallback=len(entry),rescue=sum(r['success'] for r in entry),
            late_b3=sum(r['success'] and not r['fallback'] and r['b3_ms']>r.get('sub_ms',100000) for r in data))
        out.append(info)
        print(split,a,*(round(x,3) for x in list(info.values())[1:]),flush=True)
    write(path/(split+'_summary.csv'),out)
    return out

def fixed():
    configs=dict.fromkeys(['B3','B4','C1'])
    configs.update({f'F{x}':Policy(x) for x in [6,10,14,18]})
    path=experiment('fixed',['dev'],configs,extra='choose fixed by most successes, then lowest P95, then mean; ties prefer simpler. C3 uses 90th percentile full B4 and minimum B3 share 6/35.')
    table=describe(path)
    best=min((r for r in table if r['arm'].startswith('F')),key=lambda r:(-r['passed'],r['p95'],r['ms']))
    buckets={}
    for v in rows(path,'dev').values():
        b=v['B4']
        buckets.setdefault(bucket(b['n'],b['resolution']),[]).append(b)
    reserves={}
    for k,b in buckets.items():
        q=float(np.percentile([r['ms'] for r in b],90))
        reserves[k]=dict(n=len(b),q90=q,share=float(np.clip(35-q,6,18)),
            joint_p90=float(np.percentile([r.get('veto_ms',0) for r in b if r['success']],90)))
    print(reserves)
    dst=path/'selection.json'
    decision=dict(reserves=reserves,soft=int(best['arm'][1:]),dev=sha(path/'protocol.json'))
    if dst.exists():assert json.loads(dst.read_text())==decision
    else:dst.write_text(json.dumps(decision,indent=2))
    return path
if __name__=='__main__':fixed()
