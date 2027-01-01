"""Separate prospective replication for the stop timing ablation, never a model selector.

Run as a separate process. Only the confirm directory of this process has an
independent input store. All identifiers start with switchback and all hashes
and run paths differ from those of the original preregistered experiment.
"""
from pathlib import Path
import sys, json, multiprocessing as mp
import numpy as np
import inputs13 as inp
from generate13 import task_record, Grid, grid_fields, store_npz, check_ref
from decision13 import immutable
from bench13 import start, OUT, sha
from stats13 import generate, source
from verify13 import verify
from timing13 import Policy, Retime
from lift11 import lift
from maps2 import canonical

STORE=OUT/'switchback'
ROOT=STORE/'confirm'
BASE=1360000
ARMS=dict(B3=None,B4=None,C1=None,QX=Policy(mode='high',penalty=.0003,only_gate=True),QRT=Retime(True))
def scene(i):
    rng=np.random.default_rng(BASE+i)
    pitch=(.25,.5)[i%2]*rng.uniform(.97,1.03)
    h=int(np.ceil(7/pitch))
    x,y=np.meshgrid(np.arange(-h,h+1)*pitch,np.arange(-h,h+1)*pitch)
    sign=rng.choice((-1,1))
    a=np.zeros_like(x,dtype=bool)
    for k in (-1,1):
        # First wall rises from below, opposite wall descends from above, or mirrored.
        a |= (abs(x-k*rng.uniform(2.1,2.6))<=rng.uniform(.28,.54)) & (-k*sign*y<=rng.uniform(.4,1.38))
    a |= (abs(y)>5.25)&(rng.random(a.shape)<.3)
    g=Grid(a,pitch,[-(h+.5)*pitch,-(h+.5)*pitch,0.]).setup()
    name=('rect','long','U','L','comb')[i%5]
    p=np.array([[-5.,0.,0.],[-5.,3.*sign,0.],[0.,3.*sign,0.],
                [0.,-3.*sign,0.],[5.,-3.*sign,0.],[5.,0.,0.]])
    p[:,2]=np.linspace(*rng.uniform(-1,1,2),len(p))
    q=np.linspace(p[0],p[-1],6)
    q[1:-1,1:]+=rng.uniform(-.3,.3,(4,2))
    t=np.full(5,rng.uniform(9.,11.))
    sc=(name,q,t,g.cloud(q))
    # Independent stop-to-stop path; keep its own segment times with the same horizon.
    c,u=lift(p,t,retime=False)
    assert abs(t.sum()-u.sum())<1.e-7
    reason=check_ref(g,(name,q,u,sc[3]),c)
    root=ROOT
    rec_path=root/f'batch{i}.json'
    fields=grid_fields(g)
    uid=f'switchback.{BASE+i}'
    m=task_record(fields,g,sc,0,uid=uid,seed=BASE+i,map=uid,dataset='switchback',
        resolution=g.r,reference_reason=reason,reference_ok=int(reason=='ok'))
    rec=dict(key=i,tasks=[m],sha=store_npz(root/f'map{i}.npz',**fields),
             ref_sha=store_npz(root/f'ref{i}.npz',c=c,t=u))
    immutable(rec_path,rec)
    return rec

def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    immutable(STORE/'hypothesis.json',dict(stage='after timing, no tuning',n=500,first=BASE,
            source=sha(__file__),original=sha(OUT/'protocol.json'),timing=sha(source('timing')/'protocol.json'),
            arms=list(ARMS),budget=35,repetitions=3,primary=0,group='one D4-distinct scene per seed',
            test='QRT vs QX. Report both jerk ratios, success 95% lower >= -1pp, time, P95, 110mm. QRT vs B4 secondary. No pooled comparisons.'))
    with mp.Pool(6) as pool:
        records=pool.map(scene,range(500))
    seen=set()
    for rec in records:
        g,items=inp.load('confirm',rec)
        seen.add(canonical(g.a))
    assert len(seen)==500
    immutable(inp.manifest('confirm'),records)
    print('locked',len(seen),sha(inp.manifest('confirm')),sum(r['tasks'][0]['reference_ok'] for r in records),'witnesses')

def main():
    # Reuse the same typed loader in this process with a distinct root and hash.
    inp.STORE=STORE
    if sys.argv[1:]==['audit']:
        verify(source('switchback'))
        return
    prepare()
    if sys.argv[1:]==['prepare']:return
    result=start('switchback',['confirm'],ARMS,[35],3,
        ('timing13.py','retime13.py','smooth13.py','audit13.py','schedule13.py','generate13.py','switchback13.py'),
        dict(hypothesis=sha(STORE/'hypothesis.json'),input_root=str(ROOT)))
    verify(result)
    generate(['switchback'],STORE/'stats')

if __name__=='__main__':main()
