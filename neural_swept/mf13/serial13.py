"""One caller-owned absolute clock. Online state never includes test metadata."""
import time
from functools import partial
from common11 import common
from oneclock11 import execute
from reference11 import search,SPEC
from veto11 import control
from solid11 import response
from protocol import SAFE

wide=partial(search,method='wide',seed=SPEC['draw_seeds'][0])
assert SAFE==.090 and SPEC['arms']['wide']==[-1,10,.138,0,.0006,.0001,80,4,10]
now=time.perf_counter

def expired():
    return dict(reason='timeout',success=0,wrong=0,audit_ms=0.),None

def attempt(g,sc,method,end,provider=None):
    """execute copies q and t. Geometry, cached point witnesses are read-only."""
    def solve(grid,task,name,arm,cap):
        left=min(cap,(end-now())*1000)
        if left<=0:return expired()
        if arm=='B3':
            return common(grid,task,name,'base',left,fixed_backend=provider or wide)
        if provider is not None:
            return provider(grid,task,name,arm,left)
        return common(grid,task,name,{'B2':'base','B4':'gate'}[arm],left)
    cap=(end-now())*1000
    if cap<=0:return expired()
    return execute(g,sc,sc[0],method,cap,verification='joint',backend=solve)

def serial(g,sc,end,start,config=None,runner=attempt):
    """Failing B3 and fresh B4 share only the immutable input and absolute deadline."""
    info={}
    prior=None
    if config is not None:
        prior=config.first(g,sc,start,end,info)
    begin=now()
    a,p=runner(g,sc,'B3',end,prior)
    stop=now()
    if a.get('wrong'):raise RuntimeError(('B3 disagreement',a))
    if p is not None or a['reason']=='endpoint' or stop>=end:
        return a,p,info,stop-begin,None,0.
    # Never give B4 a B3 iterate. Fixed support failure does not prove infeasibility.
    back=None if config is None else config.second()
    entry=now()
    if entry>=end:return a,None,info,stop-begin,None,0.
    b,p=runner(g,sc,'B4',end,back)
    return b,p,info,stop-begin,a,entry

def online(arm,g,sc,end,start,config):
    if arm in ('B2','B3','B4'):
        r,p=attempt(g,sc,arm,end)
        return r,p,{},now()-start if arm=='B3' else 0.,None,start if arm=='B4' else 0.
    if config is None and arm!='C1':raise KeyError(arm)
    if config is not None and config.only_gate:
        r,p=attempt(g,sc,'B4',end,config.second())
        return r,p,{},0.,None,start
    return serial(g,sc,end,start,config)

def run(arm,g,sc,budget,config=None):
    if budget<=0:raise ValueError(budget)
    response.cache_clear()
    start=now()
    end=start+budget*.001
    r,p,info,first,prior,entry=online(arm,g,sc,end,start,config)
    stop=now() # actual return of online(), including branch selection and every veto
    accepted=p is not None
    if bool(r['success'])!=accepted:raise RuntimeError('missing output')
    if stop>end:
        p=None
        r.update(success=0,reason='timeout')
    if r.get('wrong'):raise RuntimeError(('verification discrepancy',r))
    a=prior if prior is not None else r if first else {}
    requested=bool(first and not entry and not accepted and a['reason']!='endpoint')
    r.update(info)
    r.update(ms=1000*(stop-start),over=max(0.,1000*(stop-end)),late_result=int(accepted and stop>end),
             b3_ms=first*1000,b3_reason=a.get('reason',''),b3_raw=a.get('raw_reason',''),
             b3_exit=a.get('exit_code'),b3_hit=a.get('hit'),b3_steps=a.get('steps',0),
             b3_evals=a.get('inner',0),b3_queries=a.get('queries',0),b3_native_ms=a.get('trial_ms',0),
             b3_area_ms=a.get('area_ms',0),b4_enter=int(bool(entry)),b4_request=int(bool(prior) or requested),
             fallback=int(prior is not None),b4_left_ms=(end-entry)*1000 if entry else None,
             b4_ms=(stop-entry)*1000 if entry else 0.,
             b4_steps=r.get('steps',0) if entry else 0,
             switched_ms=(entry-start-first)*1000 if prior is not None else 0.,
             reconstructed=int(bool(r.get('inserted') or r.get('repair_front'))),
             total_steps=r.get('steps',0)+(prior or {}).get('steps',0),
             total_queries=r.get('queries',0)+(prior or {}).get('queries',0),
             online_ok=int(p is not None))
    if p is not None:
        before=now()
        control(g,sc,sc[0],arm,r,p)
        r['audit_ms']=(now()-before)*1000
        if not r['success']:p=None
    r['sync_ms']=r['ms']+r['audit_ms']
    r['sync_ok']=int(p is not None and r['sync_ms']<=budget)
    return r,p
