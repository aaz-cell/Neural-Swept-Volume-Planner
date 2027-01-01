"""Offline-only replay of time-law changes that the online checker declined.

Never substitutes an offline certificate for an online result.
"""
import json,sys,os
from time import perf_counter
from collections import Counter
import numpy as np
import inputs13
from switchback13 import STORE
from stats13 import source
from first13 import rows,write
from retime13 import adapt,provider
from audit13 import quality
from protocol import partition
from solid11 import Solid
import ablate_clock13

def declined():
    root=source('switchback')
    data=rows(root,'confirm')
    report=[]
    for rec in inputs13.batches('confirm'):
        uid=rec['tasks'][0]['uid']
        pair=data[uid]
        logged=pair['QRT']
        if not (pair['QX']['success'] and logged['reason']=='unresolved' and logged.get('retime_changed')):continue
        g,[(m,sc)]=inputs13.load('confirm',rec)
        body=partition(sc[0])[0]
        saved=[]
        def lift(p,t0,retime=True):
            info=dict(retime_ms=0.)
            ans=adapt(p,t0,np.linalg.norm(body,axis=1).max(),info,float('inf'),retime)
            if ans is not None and info.get('retime_changed'):saved.append((*ans,info))
            return ans
        outcome,_=provider(lift,quality=True)(g,sc,sc[0],'gate',500.)
        if not saved:raise RuntimeError(uid)
        c,t,info=saved[-1]
        solid=Solid(body,g)
        probe=quality(g,sc,c,t)
        match=all(abs(info[k]-logged[k])<1e-8 for k in ('retime_after_xy','retime_after_yaw','retime_before_xy','retime_before_yaw'))
        report.append(dict(uid=uid,from_log=logged['reason'],offline_replay=outcome['reason'],match_jet_costs=match,
                           original_solid=solid.check(c,t)[0],deep_solid=solid.check(c,t,depth=20)[0],
                           **{k:v for k,v in probe.items() if k!='verify_ms'}))
    write(STORE/'declined.csv',report)
    print([(r['uid'],r['match_jet_costs'],r['original_solid'],r['deep_solid'],r['recheck_ok']) for r in report])
if __name__=='__main__':
    inputs13.STORE=STORE
    os.sched_setaffinity(0,[ablate_clock13.CPU])
    declined()
    ablate_clock13.main(source('switchback'))
