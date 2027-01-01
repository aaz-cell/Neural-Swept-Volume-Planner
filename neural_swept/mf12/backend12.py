"""Matched-support experiment. Only the correction callback is replaced in B0/B1/B5/B6."""
import numpy as np
from functools import partial
from collections import Counter
from time import perf_counter as now
from bridge12 import ENGINES, query, rows, optimize, adjoint
from solid11 import OX,OY,SEG,ENTITY,TIME,DIST
from exchange11 import plan
from repair11 import step, ms
from common11 import common
from oneclock11 import execute
from reference11 import search,SPEC
from controlled11 import backend, PROVIDERS, Fused
from veto11 import control as review

ARMS="B0 B1 B2 B3 B4 B5 B6".split()
def targets(h,limit):
    # Physical obstacle witnesses, fixed throughout one inner minimization.
    out=[]
    for r in h[h[:,DIST].argsort()]:
        p=r[OX:OY+1]
        if r[ENTITY]==-10 or not np.isfinite(p).all():continue
        if all((p[0]-x)**2+(p[1]-y)**2>.04**2 for x,y in out):
            out.append(tuple(p))
        if len(out)==limit:break
    return np.array(out).reshape(-1,2)

def official(engine,c,t,J,s,h,conf,deadline,record,limit=5,iterations=4):
    """Regularised nonlinear subproblem on fixed obstacle witnesses.
    x is scaled (m,m,R*rad), y(x)=r*tanh(x); the real upstream routines
    handle the full time interval. A complete region check follows any proposal.
    """
    tic=now()
    p=targets(h,limit)
    n=len(t)-1
    x=np.zeros(n*3)
    box=np.repeat(np.minimum(conf.trust,.075*np.minimum(t[:-1],t[1:])**2),3)
    weight=np.array([1.,1.,s.radius])
    record["point_ms"]+=ms(tic)
    best=[float("inf"),None,0]
    calls=0
    def objective(v):
        nonlocal calls
        if now()>=deadline or calls>=10:
            return 1e9,np.zeros_like(v)
        calls+=1
        y=np.tanh(v)
        z=box*y
        candidate=c+J@(z.reshape(n,3)/weight)
        tick=now()
        out=query(engine,s.body,candidate,t,p)
        record["sv_ms"]+=ms(tick)
        record["sv_batches"]+=1
        record["sv_points"]+=len(p)
        record["sv_negative"]+=int((out[:,0]<0).sum())
        contacts=rows(candidate,t,p,out)
        G=adjoint(contacts,J,s.radius)
        d=np.maximum(0,conf.target-out[:,0])
        value=.5*(conf.reg*(z@z)+d@d)
        grad=(conf.reg*z-d@G)*box*(1-y*y)
        if value<best[0]:
            best[:]=value,z.copy(),int(np.count_nonzero(d))
        return value,grad
    code=-999
    if len(p):
        tick=now()
        try:code=optimize(engine,x,objective,iterations)
        except (ValueError,ArithmeticError):
            record["invalid_api"]+=1
            best[1]=None
        record["opt_ms"]+=ms(tick)
        record["opt_calls"]+=1
        record["last_rc"]=int(code)
    z=best[1] if best[1] is not None else np.zeros_like(x)
    return c+J@(z.reshape(n,3)/weight),dict(active=best[2],inner=calls,rows=len(p),step_norm=np.linalg.norm(z))

def trial(arm,g,sc,budget,hook=None):
    """Every arm enters oneclock11. No wrapper validation on top of joint."""
    st=Counter()
    start=now()
    deadline=start+budget*.001
    def solve(g,task,name,method,cap):
        if arm in ("B2","B4","H0"):
            return common(g,task,name,"gate" if arm=="B4" else "base",cap)
        if arm=="B3":
            return common(g,task,name,"base",cap,
                fixed_backend=partial(search,method="wide",seed=SPEC["draw_seeds"][0]))
        def correction(c,t,J,s,h,local,j):
            if hook is not None:
                return hook(c,t,J,s,h,local,j,st,deadline)
            return official(ENGINES[int(arm[1])%5],c,t,J,s,h,local,deadline,st)
        if arm in ("B5","B6"):
            # Keep fast_bridge (insertions at 2,5), portal, phase, memo and the common gate.
            class Adapted(Fused):
                reserve_correction=staticmethod(correction)
            PROVIDERS["mf12"]=Adapted
            try:return backend(g,task,name,"mf12",cap)
            finally:del PROVIDERS["mf12"]
        return common(g,task,name,"base",cap,
                      fixed_backend=partial(plan,correction=correction))
    r,p=execute(g,sc,sc[0],arm,budget,verification="joint",backend=solve)
    dt=ms(start)
    r.update(st)
    r.update(ms=dt,over=max(0.,dt-budget))
    if dt>budget:
        p=None
        r.update(success=0,reason="timeout")
    if p is not None:
        review(g,sc,sc[0],arm,r,p)
        if not r["success"]:p=None
    assert bool(r["success"])==(p is not None)
    return r,p
