"""Offline paired continuations. Charge a shared prefix once per alternative.
State is taken immediately before its QP; use the same exchange suffix on all arms.
"""
from collections import Counter
from functools import partial
from dataclasses import replace
import io,sys
from backend12 import *
from tasks12 import *
from demand12 import inject,Policy
from repair11 import cfg
from solid11 import contacts
from protocol import write
from run12 import clean,warm

OUT=ROOT/"oracle"
class Captured(Exception):pass

def capture(g,sc,index):
    state={}
    def stop(c,t,J,s,h,conf,j,st,deadline):
        state[f"h{j}"]=h
        if j==index:
            state.update(c=c,t=t,J=J,s=s,h=h,local=conf,j=j,prefix=35.-1000*(deadline-now()))
            raise Captured
        return step(c,t,J,s,h,conf,j=j)
    try:trial("oracle",g,sc,35.,stop)
    except Captured:return state
    return None

def fork(g,sc,state,kind,equal_ms=0.):
    c,t,J,s,h,local,j,prefix=(state[k] for k in ("c","t","J","s","h","local","j","prefix"))
    event={};st=Counter()
    budget=max(1e-6,35.-prefix)
    def solve(grid,task,name,m,cap):
        def fixed(grid,task,config):
            started=now()
            if kind in ENGINES:
                v,_=inject(kind,c,t,J,s,h,local,j,st,event)
            else:
                v,_=step(c,t,J,s,h,local,j=j)
                if kind.startswith("matched"):
                    # Spend up to the measured SV overhead on ordinary repeated exchange.
                    tic=now()
                    for k in range(8):
                        if ms(tic)>=equal_ms or ms(started)>=cap:break
                        if s.check(v,t)[0]==1:break
                        hh=contacts(s,v,t,conf_band:=local.band,local.bins,local.neighbors,local.refine,local.merge)
                        if not len(hh):break
                        v,_=step(v,t,J,s,hh,local,j=j)
                        st["extra_steps"]+=1
                    st["extra_ms"]=ms(tic)
            rest=replace(config,cap=max(.0001,cap-ms(started)),steps=7-j)
            return plan(grid,task,rest,initial=v)
        return common(grid,task,name,"base",cap,fixed_backend=fixed)
    r,p=execute(g,sc,sc[0],kind,budget,verification="joint",backend=solve)
    if p is not None:review(g,sc,sc[0],kind,r,p)
    return dict(kind=kind,success=r["success"],ms=r["ms"]+prefix,prefix=prefix,reason=r["reason"],
                extra_budget=equal_ms,details=json.dumps(event),**st)
def main():
    warm()
    recs=[]
    for rec in batches("pilot"):
        g,[(m,sc)]=load("pilot",rec)
        uid=m["uid"]
        f=OUT/(uid+".json")
        if not f.exists():
            records=[]
            for j in [0,1]:
                state=capture(g,sc,j)
                if state is None:continue
                buf=io.BytesIO()
                np.savez(buf,**{k:v for k,v in state.items() if k not in ("s","local")})
                atomic(OUT/f"{uid}_{j}.npz",buf.getvalue())
                a=[fork(g,sc,state,k) for k in ("pure",*ENGINES)]
                for b in list(a[1:]):
                    a.append(fork(g,sc,state,"matched_"+b["kind"],b.get("injection_ms",0.)))
                for r in a:
                    r.update(uid=uid,dataset=m["dataset"],step=j,depth=-state["h"][:,0].min(),
                             upper=max(x["success"] for x in a[:3]))
                records.extend(a)
            dump(f,records)
        recs+=json.loads(f.read_text())
    write(OUT/"counterfactual.csv",recs)
    stats=[]
    for k in ("pure",*ENGINES,"matched_implicit","matched_realtime"):
        rr=[r for r in recs if r["kind"]==k]
        b=[r for r in recs if r["kind"]=="pure"]
        stats.append(dict(engine=k,n=len(rr),passed=sum(v["success"] for v in rr),
                rescued=sum(v["success"]>w["success"] for v,w in zip(rr,b)),
                lost=sum(v["success"]<w["success"] for v,w in zip(rr,b)),
                calls=sum(r.get("sv_batches",0) for r in rr),
                hindsight=sum(v["upper"] for v in rr),mean=np.mean([r["ms"] for r in rr])))
    print(stats,flush=True)
    write(OUT/"summary.csv",stats)
    engine=min(stats[1:3],key=lambda s:(-s["passed"],s["mean"]))["engine"]
    # Fit the random eligibility probability on the pilot only.
    probe=dict(engine=engine,p=.5)
    import demand12
    demand12.decision=lambda:probe
    events=[]
    for rec in batches("pilot"):
        g,[(m,sc)]=load("pilot",rec)
        pol=Policy("H3",0)
        trial("H3",g,sc,35,pol)
        events.extend(pol.log)
    n=sum(r["eligible"] for r in events)
    d=dict(engine=engine,p=sum(r["trigger"] for r in events)/max(n,1),eligible=n,
           eligibility="depth>0 and remaining>4ms",dev="pilot",task_count=50,hash=sha(OUT/"counterfactual.csv"))
    dest=OUT/"decision.json"
    if not dest.exists():dump(dest,d)
    print(d,flush=True)
if __name__=="__main__":main()
