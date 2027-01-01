"""Single-window SVSDF soft rows. Never a permission to release a trajectory."""
import json,random
import numpy as np
from time import perf_counter as now
from solid11 import ENTITY,DIST,NX,NY,TIME,SEG,OX,OY
from repair11 import step,ms
from bridge12 import rows,query
from backend12 import targets
from tasks12 import ROOT
from functools import lru_cache
@lru_cache(None)
def decision():
    return json.loads((ROOT/"oracle/decision.json").read_text())

def legal(s,p):
    # Obstacle point in the closed physical solid or on a map side.
    a=s.origin[2];co,si=np.cos(a),np.sin(a)
    x=(p-s.origin[:2])@np.array([[co,-si],[si,co]])
    r=s.r
    if np.min(np.minimum(x,np.array(s.mask.shape[::-1])*r-x))<=1e-9:return True
    j,i=np.floor(x/r).astype(int)
    y,z=np.nonzero(s.mask[max(i-1,0):i+2,max(j-1,0):j+2])
    delta=np.abs(x-r*(np.c_[z+max(j-1,0),y+max(i-1,0)]+.5))
    return bool(np.any((np.linalg.norm(delta,axis=1) if s.discs else np.max(delta,axis=1))<=r*.5+1e-9))

def inject(engine,c,t,J,s,h,local,j,st,event):
    tic=now()
    p=targets(h[h[:,0]<0],2)
    valid=np.array([legal(s,x) for x in p],bool)
    event.update(points=p.tolist(),legal=valid.tolist())
    if valid.any():
        p=p[valid]
        try:
            begin=now()
            v=query(engine,s.body,c,t,p)
            st["sv_ms"]+=ms(begin)
            st["sv_batches"]+=1
            st["sv_points"]+=len(p)
            ok=np.isfinite(v).all(1)&(v[:,0]<0)&(np.abs(np.linalg.norm(v[:,2:],axis=1)-1)<.05)
            event.update(engine=engine,returned=np.where(np.isfinite(v),v,0.).tolist(),valid=ok.tolist())
            if ok.any():
                extra=rows(c,t,p[ok],v[ok])
                h=np.vstack((h,extra))
                event.update(extra=len(extra))
            else:event.update(fallback="no_usable_internal")
        except ValueError:
            st["invalid_api"]+=1
            event.update(fallback="upstream_error")
    else:event.update(fallback="no_legal_target")
    st["injection_ms"]+=ms(tic)
    return step(c,t,J,s,h,local,j=j)

class Policy:
    def __init__(self,a,seed):
        self.a=a
        self.seed=seed
        self.prev=None
        self.log=[]
        self.direction=None
        self.flip=False
    def __call__(self,c,t,J,s,h,local,j,st,deadline):
        start=now()
        spec=decision()
        depth=float(-h[:,0].min())
        loss=max(.09+depth,0.)
        stall=self.prev is not None and loss>.9*self.prev
        if self.log:self.log[-1].update(next_scan_change=self.prev-loss)
        self.prev=loss
        event=dict(j=j,depth=depth,stall=stall,reversal=self.flip)
        if depth>0 and 1000*(deadline-now())>4.:
            neg=h[h[:,0]<0]
            ids=neg[:,ENTITY].astype(int)
            u=neg[:,SEG]+neg[:,TIME]/t[neg[:,SEG].astype(int)]
            repeat=bool(((ids[:,None]==ids[None,:]) & (abs(u[:,None]-u[None,:])>1.)).any())
            normals=neg[:,NX:NY+1]
            conflict=bool(np.min(normals@normals.T)<-.65)
            event.update(repeat=repeat,conflict=conflict)
            score=(depth>.18 or repeat or conflict or stall or self.flip)
            trigger={"H1":True,"H2":stall,"H3":score,
                     "H4":random.Random(self.seed+775*j).random()<spec["p"]}[self.a]
            event.update(eligible=1,trigger=bool(trigger))
        else:
            trigger=False
            event.update(eligible=0,trigger=False,fallback="shallow_or_low_budget")
        st["decision_ms"]+=ms(start)
        if trigger:
            z,a=inject(spec["engine"],c,t,J,s,h,local,j,st,event)
        else:z,a=step(c,t,J,s,h,local,j=j)
        d=(z[1:,0]-c[1:,0])*[1.,1.,s.radius]
        self.flip=bool(self.direction is not None and (self.direction*d).sum()<-.6*np.linalg.norm(d)*np.linalg.norm(self.direction))
        self.direction=d
        event.update(norm=float(a["step_norm"]),delta=d.tolist(),pred=float(a["pred"]))
        self.log.append(event)
        return z,a
