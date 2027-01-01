"""Immutable, materialized problems. No hidden reference reaches an online method."""
from pathlib import Path
import hashlib, io, json
import numpy as np
from protocol import Grid, atomic, dump, sha, coeff, partition, read
from replay12 import cases, validate
from time import perf_counter as now
from solid11 import Solid
from block import joints

ROOT = Path("results/mf12")
DATA = ROOT/"tasks"
KINDS = ["edge","opposing","deep","return","turn"]
SEEDS = {"pilot":120681,"hard":120697}
def challenge(kind,i,split):
    seed=SEEDS[split]+2000*KINDS.index(kind)+i
    rng=np.random.default_rng(seed)
    r=rng.uniform(.075,.109)
    a=np.zeros((128,128),bool)
    x=(np.arange(128)-64+.5)*r
    X,Y=np.meshgrid(x,x)
    name="rect"
    path=np.linspace(-2.6,2.6,9)
    ref=np.column_stack((path,np.zeros((9,2))))
    bias=rng.uniform(-.22,.22)
    sign=rng.choice([-1.,1.])
    bump=np.sin(np.linspace(0,np.pi,9))**2
    if kind=="edge":
        a=(abs(X-bias)<.32)&(Y>=.46)&(Y<1.5)
        delta=np.min(Y[a])-r/2-.30-.09+rng.uniform(.012,.083)
        q=ref.copy()
        q[:,1]+=delta*bump
    elif kind=="opposing":
        name="long"
        a=(np.abs(Y)>.414)&(abs(X)<1.95)
        q=ref.copy()
        delta=rng.uniform(.17,.45)
        q[:,1]+=sign*delta*bump*np.sin(path*3.0+bias)
        q[:,2]+=delta*bump*np.cos(path*3.0-bias)
    elif kind=="deep":
        a=(abs(X-bias)<rng.uniform(.19,.5))&(abs(Y-.93)<.37)
        delta=rng.uniform(.73,1.21)
        q=ref.copy()
        q[:,1]+=delta*bump
        q[:,2]+=sign*.53*bump
    elif kind=="return":
        a=(abs(X-bias)<.24)&(abs(Y)<.21)
        ref=np.array([[-2,-.8,0],[0,-.85,0],[1.65,-.78,0],[2,0,0],[1.65,.78,0],[0,.85,0],[-2,.8,0]],float)
        delta=rng.uniform(.72,1.02)
        q=ref.copy()
        q[[1,5],1]+=[delta,-delta]
        q[5,2]=.44*sign
    else:
        name=["L","U","comb"][i%3]
        angle=np.linspace(0,np.pi/2,9)
        ref=np.column_stack((2*np.sin(angle)-2,2-2*np.cos(angle),angle))
        # Inner corner and outer wall, turn around the inside corner.
        a=(np.hypot(X+2,Y-2)<.99)|(np.hypot(X+2,Y-2)>3.18)
        delta=rng.uniform(.68,1.07)
        q=ref.copy()
        q[:,:2]-=delta*bump[:,None]*np.c_[np.sin(angle),-np.cos(angle)]
        q[:,2]+=.73*sign*bump
    q[[0,-1]]=ref[[0,-1]]
    t=np.full(len(q)-1,3.4 if kind!="return" else 4.8)
    alpha=rng.uniform(-np.pi,np.pi)
    R=np.array([[np.cos(alpha),-np.sin(alpha)],[np.sin(alpha),np.cos(alpha)]])
    origin=rng.uniform(-8.,8.,size=2)
    for p in (q,ref):
        p[:,:2]=p[:,:2]@R.T+origin
        p[:,2]+=alpha
    g=Grid(a,r,[*(origin-R@np.full(2,64*r)),alpha]).setup()
    uid=f"{split}.{kind}.{seed}"
    sc=(name,q,t,g.cloud(q))
    witness=coeff(ref,t)
    record=dict(uid=uid,dataset=kind,map=uid,name=name,seed=seed,perturb=delta)
    res,p=validate(g,sc,witness,t,now(),1e5)
    record.update(reference_ok=int(p is not None),reference_reason=res["reason"])
    return record,g,sc,witness

def pack(split):
    path=DATA/split
    if (path/"manifest.json").exists():
        return
    if split in SEEDS:
        count=10 if split=="pilot" else 100
        def group():
            for k,kind in enumerate(KINDS):
                for i in range(count):
                    meta,g,sc,witness=challenge(kind,i,split)
                    yield k*count+i,g,[(meta,sc,witness)]
    else:
        def group():
            stream=cases() if split=="original" else __import__("clock11").dataset(split)
            for k,g,tasks in stream:
                if tasks:
                    yield k,g,[(m,s,None) for m,s in tasks if s is not None]
    manifest=[]
    for k,g,items in group():
        path.mkdir(exist_ok=True,parents=True)
        z=dict(a=g.a,r=g.r,origin=g.origin,discs=g.discs)
        refs={}
        rows=[]
        for j,(m,sc,ref) in enumerate(items):
            name,q,t,cloud=sc
            c=coeff(q,t)
            body=partition(name)[0]
            ends=joints(c,t)
            initial=Solid(body,g).check(c,t)[0]
            meta={key:str(m[key]) for key in ("uid","dataset","map","name")}
            meta.update(slot=j,initial_code=initial,n=len(t),seconds=float(t.sum()),
                        pva=np.stack([ends[1,0],ends[0,-1]]).tolist(),
                        curve_sha=hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest(),
                        body_sha=hashlib.sha256(body.tobytes()).hexdigest())
            if ref is not None:
                refs[str(j)]=ref
                meta.update({a:m[a] for a in ("seed","perturb","reference_ok","reference_reason")})
            z.update({f"{j}_{a}":x for a,x in zip("qto",(q,t,cloud))})
            rows.append(meta)
        for prefix,data in (("map",z),("ref",refs)):
            if data:
                f=io.BytesIO()
                np.savez_compressed(f,**data)
                atomic(path/f"{prefix}{k}.npz",f.getvalue())
        manifest.append(dict(key=k,sha=sha(path/f"map{k}.npz"),tasks=rows))
    assert split!="original" or sum(len(x["tasks"]) for x in manifest)==3050
    dump(path/"manifest.json",manifest)
    print(split,len(manifest),sum(len(x["tasks"]) for x in manifest),flush=True)

def batches(split):
    return json.loads((DATA/split/"manifest.json").read_text())

def load(split,rec):
    p=DATA/split/("map%s.npz"%rec["key"])
    if sha(p)!=rec["sha"]:raise ValueError(p)
    with np.load(p,allow_pickle=False) as z:
        g=Grid(z["a"],float(z["r"]),z["origin"],bool(z["discs"])).setup()
        tasks=[(m,(m["name"],*(z[f"{m['slot']}_{a}"] for a in "qto"))) for m in rec["tasks"]]
    return g,tasks

if __name__=="__main__":
    import sys
    for split in sys.argv[1:]:pack(split)
