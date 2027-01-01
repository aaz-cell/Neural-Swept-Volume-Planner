"""C. Same curves, physical map vs explicit finite point sets, independent adjudication."""
from tasks12 import *
from bridge12 import query,ENGINES
from solid11 import bern
from fused11 import Fused
from protocol import write
import multiprocessing as mp
import os, sys

def local_candidates(g,body,c,t,dense):
    # Every translated center lies inside the Bernstein AABB on that segment.
    # Bound footprint rotation by an enclosing circle. Outside the expanded
    # AABB no point can be closer than the safety threshold.
    r=g.r
    b=bern(c,t)
    a=g.local(b[:,:,:2])
    R=np.linalg.norm(body,axis=1).max()
    lo=a.min(1);hi=a.max(1)
    n=1 if g.discs or not dense else max(1,int(np.ceil(r/.24)))
    eps=r/(2*n)*(1 if g.discs else np.sqrt(2))
    pts=[]
    for l,u in zip(lo,hi):
        rad=R+.090001+eps+r
        x,y=np.maximum(np.floor((l-rad)/r).astype(int),0)
        x1,y1=np.minimum(np.ceil((u+rad)/r).astype(int),g.a.shape[::-1])
        ij=np.argwhere(g.a[y:y1,x:x1])
        if len(ij):
            centers=(ij[:,::-1]+[x,y]+.5)*r
            offs=((np.indices((n,n)).reshape(2,-1).T+.5)/n-.5)*r
            pts.append((centers[:,None]+offs).reshape(-1,2))
    for dim in (0,1):
        for side in (0,g.size[dim]):
            if (abs(lo[:,dim]-side).min()>R+.09+r and abs(hi[:,dim]-side).min()>R+.09+r
                and not ((lo[:,dim]<=side)&(side<=hi[:,dim])).any()):continue
            v=np.arange(0.,g.size[1-dim]+r/n,r/n).clip(0,g.size[1-dim])
            xy=np.column_stack((np.full(len(v),side),v))
            pts.append(xy if dim==0 else xy[:,::-1])
    if not pts:return np.empty((0,2)),eps,n
    z=np.unique(np.vstack(pts),axis=0)
    lower=np.full(len(z),np.inf)
    for l,u in zip(lo,hi):
        lower=np.minimum(lower,np.linalg.norm(np.maximum(0.,np.maximum(l-z,z-u)),axis=1))
    z=z[lower<=R+.090001+eps]
    alpha=g.origin[2]
    co,si=np.cos(alpha),np.sin(alpha)
    return z@np.array([[co,si],[-si,co]])+g.origin[:2],eps,n

def fixed(g,m,sc,source,c,t):
    b=partition(sc[0])[0]
    tic=now()
    code,l,u,count=Fused(g).review_trajectory(b,c,t)
    ref=1000*(now()-tic)
    out=[]
    def add(engine,kind,detected,**kw):
        out.append(dict(uid=m['uid'],dataset=m['dataset'],source=source,engine=engine,scheme=kind,
                    actual=code,ref_ms=ref,output=detected,
                    false_pass=int(code=="witness" and detected=="ok"),
                    false_reject=int(code=="ok" and detected=="witness"),**kw))
    tic=now()
    s=Solid(b,g)
    z,w,h,_=s.check(c,t)
    add("MF11","solid",{0:"witness",1:"ok",-1:"unresolved",-2:"invalid"}[z],
        ms=(now()-tic)*1000,pairs=s.counts()["pairs"],lower=h[0],upper=h[1])
    for dense in (False,True):
        tic=now()
        points,eps,n=local_candidates(g,b,c,t,dense)
        prep=1000*(now()-tic)
        for engine in ENGINES:
            tic=now()
            try:
                v=query(engine,b,c,t,points)
                low=v[:,0].min(initial=np.inf)
                status="unresolved" if not np.isfinite(v).all() else (
                    "witness" if low<.09+(eps if dense else 0) else "ok")
            except ValueError:
                low=np.nan;status="invalid"
            add(engine,"subcells_pad" if dense else "centers",status,prep_ms=prep,
                ms=1000*(now()-tic)+prep,n_points=len(points),spacing=g.r/n,radius=eps,
                margin=eps if dense else 0.,numerical_min=low)
    return out

def run(job):
    path,split,rec,m=job
    name=path/"geometry"/(m["uid"]+".csv")
    if name.exists():return
    g,tasks=load(split,rec)
    sc=tasks[m["slot"]][1]
    rows=fixed(g,m,sc,"input",coeff(*sc[1:3]),sc[2])
    k=m["slot"]//5*5
    npz=path/split/"budget_35"/"0"/f"{rec['key']}_{k}.npz"
    with np.load(npz) as data:
        for a in ("B0","B1","B2","B3","B4","B5","B6"):
            key=f"{a}_{m['slot']}"
            if key+"_c" in data:rows+=fixed(g,m,sc,a,data[key+"_c"],data[key+"_t"])
    write(name,rows)

def main(path):
    # Selection by hash only, no access to outcomes.
    jobs=[]
    for split in ("original","hard"):
        ds=batches(split)
        cats=sorted({m["dataset"] for r in ds for m in r["tasks"]})
        for key in cats:
            items=[(path,split,r,m) for r in ds for m in r["tasks"] if m["dataset"]==key]
            jobs+=sorted(items,key=lambda a:hashlib.sha256(a[-1]["uid"].encode()).digest())[:5]
    dump(path/"geometry_selection.json",[m["uid"] for _,_,_,m in jobs])
    with mp.Pool(8) as pool:
        for i,_ in enumerate(pool.imap_unordered(run,jobs),1):
            if i%5==0:print("geometry",i,flush=True)
    rows=[r for f in sorted((path/"geometry").glob("*.csv")) for r in read(f)]
    from protocol import group
    summary=[]
    for key,a in group(rows,"engine","scheme").items():
        summary.append(dict(engine=key[0],scheme=key[1],n=len(a),ms=np.mean([float(r["ms"]) for r in a]),
            false_pass=sum(int(r["false_pass"]) for r in a),false_reject=sum(int(r["false_reject"]) for r in a),
            unsafe=sum(r["actual"]=="witness" for r in a),ref_unknown=sum(r["actual"]=="unresolved" for r in a),
            undecided=sum(r["output"] not in ("witness","ok") for r in a),
            hit=sum(r["actual"]==r["output"]=="witness" for r in a)))
    write(path/"geometry_summary.csv",summary)
    print(summary)
if __name__=="__main__": main(Path(sys.argv[1]))
