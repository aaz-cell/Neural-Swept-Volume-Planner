"""Map-blocked rotating method order. Per-core worker, one method at a time."""
from tasks12 import *
import sys,os,random,multiprocessing as mp
from backend12 import trial,ARMS
from bridge12 import native, optimizer, ENGINES
from protocol import write,SAFE
from repair11 import cfg
from dataclasses import asdict
from solid11 import response
from functools import partial
import itertools, time
HERE=Path(__file__).resolve().parent
CPUS=list(range(12,32))+list(range(40,52))
SEED=120731
def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def spec(stage):
    files=[HERE/f for f in ("run12.py","backend12.py","bridge12.py","tasks12.py")]
    if stage=="hybrid":files.extend([HERE/"demand12.py",ROOT/"oracle/decision.json"])
    files+=sorted(ROOT.glob("*/libmf12_*.so"))
    return dict(base="602e6b693749c4eb253996a768fe1fb641fd1ed6",stage=stage,
        hashes={str(p.relative_to(Path.cwd()) if p.is_absolute() else p):sha(p) for p in files},
        upstream={k:os.popen(f"git -C results/mf12/vendor/{k} rev-parse HEAD").read().strip() for k in ENGINES},
        inputs={d:sha(DATA/d/"manifest.json") for d in ["pilot","original","hard"]},
        hard="Independent seed challenge. Fixed map and witness before evaluation; only sc given to solver.",
        confirm="hard",pilot="pilot",history="original",threads=1,cpus=CPUS,seed=SEED,rounds=3,
        budgets=[35,10,20,50,100,0],diagnostic="0=finite iteration limits, emergency clock 1e6 ms",
        position_angle_pva_s=1.e-7,limits=[1.25,2.1,1.55,4.5],clearance=SAFE,
        support="exact polynomial evaluation using global time, no fitting; anchored knot changes only for B4-B6",
        callback=dict(max_points=5,max_evaluations=10,steps=4,spacing=.04),
        settings=[{k:v for k,v in asdict(cfg(name)).items() if k!="quota"} for name in ("fast_base","fast_bridge")],
        primary=["B2-B1","B2-B0","B4-B6","B4-B5"] if stage=="benchmark" else ["H3-H0","H3-H1","H3-H2","H3-H4"],
        criteria="95% paired map percentile bootstrap, 5000 draws. MF11 lower >=-1pp, mean -30%, P95 -20%. H3 hard >=3pp and CI>0; original lower>=-1pp; P95<=35ms. First round primary, never union.")
def lock(stage):
    d=spec(stage)
    assert len([p for p in d["hashes"] if p.endswith(".so")])==4
    raw=(json.dumps(d,sort_keys=True,indent=2)+"\n").encode()
    h=hashlib.sha256(raw).hexdigest()
    path=ROOT/"runs"/stage/h[:12]
    path.mkdir(parents=True,exist_ok=True)
    p=path/"protocol.json"
    if p.exists():assert p.read_bytes()==raw
    else:
        atomic(p,raw)
        atomic(path/"protocol.sha256",(h+"  protocol.json\n").encode())
    print(path,h,flush=True)
    return path

def warm():
    start=now()
    for e in ENGINES:native(e);optimizer(e)
    g,[(m,sc)]=load("pilot",batches("pilot")[0])
    for a in ARMS:trial(a,g,sc,1000.)
    return (now()-start)*1000

def work(item,stage,home,cap,repeat,arms):
    split,rec,offset,tasks=item
    f=home/split/f"budget_{cap}"/str(repeat)/f"{rec['key']}_{offset}"
    if f.with_suffix(".json").exists():return
    tic=now()
    g,batch=load(split,rec)
    init_ms=(now()-tic)*1000
    rows=[];archive={}
    for m,sc in batch[offset:offset+tasks]:
        uid=m["uid"]
        token=int(hashlib.sha256(uid.encode()).hexdigest()[:8],16)
        order=list(arms)
        random.Random(token+SEED+repeat).shuffle(order)
        for pos,a in enumerate(order):
            hook=None
            if stage=="hybrid" and a!="H0":
                from demand12 import Policy
                hook=Policy(a,token+SEED+repeat)
            response.cache_clear()
            r,p=trial(a,g,sc,cap or 1.e6,hook)
            r.update(uid=uid,method=a,dataset=m["dataset"],map=str(m["map"]),split=split,shape=sc[0],budget=cap,
                     order=pos,repeat=repeat,cpu=min(os.sched_getaffinity(0)),seed=token+SEED+repeat,slot=m["slot"],
                     initial_sha=m["curve_sha"],batch=rec["key"],map_load_ms=init_ms)
            if hook is not None:r["trigger"]=hook.log
            if p is not None:
                c,t=p.coefficients,p.durations
                r["coef_sha"]=hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest()
                idx=f"{a}_{m['slot']}"
                archive[idx+"_c"]=c
                archive[idx+"_t"]=t
            rows.append(r)
            if r.get("wrong"): 
                dump(f.with_suffix(".alert"),json.loads(json.dumps(r,default=clean)))
                raise RuntimeError(("audit disagreement",uid,a))
    buf=io.BytesIO()
    np.savez(buf,**archive)
    atomic(f.with_suffix(".npz"),buf.getvalue())
    atomic(f.with_suffix(".json"),json.dumps(rows,default=clean,allow_nan=False).encode())
def startcpu(q):
    cpu=q.get()
    os.sched_setaffinity(0,[cpu])
    if os.getenv("OMP_NUM_THREADS")!="1":raise ValueError("thread environment")
    print("warm",cpu,round(warm(),2),flush=True)

def run(stage,splits,caps,reps,workers):
    arms=ARMS if stage=="benchmark" else ["H"+str(i) for i in range(5)]
    home=lock(stage)
    q=mp.Queue()
    assert 0<workers<=len(CPUS)
    for cpu in CPUS[:workers]:q.put(cpu)
    with mp.Pool(workers,initializer=startcpu,initargs=(q,)) as pool:
        for cap,rep,split in itertools.product(caps,range(reps),splits):
            jobs=[(split,r,k,5) for r in batches(split) for k in range(0,len(r["tasks"]),5)]
            fn=partial(work,stage=stage,home=home,cap=cap,repeat=rep,arms=arms)
            tic=now()
            for i,_ in enumerate(pool.imap_unordered(fn,jobs),1):
                if i%100==0 or i==len(jobs):
                    print(split,cap,rep,i,len(jobs),round(now()-tic,1),flush=True)
if __name__=="__main__":
    run(sys.argv[1],sys.argv[2].split(","),list(map(int,sys.argv[3].split(","))),int(sys.argv[4]),int(sys.argv[5]))
