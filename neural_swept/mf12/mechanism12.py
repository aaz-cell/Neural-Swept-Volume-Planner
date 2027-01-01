"""Exploratory matched-QP diagnostic, separate from the predeclared B and H arms."""
from backend12 import *
from run12 import work,startcpu,mp,atomic,lock
from tasks12 import *
from protocol import write,group
import run12
from report12 import summary,paired

def match(a,g,sc,cap,hook=None):
    # Same input, same trust-box QP and common area gate. Compare true vs
    # approximate upstream distance without changing any optimizer settings.
    if a in ARMS:return trial(a,g,sc,cap)
    if a=="base":return trial("B2",g,sc,cap)
    def correct(c,t,J,s,h,conf,j,st,end):
        p=targets(h,5)
        if a=="solid5":
            index=[np.argmin(((h[:,OX:OY+1]-x)**2).sum(1)) for x in p]
            hh=h[index]
        else:
            k=now()
            v=query(a[:-1],s.body,c,t,p,int(a[-1]))
            st["sv_ms"]+=ms(k)
            st["sv_batches"]+=1
            st["sv_points"]+=len(p)
            try:hh=rows(c,t,p,v)
            except ValueError:
                st["invalid_api"]+=1
                return c,dict(inner=0,rows=0,active=0,step_norm=0.)
        return step(c,t,J,s,hh,conf,j=j)
    return trial(a,g,sc,cap,correct)

def main():
    path=lock("benchmark")
    tag=sha(__file__)[:12]+"-"+path.name
    home=ROOT/"runs"/"mechanism"/tag
    arms="base solid5 implicit0 implicit1 realtime0 realtime1".split()
    dump(home/"protocol.json",dict(parent=path.name,hash=sha(__file__),methods=arms,cap=35,
                                       role="exploratory matched QP"))
    run12.trial=match
    q=mp.Queue()
    for i in range(10):q.put(i)
    stats=[];comp=[]
    with mp.Pool(10,initializer=startcpu,initargs=(q,)) as pool:
        for split in ["hard","original"]:
            jobs=[(split,r,k,5) for r in batches(split) for k in range(0,len(r["tasks"]),5)]
            fn=partial(work,stage="mechanism",home=home,cap=35,repeat=0,arms=arms)
            for i,_ in enumerate(pool.imap_unordered(fn,jobs),1):
                if i%200==0:print(split,i,flush=True)
            records=[r for p in (home/split/"budget_35"/"0").glob("*.json") for r in json.loads(p.read_text())]
            for r in records:
                r.update(archive_veto=int(r["reason"].startswith(("replay_","geos_"))),
                        invoked=int(bool(r.get("sv_batches"))),initial_status="unknown")
            arms2={a[0]:rr for a,rr in group(records,"method").items()}
            assert len(records)==sum(len(r["tasks"]) for r in batches(split))*len(arms)
            for name,rr in arms2.items():
                stats.append(summary(rr,dict(split=split,method=name)))
            for name,base in [("solid5","base"),("implicit1","implicit0"),("realtime1","realtime0"),
                              ("implicit1","solid5"),("realtime1","solid5")]:
                comp.append(paired(arms2[name],arms2[base],dict(split=split,arms=name+"-"+base),0))
            write(home/"summary.csv",stats);write(home/"paired.csv",comp)
if __name__=="__main__":main()
