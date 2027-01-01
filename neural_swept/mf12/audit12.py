"""Replay saved curves without constructing an optimizer. Extra clearance brackets."""
from tasks12 import *
from protocol import write
from flow11 import limits
from types import FunctionType
import threshold11,dyadic11,multiprocessing as mp,sys

def clearance(delta):
    # Independent copy of the MF11 threshold function's global namespace.
    gl={**vars(threshold11),"SAFE":delta}
    for func in (threshold11.interval,threshold11.threshold):
        gl[func.__name__]=FunctionType(func.__code__,gl,func.__name__,func.__defaults__)
        gl[func.__name__].__kwdefaults__=func.__kwdefaults__
    return gl["threshold"]
gates=[clearance(d) for d in (.11,.14)]

def quality(g,body,c,t,q,t0):
    t1=now()
    result=dyadic11.verify(g,body,c,t)
    assert result["code"]==1
    assert (limits(c,t)[0]==1).all()
    left,right=joints(c,t)
    assert abs(left[:-1]-right[1:]).max()<1e-7
    assert abs(t.sum()-t0.sum())<=1.e-7
    assert abs(q[[0,-1]]-np.array([right[0,0],left[-1,0]])).max()<1.e-7
    # Integral of squared jerk, exactly integrated in monomial basis.
    D=c[:,3:]*np.array([6,24,60])[None,:,None]
    w=1+np.add.outer(np.arange(3),np.arange(3))
    j=np.einsum('nia,nij,nja->a',D,t[:,None,None]**w/w,D)
    v=np.linspace(0,t.sum(),max(257,len(t)*32+1))
    def path(c,t):
        k=np.minimum(np.searchsorted(t.cumsum(),v),len(t)-1)
        local=v-np.r_[0.,t.cumsum()][k]
        return np.einsum('ni,nij->nj',local[:,None]**np.arange(6),c[k])
    e=path(c,t)-path(coeff(q,t0),t0)
    # Split and coalesced knots can share a stationary endpoint.
    stops=np.sum((abs(right[1:,1:]).max((1,2))<1.e-7))
    high=[gate(g,body,c,t)[0] for gate in gates]
    return dict(jerk_xy=j[0]+j[1],jerk_yaw=j[2],rms_xy=np.sqrt(np.mean((e[:,:2]**2).sum(1))),
                rms_yaw=np.sqrt(np.mean(e[:,2]**2)),stops=int(stops),p110=int(high[0]=="ok"),p140=int(high[1]=="ok"),
                status110=high[0],status140=high[1],verify_ms=(now()-t1)*1000)
def check(job):
    path,split,batch=job
    f=path/"quality"/split/(str(batch["key"])+".json")
    if f.exists():return
    g,items=load(split,batch)
    seen={};allrows=[]
    for offset in range(0,len(items),5):
        block=path/split/"budget_35"/"0"/f"{batch['key']}_{offset}.json"
        with np.load(block.with_suffix(".npz")) as z:
            for r in json.loads(block.read_text()):
                if not r["success"]:continue
                m,(name,q,t0,_)=items[r["slot"]]
                assert m["uid"]==r["uid"] and r["extra_why"]=="ok" and r["replay_code"]=="ok"
                k=f"{r['method']}_{m['slot']}"
                c,t=z[k+"_c"],z[k+"_t"]
                hash_=hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest()
                assert hash_==r["coef_sha"]
                if (m["uid"],hash_) not in seen:
                    seen[m["uid"],hash_]=quality(g,partition(name)[0],c,t,q,t0)
                allrows.append(dict(uid=m["uid"],method=r["method"],**seen[m["uid"],hash_]))
    dump(f,allrows)
def main(path):
    with mp.Pool(10) as p:
        for split in ["original","hard"]:
            for i,_ in enumerate(p.imap_unordered(check,[(path,split,b) for b in batches(split)]),1):
                if i%100==0:print(split,i,flush=True)
            rows=sum([json.loads(f.read_text()) for f in (path/"quality"/split).glob("*.json")],[])
            write(path/f"{split}_quality.csv",rows)
            print("checked",split,len(rows),flush=True)
if __name__=="__main__":
    for p in sys.argv[1:]:main(Path(p))
