"""No solver calls. Only committed shards are counted. First round by itself."""
from tasks12 import *
from protocol import write, group
from collections import Counter
from scipy.stats import binomtest
import sys
TABLE=ROOT/"tables"
QUALITY="length rms_xy rms_yaw lower p110 p140 jerk_xy jerk_yaw stops lateral".split()
FROZEN={r["uid"]:r for r in read("results/mf11/tables/task_index.csv") if r["front"]=="repair"}

def mean(a,k):
    return float(np.mean([float(r.get(k) or 0) for r in a])) if a else None

def paired(a,b,k,rep):
    x={r['uid']:r for r in a}
    y={r['uid']:r for r in b}
    assert len(x)==len(y)==len(a)==len(b) and set(x)==set(y)
    a=[x[u] for u in sorted(x)]
    b=[y[u] for u in sorted(x)]
    clusters={}
    win=loss=same=both=0
    for r,s in zip(a,b):
        vals=clusters.setdefault((r['dataset'],r['map']),[0,0,0])
        vals[0]+=1
        vals[1]+=r["success"]-s["success"]
        vals[2]+=r["ms"]-s["ms"]
        win+=r["success"]>s["success"];loss+=r["success"]<s["success"]
        same+=r["success"]==s["success"]==0
        both+=r["success"]==s["success"]==1
    ra=[r for r,s in zip(a,b) if r["success"]*s["success"]]
    rb=[s for r,s in zip(a,b) if r["success"]*s["success"]]
    result=dict(**k,rep=rep,n=len(a),wins=win,losses=loss,both=both,neither=same,
                delta_pp=100*(win-loss)/len(a),clusters=len(clusters),
                exact_p=binomtest(win,win+loss).pvalue if win+loss else 1.,
                timeout_flip=sum((s["reason"]=="timeout")!=(r["reason"]=="timeout") for r,s in zip(a,b)),
                mean_delta_ms=mean(a,"ms")-mean(b,"ms"),
                mean_saving=1-mean(a,"ms")/mean(b,"ms"),
                p95_saving=1-np.percentile([v["ms"] for v in a],95)/np.percentile([v["ms"] for v in b],95))
    if len(clusters)>=8:
        arr=np.array(list(clusters.values()))
        rng=np.random.default_rng(121219)
        samples=np.concatenate([arr[rng.integers(len(arr),size=(250,len(arr)))].sum(1) for i in range(20)])
        for i,prefix,mul in ((1,"pp",100),(2,"ms",1)):
            result[prefix+"_lo"],result[prefix+"_hi"]=np.percentile(mul*samples[:,i]/samples[:,0],[2.5,97.5])
    for tag,data in (("a",ra),("b",rb)):
        for m in ["ms"]+(QUALITY if rep==0 and ra and "p110" in ra[0] else []):
            result[tag+"_"+m]=mean(data,m)
    return result

def summary(data,keys):
    t=np.array([r["ms"] for r in data])
    ok=[r for r in data if r["success"]]
    repairs=[v for v in data if v["initial_status"]!="verified"]
    row=dict(**keys,n=len(data),passed=len(ok),rate=len(ok)/len(data),
             repairs=sum(r["success"] for r in repairs),repair_n=len(repairs),
             timeout=sum(v["reason"]=="timeout" for v in data),
             unresolved=sum("unresolved" in v["reason"] for v in data),
             provisional=sum(v["provisional"] for v in data),
             veto=sum(v["archive_veto"] for v in data),wrong=sum(v["wrong"] for v in data),
             mean=t.mean(),peak=t.max(),with_review=t.mean()+mean(data,"audit_ms"),
             p50=np.percentile(t,50),p90=np.percentile(t,90),p95=np.percentile(t,95),p99=np.percentile(t,99))
    for m in "over audit_ms sv_ms sv_points sv_batches opt_calls opt_ms point_ms decision_ms qp_ms trial_ms front_ms area_ms events_ms integer_ms third_inside veto_ms steps queries active eligible triggered invoked inserted repair_front invalid_api".split():
        row[m]=mean(data,m)
    if row["sv_batches"]:row["ms_per_batch"]=row["sv_ms"]/row["sv_batches"]
    return row

def compare(rows,scope,rep,pairs,meta,outputs):
    arms={a[0]:rr for a,rr in group(rows,"method").items()}
    sums,stats=outputs
    for a,rr in arms.items():
        sums.append(summary(rr,dict(**meta,rep=rep,scope=scope,method=a)))
    for a,b in pairs:
        stats.append(paired(arms[a],arms[b],dict(**meta,scope=scope,arms=a+"-"+b),rep))

def process(path):
    stage=path.parent.name
    pairs=[("B2","B1"),("B2","B0"),("B2","B3"),("B4","B5"),("B4","B6"),("B4","B2"),("B6","B1"),("B5","B0")] if stage!="hybrid" else [("H3","H0"),("H3","H1"),("H3","H2"),("H3","H4"),("H1","H0"),("H2","H0")]
    sums=[];stats=[];errors=[];flips=[]
    output=TABLE/stage/path.name
    for folder in sorted(path.glob("*/budget_*/*")):
        if not folder.is_dir():continue
        split=folder.parent.parent.name
        cap=int(folder.parent.name.split("_")[1])
        rep=int(folder.name)
        quality={}
        if rep==0 and cap==35 and (path/f"{split}_quality.csv").exists():
            quality={(r["uid"],r["method"]):r for r in read(path/f"{split}_quality.csv")}
        data=[]
        for f in sorted(folder.glob("*.json")):
            for r in json.loads(f.read_text()):
                assert r["budget"]==cap and r["repeat"]==rep
                r["archive_veto"]=int(r["reason"].startswith(("replay_","geos_")))
                if r["success"]:
                    assert r["veto_code"]=="ok" and r["replay_code"]=="ok" and r["extra_why"]=="ok"
                    assert r["integer_code"]==1 and r["lower"]>=.09 and (not cap or r["ms"]<=cap)
                    if quality:r.update(quality[r["uid"],r["method"]])
                history=FROZEN[r["uid"]] if split=="original" else {}
                r.update(initial_status=history.get("initial","generated" if split=="hard" else "unknown"),
                         evidence=history.get("window_evidence","feasible" if split=="hard" else "unknown"),
                         invoked=int(bool(r.get("sv_batches"))),record=f.name)
                trace=r.pop("trigger",[])
                r["eligible"]=sum(v['eligible'] for v in trace)
                r["triggered"]=sum(v['trigger'] for v in trace)
                data.append(r)
        if not data:continue
        expected={"hard":500,"original":3050,"maps2":1617,"ipa":1775,"bonn":415,"ros2":169}.get(split)
        if expected:assert len(data)==expected*(5 if stage=="hybrid" else 7),(folder,len(data))
        keys=dict(split=split,cap=cap)
        compare(data,"all",rep,pairs,keys,(sums,stats))
        if cap==35:
            for (k,),v in group(data,"dataset").items():
                compare(v,k,rep,pairs,keys,(sums,stats))
            if split=="original":
                for (k,),v in group(data,"evidence").items():
                    compare(v,k,rep,pairs,keys,(sums,stats))
            for (a,),v in group(data,"method").items():
                for (reason,ds),sub in group(v,"reason","dataset").items():
                    errors.append(dict(**keys,rep=rep,method=a,dataset=ds,n=len(sub),reason=reason))
            write(output/f"{split}_round{rep}.csv",data)
        print(folder,len(data),flush=True)
    for (split,rep),rows in group([x for x in stats if x["scope"]=="all" and x["cap"]==35],"split","rep").items():
        running=0.
        for j,r in enumerate(sorted(rows,key=lambda x:x["exact_p"])):
            running=max(running,r['exact_p']*(len(rows)-j))
            r["holm"]=min(1.,running)
    for name,values in zip(["summary","paired","failures"],[sums,stats,errors]):
        write(output/(name+".csv"),values)
if __name__=="__main__":
    for path in sys.argv[1:]:process(Path(path))
