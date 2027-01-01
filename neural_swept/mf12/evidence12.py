"""Integrity, per-UID decisions and accounting, never part of the online clock."""
import sys, hashlib, json, csv
from collections import defaultdict, Counter
from pathlib import Path
from tasks12 import ROOT, DATA, batches, sha
from protocol import read, write, dump


def annotate(path, split):
    if split in ("original", "hard", "pilot"):
        items = batches(split)
    else:
        home = ROOT/"replay"/("fresh" if split=="wc3" else "external")
        items = json.loads((home/split/"manifest.json").read_text())
    keys = {m["uid"]:m for b in items for m in b["tasks"]}
    assert len(keys)==sum(len(b["tasks"]) for b in items)
    hist = {r["uid"]:r for r in read("results/mf11/tables/task_index.csv") if r["front"]=="repair"}
    table = ROOT/"tables"/path.parent.name/path.name
    stats=[]
    for f in sorted(table.glob(split+"_round*.csv")):
        if not f.stem.split("_round")[-1].isdecimal():
            continue
        counts=defaultdict(Counter)
        summary=defaultdict(dict)
        for row in read(f):
            uid=row["uid"]
            s=keys[uid]
            assert row["initial_sha"]==s["curve_sha"]
            if split=="original":
                status="direct" if hist[uid]["initial"]=="verified" else "violation"
            else:
                status={-1:"unknown",0:"violation",1:"direct"}[s["initial_code"]]
            arm=row["method"]
            passed=int(row["success"])
            for scope in {"all",row["dataset"]}:
                count=counts[scope,arm]
                count[status]+=1
                count[status+"_pass"]+=passed
            d=summary[uid]
            assert arm+"_result" not in d
            d.update(uid=uid,map=row["map"],initial=status,input_sha=s["curve_sha"],
                     body_sha=s["body_sha"],dataset=row["dataset"],shape=row["shape"],
                     split=split,round=row["repeat"],file=row["record"],slot=row["slot"],
                     seconds=s.get("seconds"),segments=s["n"])
            d.update({arm+"_result":row["reason"],arm+"_ok":passed,arm+"_ms":row["ms"],
                      arm+"_sha":row["coef_sha"],arm+"_calls":row.get("sv_batches",""),
                      arm+"_provisional":row.get("provisional"),arm+"_verdict":row.get("veto_code")})
        assert set(keys)==set(summary)
        write(table/(f.stem+"_uid.csv"),summary.values())
        for (scope,arm),count in sorted(counts.items()):
            assert count["direct"]+count["violation"]+count["unknown"]==(len(keys) if scope=="all" else sum(r["dataset"]==scope for r in keys.values()))
            stats.append(dict(split=split,scope=scope,rep=f.stem.split("round")[-1],method=arm,
                              **{k:count[k] for k in "direct violation unknown direct_pass violation_pass unknown_pass".split()}))
    return stats


def aggregate(path):
    table=ROOT/"tables"/path.parent.name/path.name
    data=read(table/"summary.csv")
    stats=[]
    for split in sorted(set(r["split"] for r in data if r["cap"]=="35")):
        stats.extend(annotate(path,split))
    write(table/"initial.csv",stats)
    records=defaultdict(list)
    for r in data:
        if r["scope"]=="all":
            records[r['split'],r['cap'],r['method']].append(r)
    checks=[]
    for (split,cap,arm),rows in sorted(records.items()):
        assert not sum(int(r["wrong"]) for r in rows)
        checks.append(dict(split=split,ms=cap,method=arm,n=rows[0]["n"],rounds=len(rows),
                        first=rows[0]["passed"],passed=[int(r["passed"]) for r in rows],
                        timeouts=[int(r["timeout"]) for r in rows],mean_ms=[float(r["mean"]) for r in rows],
                        p95_ms=[float(r["p95"]) for r in rows],archive_veto=sum(int(r["veto"]) for r in rows)))
    write(table/"repeats.csv",checks)
    return checks


def main(b,h):
    dest=ROOT/"tables"
    checks=[]
    extras=[]
    for cfg in sorted((ROOT/"runs").glob("*/*/protocol.json")):
        p=cfg.parent
        if not (ROOT/"tables"/p.parent.name/p.name/"summary.csv").exists():
            continue
        if json.loads(cfg.read_text()).get("parent") not in (b.name,h.name):
            continue
        if (p/"wc3").exists() or (p/"maps2").exists():
            extras.append(p)
    for folder in [b,h]+extras:
        checks.extend(aggregate(folder))
    rows=[]
    for key in ["original","hard"]:
        for rep in range(3):
            def records(path,method):
                return {r["uid"]: r for r in read(dest/path.parent.name/path.name/f"{key}_round{rep}.csv")
                        if r["method"]==method}
            x,y=records(b,"B2"),records(h,"H0")
            assert set(x)==set(y)
            common=[k for k in x if x[k]["success"]==y[k]["success"]=="1"]
            assert all(x[k]["initial_sha"]==y[k]["initial_sha"] for k in x)
            rows.append(dict(split=key,rep=rep,n=len(x),success_both=len(common),
                             flips=sum(x[k]["success"]!=y[k]["success"] for k in x),
                             mismatches=sum(x[k]["coef_sha"]!=y[k]["coef_sha"] for k in common)))
    write(dest/"identity.csv",rows)
    print(rows)
    print("Main measurements",sum(int(v["n"])*v["rounds"] for v in checks if v["split"] in ("original","hard")))
    # Index only sealed input and measured output files, never copy upstream assets.
    files=[]
    for p in [b,h]+extras:
        stamp=sha(p/"protocol.json")
        cfg=json.loads((p/"protocol.json").read_text())
        if p.parent.name=="external":
            stamp=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        assert stamp.startswith(p.name),p
        for k,digest in cfg.get("method",cfg).get("hashes",{}).items():
            assert sha(k)==digest,k
        for f in sorted(p.glob("*/budget_*/*/*")):
            if f.suffix in (".npz",".json"):
                assert f.with_suffix(".json").exists() and f.with_suffix(".npz").exists(),f
                files.append(dict(file=str(f),bytes=f.stat().st_size,sha256=sha(f)))
    write(dest/"shards.csv",files)
    print("Shard files",len(files))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
