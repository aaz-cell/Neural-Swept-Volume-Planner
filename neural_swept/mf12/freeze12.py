"""Read-only baseline protection. Run at the workspace root using Python -I.
The local snapshot is intentionally excluded from publication (datasets, environment).
"""
import argparse, csv, hashlib, json, os, stat, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "602e6b693749c4eb253996a768fe1fb641fd1ed6"
ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT/"results/mf12/frozen"/BASE
ENV = Path(os.environ.get("MF11_PY_PREFIX",Path.home()/"anaconda3/envs/lingbot-map")).resolve()

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def walk(p):
    if p.is_symlink() or p.is_file():
        yield p
    else:
        for base,dirs,files in os.walk(p,followlinks=False):
            for name in files: yield Path(base)/name
            for name in dirs:
                if (Path(base)/name).is_symlink(): yield Path(base)/name

def at(cmd):
    return subprocess.check_output(cmd,cwd=ROOT,text=True).strip()

def selection():
    git={Path(os.fsdecode(s)) for s in subprocess.check_output(
        ["git","ls-tree","-rz","--name-only",BASE],cwd=ROOT).split(b"\0") if s}
    for k in range(1,12):
        for d in ("neural_swept","results","models"):
            p=ROOT/d/("mf"+str(k))
            if p.exists(): git.update(f.relative_to(ROOT) for f in walk(p))
    for p in [ROOT/"results/mf11-release",ROOT/"output/pdf/mf11-report.pdf"]:
        git.update(f.relative_to(ROOT) for f in walk(p))
    return sorted(map(str,git))

def describe(p):
    meta=p.lstat()
    if stat.S_ISLNK(meta.st_mode):
        return "symlink",os.readlink(p)
    if not stat.S_ISREG(meta.st_mode):
        raise ValueError(f"non-regular file: {p}")
    return str(meta.st_size),digest(p)

def seal(name,base,names):
    dest=STORE/name
    dest.mkdir(parents=True,exist_ok=True)
    manifest=STORE/(name+".csv")
    if manifest.exists():
        print(name, "resuming verification",flush=True)
        return verify(name,base,names)
    print(name,len(names),"copy and verify",flush=True)
    subprocess.run(["rsync","-a","--no-owner","--no-group","--from0","--files-from=-",
                    str(base)+"/",str(dest)+"/"],input=b"\0".join(os.fsencode(k) for k in names)+b"\0",check=True)
    def compare(k):
        f=base/k; g=dest/k
        if f.lstat().st_ino==g.lstat().st_ino and f.lstat().st_dev==g.lstat().st_dev:
            raise ValueError(('hardlink',k))
        size,key=describe(f)
        if (size,key)!=describe(g):raise ValueError(('different',k))
        if size!='symlink': g.chmod(stat.S_IMODE(f.stat().st_mode)&~0o222)
        return k,size,key
    tmp=manifest.with_suffix(".partial")
    with ThreadPoolExecutor(6) as pool,tmp.open('w',newline='') as handle:
        w=csv.writer(handle)
        w.writerow(["path","size","sha256_or_symlink_target"])
        w.writerows(pool.map(compare,names))
    for path,dirs,_ in os.walk(dest,topdown=False):
        p=Path(path);p.chmod(p.stat().st_mode & ~0o222)
    tmp.replace(manifest);manifest.chmod(0o444)
    print(name,digest(manifest),flush=True)
    return digest(manifest)

def verify(name,base,names=None,snapshot=True):
    p=STORE/(name+'.csv')
    with p.open() as f:
        rows=list(csv.reader(f))[1:]
    if names is not None and names!=[r[0] for r in rows]:
        raise RuntimeError(("membership changed",name))
    def compare(row):
        k,size,key=row
        if describe(base/k)!=(size,key):raise ValueError(("modified",base,k))
        if snapshot and describe(STORE/name/k)!=(size,key):raise ValueError(("modified copy",k))
    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(compare,rows):pass
    print(name,len(rows),"unchanged",flush=True)
    return digest(p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["create","verify","source"])
    args=ap.parse_args()
    os.chdir(ROOT)
    final=STORE/"seal.json"
    if args.mode!="create":
        frozen=json.loads(final.read_text())
        assert frozen['commit']==BASE
        for key,base in frozen["roots"].items():
            if args.mode=="source" and key!="tree":continue
            got=verify(key, Path(base),selection() if key=="tree" else None,args.mode=='verify')
            if got!=frozen["manifests"][key]:raise RuntimeError("manifest changed")
        for fn,h in frozen["inventory"].items():
            if digest(STORE/fn)!=h:raise RuntimeError(fn)
        return
    if final.exists():raise FileExistsError("already sealed; use verify")
    if at(["git","rev-parse","HEAD"])!=BASE:raise SystemExit("unexpected application revision")
    subprocess.run(["git","diff","--exit-code",BASE,"--","neural_swept/mf11","models/mf11",
                    "results/mf11","docs/mf11*"],check=True)
    STORE.mkdir(parents=True,exist_ok=True)
    env={"prefix":str(ENV),"time_utc":time.strftime('%FT%TZ',time.gmtime()),"uname":os.uname().release,
         "compiler":at(['g++','--version']).splitlines()[0],"python":at([ENV/'bin/python','-IB','-V']),
         "tree":at(['git','rev-parse',BASE+'^{tree}'])}
    info={"platform.json":json.dumps(env,indent=2),"packages.tsv":at(['dpkg-query','-W']),
          "wheels.txt":at([ENV/'bin/python','-IB','-c',
            "from importlib.metadata import distributions;print('\\n'.join(sorted(d.name+'=='+d.version for d in distributions() if d.name)))"])}
    for name,value in info.items():(STORE/name).write_text(value+"\n")
    roots={'tree':ROOT,'python':ENV,'catkin_deps':Path.home()/'ns_catkin/deps',
           'ros_noetic':Path('/opt/ros/noetic'),'eigen':Path('/usr/include/eigen3')}
    manifests={}
    for name,base in roots.items():
        if not base.is_dir():raise FileNotFoundError(base)
        paths=selection() if name=="tree" else sorted(str(p.relative_to(base)) for p in walk(base))
        manifests[name]=seal(name,base,paths)
    result=dict(commit=BASE,manifests=manifests,roots={k:str(v) for k,v in roots.items()},
                inventory={k:digest(STORE/k) for k in info})
    final.write_text(json.dumps(result,indent=2)+"\n");final.chmod(0o444)
    print("sealed",digest(final),flush=True)

if __name__=="__main__":main()
