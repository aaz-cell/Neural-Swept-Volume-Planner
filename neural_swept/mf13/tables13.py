"""Merge only sealed formal runs. Each group can be restarted independently."""
from pathlib import Path
import csv, gzip, io, shutil, json, multiprocessing, os, sys
from stats13 import OUT, generate, source, DEST, write, sha
from inputs13 import load, batches
from protocol import partition, atomic

def piece(item):
    stage,split=item
    p=source(stage)
    digest=sha(p/'quality.lock.json')
    tmp=OUT/'partials'/p.name/split
    hashes=dict(lock=digest,stats=sha(Path(__file__).with_name('stats13.py')),
                merge=sha(__file__),formal=sha(OUT/'protocol.json'))
    lock=tmp/'done.json'
    if lock.is_file():
        rec=json.loads(lock.read_text())
        if rec['input']==hashes and all(sha(tmp/k)==v for k,v in rec['files'].items()):
            return tmp
    generate([stage],tmp,only=split)
    n=ok=0
    for b in batches(split):
        grid,items=load(split,b)
        for meta,sc in items:
            ep=float(grid.distances(partition(sc[0])[0],sc[1][[0,-1]]).min())
            n+=1
            ok+=int(ep>=.110)
    with (tmp/'summary.csv').open() as f:
        table=list(csv.DictReader(f))
    for r in table:
        assert int(r['n'])==n and int(r['endpoint110'])<=ok
        r['eligible110_all']=ok
        r['eligible110_coverage']=float(r['ep110_pass'])/ok if ok else None
    write(tmp/'summary.csv',table)
    files={f.name:sha(f) for f in tmp.glob('*.csv*')}
    atomic(lock,json.dumps(dict(input=hashes,files=files),sort_keys=True).encode())
    return tmp

def main():
    config=json.loads((OUT/'protocol.json').read_text())
    jobs=[(stage,k) for stage in ('primary','external','curve')
           for k in config['supplemental' if stage=='external' else 'main']]
    jobs.sort(key=lambda x:(x[0]!='curve',('original','ipa','hard','confirm','unseen').index(x[1]) if x[0]!='external' else 5))
    with multiprocessing.Pool(min(10,len(os.sched_getaffinity(0)))) as pool:
        paths=pool.map(piece,jobs,chunksize=1)
    DEST.mkdir(parents=True,exist_ok=True)
    for name in sorted(set(f.name for p in paths for f in p.glob('*.csv'))):
        data=[]
        for p in paths:
            if (p/name).exists():
                with (p/name).open() as f:data.extend(csv.DictReader(f))
        write(DEST/name,data)
    name='per_uid.csv.gz'
    with gzip.GzipFile(str(DEST/name),'wb',compresslevel=2,mtime=0) as out:
        head=None
        for p in paths:
            with gzip.open(p/name,'rb') as src:
                if head is None:
                    head=src.readline()
                    out.write(head)
                else:assert src.readline()==head
                shutil.copyfileobj(src,out)
    with (DEST/'summary.csv').open() as f:summary=list(csv.DictReader(f))
    for tag in ('primary','external','curve'):
        seal=json.loads((source(tag)/'quality.lock.json').read_text())
        rows=[r for r in summary if r['protocol']==seal['protocol'][:16]]
        assert sum(int(r['n']) for r in rows)==seal['attempts']
        assert sum(int(r['passed']) for r in rows)==seal['passed']
    print('verified table totals',sum(int(r['n']) for r in summary))
if __name__=='__main__':main()
