"""Regression against the already published MF12 rows. No use for scheduling."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from freeze13 import R,OUT
def rows(path,split,cap=35,repeat=0):
    d=path/split/str(cap)/str(repeat)
    out={}
    for f in sorted(d.glob('*.json')):
        for r in json.loads(f.read_text()):
            by=out.setdefault(r['uid'],{})
            assert r['method'] not in by
            by[r['method']]=r
    return out
def write(file,records):
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)
def report(path):
    assert (path/'complete').exists()
    table=[];paired=[];loss=[];post=[]
    for split in ('original','hard','ipa'):
        tasks=rows(path,split)
        group='external/a07138371ec6' if split=='ipa' else 'benchmark/9799429d6098'
        hist={r['uid']:r for r in csv.DictReader((R/'tables'/group/(split+'_round0_uid.csv')).open())}
        assert tasks.keys()==hist.keys()
        for u,v in tasks.items():
            assert all(r['initial_sha']==hist[u]['input_sha'] and r['body_sha']==hist[u]['body_sha'] for r in v.values())
        f=[r for r in hist.values() if r['B3_ok']=='0']
        u=[r for r in f if r['B4_ok']=='1']
        fit=sum(float(r['B3_ms'])+float(r['B4_ms'])<=35 for r in u)
        post.append(dict(split=split,n=len(tasks),failed_b3=len(f),b4_would_pass=len(u),fit=fit,
            optimistic=sum(int(r['B3_ok']) for r in hist.values())+fit,
            ms=np.mean([float(r['B3_ms'])+int(r['B3_ok']=='0')*float(r['B4_ms']) for r in hist.values()])))
        for arm in ['B2','B3','B4','C1']:
            a=[v[arm] for v in tasks.values()]
            t=[r['ms'] for r in a]
            joint=[r for r in a if arm!='C1' and r['success'] and hist[r['uid']][arm+'_ok']=='1']
            rec=dict(split=split,arm=arm,n=len(t),passed=sum(r['success'] for r in a),ms=round(np.mean(t),3),
                p95=round(np.percentile(t,95),3),timeout=sum(r['reason']=='timeout' for r in a),
                fallback=sum(r['fallback'] for r in a),rescue=sum(r['fallback']*r['success'] for r in a),
                inserted=sum(bool(r.get('inserted')) for r in a),front=sum(r.get('repair_front',0) for r in a),
                joint=len(joint),different=sum(hist[r['uid']][arm+'_sha']!=r['coef_sha'] for r in joint))
            print(*rec.values());table.append(rec)
        for arm in ['B3','B4']:
            dist=Counter((v['C1']['success'],v[arm]['success']) for v in tasks.values())
            fail=[v['C1'] for v in tasks.values() if v[arm]['success'] and not v['C1']['success']]
            paired.append(dict(split=split,base=arm,win=dist[1,0],loss=dist[0,1],both=dist[1,1],neither=dist[0,0],
                lost_timeout=sum(r['reason']=='timeout' for r in fail)))
            loss.extend(dict(split=split,base=arm,**{k:r[k] for k in ['uid','reason','ms','b3_reason','b3_ms','b4_left_ms','b4_ms']}) for r in fail)
    for name,rec in [('first',table),('paired',paired),('loss',loss),('posthoc',post)]:
        write(path/(name+'.csv'),rec)
    print(paired,post)
if __name__=='__main__':report(Path(sys.argv[1]))
