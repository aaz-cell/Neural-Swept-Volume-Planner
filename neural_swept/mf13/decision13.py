"""Sequential development lock. Historical outcomes only decide whether to keep B4."""
from schedule13 import experiment,Policy,describe,OUT,json,sha
from protocol import atomic
from pathlib import Path
import sys

def one(stage):
    paths=sorted((OUT/'runs'/stage).glob('*/complete'))
    if len(paths)!=1:raise RuntimeError((stage,paths))
    return paths[0].parent
def immutable(dst,data):
    raw=(json.dumps(data,indent=2,sort_keys=True)+'\n').encode()
    if dst.exists():assert dst.read_bytes()==raw
    else:atomic(dst,raw)
def choices():
    d=json.loads((one('fixed')/'selection.json').read_text())
    return dict(C1=None,C2=Policy(d['soft']),C3=Policy(reserves=d['reserves']))
def choose():
    path=experiment('compare',['dev'],dict(B4=None,**choices()),extra='most successes then lower p95 then mean; if C1 within 1 task and 5% P95 of winner, prefer C1')
    s=describe(path)
    candidates=[r for r in s if r['arm']!='B4']
    top=min(candidates,key=lambda r:(-r['passed'],r['p95'],r['ms']))
    simple=next(r for r in candidates if r['arm']=='C1')
    if top['passed']-simple['passed']<=1 and simple['p95']<=1.05*top['p95']:top=simple
    select=top['arm']
    immutable(path/'choice.json',dict(candidate=select,control='B4',on_failure='quality evaluated on B4; keep comparison on serial as exploratory'))
    print('selected',select,flush=True)
    if select=='C1':
        base=one('first')
        import csv
        data=list(csv.DictReader((base/'first.csv').open()))
    else:
        base=experiment('screen',['original','hard','ipa'],dict(B4=None,**choices()),extra='Evaluate only the development winner against the predeclared resource gates; no retuning.')
        data=[dict(split=sp,**r) for sp in ['original','hard','ipa'] for r in describe(base,sp)]
    tests={}
    for sp in ['original','hard']:
        x={r['arm']:r for r in data if r['split']==sp}
        a,b=x[select],x['B4']
        tests[sp]=bool((int(a['passed'])>=498 if sp=='hard' else int(a['passed'])>=int(b['passed'])-15)
                   and float(a['p95'])<=min(35.,1.05*float(b['p95'])) and float(a['ms'])<=1.05*float(b['ms']))
    decision=dict(candidate=select,checks=tests,regression=base.name,S=select if all(tests.values()) else 'B4')
    immutable(path/'stage1.json',decision)
    print(decision)
if __name__=='__main__':choose()
