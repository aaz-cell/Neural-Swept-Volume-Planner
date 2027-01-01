"""Probe Implicit's native Trajectory<5> on exactly the same samples as realtime/check_curves.py."""
import csv
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from protocol import coeff

R=Path('results/mf12/implicit')
SEED=120626
LIMIT=1e-7
EXPECTED={'pilot':50,'hard':500,'original':3050}
P=ct.POINTER(ct.c_double)
pva=ct.CDLL(str(R/'trace/libpva.so')).mf12_pva
pva.argtypes=[ct.c_int,P,ct.c_int,P,P,ct.c_int,P,ct.c_int,P]
pva.restype=ct.c_int

def ptr(a):
    return np.require(a,dtype=np.float64,requirements='C').ctypes.data_as(P)

def check(split,writer):
    folder=R.parent/'tasks'/split
    rng=np.random.default_rng(SEED)
    raw=(folder/'manifest.json').read_bytes()
    summary=dict(curves=0,samples=0,max_P=0.,max_V=0.,max_A=0.,max_duration=0.,failures=0,
                 manifest_sha256=hashlib.sha256(raw).hexdigest())
    # Dummy triangle is required only by the adapter constructor. No SDF is queried.
    v=np.array([[0,0],[1.,0],[0,1.]])
    for group in json.loads(raw):
        f=folder/f"map{group['key']}.npz"
        if hashlib.sha256(f.read_bytes()).hexdigest()!=group['sha']:
            raise ValueError(f)
        with np.load(f,allow_pickle=False) as data:
            for m in group['tasks']:
                k=m['slot']
                t=np.ascontiguousarray(data[f'{k}_t'],dtype=np.float64)
                c=np.ascontiguousarray(coeff(data[f'{k}_q'],t),dtype=np.float64)
                if hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest()!=m['curve_sha']:
                    raise ValueError(m['uid'])
                knots=np.r_[0.,np.cumsum(t)]
                inside=knots[1:-1]
                ts=np.r_[knots,np.nextafter(inside,-np.inf),np.nextafter(inside,np.inf),
                         knots[:-1]+.5*t,rng.uniform(0.,knots[-1],32)]
                r=np.empty((len(ts),10))
                if pva(3,ptr(v),len(t),ptr(c),ptr(t),len(ts),ptr(np.column_stack([ts,ts])),0,ptr(r)) or not np.isfinite(r).all():
                    raise ValueError('invalid probe output '+m['uid'])
                idx=np.searchsorted(knots[1:],ts).clip(max=len(t)-1)
                u=ts-knots[idx]
                errors=[]
                for k in range(3):
                    deriv=np.polynomial.polynomial.polyder(c,k,axis=1)
                    values=np.einsum('nt,ntd->nd',u[:,None]**np.arange(deriv.shape[1]),deriv[idx])
                    errors.append(float(np.max(abs(values-r[:,1+k*3:4+k*3]))))
                errors.append(float(np.max(abs(t.sum()-r[:,0]))))
                writer.writerow([split,m['uid'],m['curve_sha'],len(t),len(ts),*errors])
                summary['curves']+=1
                summary['samples']+=len(ts)
                summary['failures']+=int(max(errors)>LIMIT)
                for key,e in zip(('max_P','max_V','max_A','max_duration'),errors):
                    if e>summary[key]:
                        summary[key]=e
                        summary[key+'_uid']=m['uid']
    return summary

if __name__=='__main__':
    if os.sched_getaffinity(0)!={6}:raise ValueError('Use taskset -c 6')
    result=dict(seed=SEED,limit=LIMIT,cpu=6)
    with (R/'curve_errors.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['split','uid','curve_sha','segments','samples','max_P','max_V','max_A','max_duration'])
        for split in EXPECTED:
            result[split]=check(split,writer)
            print(split,result[split],flush=True)
    (R/'curve_errors.json').write_text(json.dumps(result,indent=2)+'\n')
    for split,n in EXPECTED.items():
        if result[split]['curves']!=n or result[split]['failures']:
            raise ValueError(split)
