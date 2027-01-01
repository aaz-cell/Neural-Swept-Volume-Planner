"""Compare every frozen curve to independent monomial evaluation on CPU 5."""
import csv
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
from protocol import coeff

R = Path('results/mf12/realtime')
SEED = 120626
LIMIT = 1e-7
EXPECTED = {'pilot':50, 'hard':500, 'original':3050}


def check(split, probe, writer):
    folder=R.parent/'tasks'/split
    rng=np.random.default_rng(SEED)
    mfile=(folder/'manifest.json').read_bytes()
    counts=dict(curves=0,samples=0,max_P=0.,max_V=0.,max_duration=0.,failures=0,
                manifest_sha256=hashlib.sha256(mfile).hexdigest())
    for group in json.loads(mfile):
        f=folder/f"map{group['key']}.npz"
        if hashlib.sha256(f.read_bytes()).hexdigest()!=group['sha']:
            raise ValueError(f)
        with np.load(f,allow_pickle=False) as data:
            for m in group['tasks']:
                k=m['slot']
                t=np.ascontiguousarray(data[f'{k}_t'],dtype=np.float64)
                c=np.ascontiguousarray(coeff(data[f'{k}_q'],t),dtype=np.float64)
                if hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest()!=m['curve_sha']:
                    raise ValueError(f"curve mismatch: {m['uid']}")
                knots=np.r_[0.,np.cumsum(t)]
                inside=knots[1:-1]
                ts=np.r_[knots,np.nextafter(inside,-np.inf),np.nextafter(inside,np.inf),
                         knots[:-1]+.5*t,rng.uniform(0.,knots[-1],32)]
                probe.stdin.write(struct.pack('=II',len(t),len(ts))+t.tobytes()+c.tobytes()+ts.tobytes())
                probe.stdin.flush()
                out=np.frombuffer(probe.stdout.read((1+6*len(ts))*8),dtype=np.float64)
                if len(out)!=1+6*len(ts) or not np.isfinite(out).all():
                    raise ValueError('invalid probe output')
                # MF11 common evaluation uses the segment on the left at interior knots.
                # The adapter chooses the right. Check that continuity also holds there.
                idx=np.searchsorted(knots[1:],ts).clip(max=len(t)-1)
                u=ts-knots[idx]
                b=u[:,None]**np.arange(6)
                pose=np.einsum('ij,ijk->ik',b,c[idx])
                vel=np.einsum('ij,ijk->ik',b[:,:-1]*np.arange(1,6),c[idx,1:])
                actual=out[1:].reshape(-1,6)
                dp=float(np.max(np.abs(actual[:,:3]-pose)))
                dv=float(np.max(np.abs(actual[:,3:]-vel)))
                dt=float(abs(out[0]-t.sum()))
                writer.writerow([split,m['uid'],m['curve_sha'],len(t),len(ts),dp,dv,dt])
                counts['curves']+=1
                counts['samples']+=len(ts)
                counts['failures']+=int(max(dp,dv,dt)>LIMIT)
                for key,num in [('max_P',dp),('max_V',dv),('max_duration',dt)]:
                    if num>counts[key]:
                        counts[key]=num
                        counts[key+'_uid']=m['uid']
    return counts


def main():
    if os.sched_getaffinity(0)!={5}:raise ValueError('Use taskset -c 5')
    report=dict(seed=SEED,limit=LIMIT,cpu=5,quantities=['position_xy_yaw','velocity_xy_omega','duration'])
    with subprocess.Popen([R/'build/check_curves'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as probe:
        with (R/'curve_errors.csv').open('w',newline='') as log:
            writer=csv.writer(log)
            writer.writerow(['split','uid','curve_sha','segments','samples','max_P','max_V','max_duration'])
            for split in EXPECTED:
                report[split]=check(split,probe,writer)
                print(split,report[split],flush=True)
        probe.stdin.close()
        if probe.wait()!=0:raise RuntimeError('probe execution error')
    (R/'curve_errors.json').write_text(json.dumps(report,indent=2)+'\n')
    for split,n in EXPECTED.items():
        if report[split]['curves']!=n or report[split]['failures']:
            raise ValueError(split)


if __name__=='__main__':
    main()
