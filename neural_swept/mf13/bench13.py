"""Independent, shuffled comparisons, one rotating CPU-pinned process per worker."""
from pathlib import Path
import os,sys,hashlib,json,io,random,multiprocessing as mp,time,traceback
import numpy as np
from inputs13 import prepare,load,batches,manifest,BASE
from protocol import atomic,sha
from serial13 import run
from freeze13 import SHA,PARENT,OUT
HERE=Path(__file__).resolve().parent
CPUS=[*range(12,32),*range(40,52)]
SEED=130731

def save(path,data):
    def conv(o):
        if isinstance(o,np.generic):return o.item()
        raise TypeError(type(o))
    atomic(path,json.dumps(data,default=conv,allow_nan=False).encode())

def lock(label,splits,arms,caps,reps,files=(),options=None):
    cfg=dict(base=SHA,mf11=PARENT,stage=label,methods=arms,rounds=reps,cap_ms=caps,
        cpus=CPUS,threads=1,seed=SEED,bootstrap=[130219,5000],configuration=options or {},
        inputs={k:sha(prepare(k)) for k in [*splits,'pilot']},
        sources={f:sha(HERE/f) for f in ('bench13.py','inputs13.py','serial13.py','env.sh',*files)},
        freeze=sha(OUT/'freeze/assets.json'),history=sha(BASE/'results/mf11/tables/task_index.csv'),
        primary='round 0, 35 ms, all attempts incl failures. Paired fixed map clusters. No pooling.',
        timing='perf_counter; online before input copy to actual return, separate veto11.control',
        criteria=dict(clearance_mm=90,limits=[1.25,2.1,1.55,4.5],pva_s=1e-7,
            original_delta_pp=-.5,hard_n=498,confirm_low_pp=-1,
            mean_p95_ratio=1.05,p95_ms=35,hard_mean_goal=.80,
            margin_mm=110,margin_delta_pp=5,jerk_ratio_hard=.90,jerk_ratio_original=1.05,
            ipa='no universal recommendation if fine-grid regression',control='B4'))
    raw=(json.dumps(cfg,sort_keys=True,indent=2)+'\n').encode()
    slug=hashlib.sha256(raw).hexdigest()
    path=OUT/'runs'/label/slug[:16]
    path.mkdir(parents=True,exist_ok=True)
    if (path/'protocol.json').exists():assert (path/'protocol.json').read_bytes()==raw
    else:
        atomic(path/'protocol.json',raw)
        atomic(path/'protocol.sha256',(slug+'  protocol.json\n').encode())
        for f in cfg['sources']:atomic(path/'source'/f,(HERE/f).read_bytes())
    print('locked',path,slug,flush=True)
    return path

def init(q,configs):
    global CONFIG
    cpu=q.get()
    os.sched_setaffinity(0,[cpu])
    CONFIG=configs
    g,[(m,sc)]=load('pilot',batches('pilot')[0])
    for a in CONFIG:run(a,g,sc,500,CONFIG[a])

def work(job):
    split,rec,offset,path,cap,rep=job
    f=path/split/str(cap)/str(rep)/f"{rec['key']}_{offset}"
    log=f.with_suffix('.json')
    curves=f.with_suffix('.npz')
    if log.exists():
        if not curves.exists():raise OSError(curves)
        return
    start=time.perf_counter()
    g,batch=load(split,rec)
    prep=(time.perf_counter()-start)*1000
    data=[];archive={}
    for m,sc in batch[offset:offset+5]:
        uid=m['uid']
        seed=int(hashlib.sha256(uid.encode()).hexdigest()[:8],16)+SEED+rep
        order=list(CONFIG)
        random.Random(seed).shuffle(order)
        for pos,a in enumerate(order):
            try:r,p=run(a,g,sc,cap,CONFIG[a])
            except Exception:
                save(f.with_suffix('.exception'),dict(uid=uid,arm=a,trace=traceback.format_exc()))
                raise
            r['before_research']=r.pop('initial','')
            r.update(uid=uid,method=a,dataset=m['dataset'],map=str(m['map']),split=split,shape=sc[0],
                     budget=cap,order=pos,repeat=rep,cpu=min(os.sched_getaffinity(0)),seed=seed,
                     slot=m['slot'],initial_sha=m['curve_sha'],batch=rec['key'],body_sha=m['body_sha'],
                     initial=m['initial_status'],evidence=m['evidence'],n=m['n'],resolution=g.r,
                     archive=str(curves.relative_to(path)),map_load_ms=prep)
            if p is not None:
                c,t=p.coefficients,p.durations
                h=hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest()
                r['coef_sha']=h
                archive[h+'_c']=c
                archive[h+'_t']=t
            if r.get('wrong') or r['online_ok']!=r['success']:
                save(f.with_suffix('.alert'),r)
                raise RuntimeError((uid,a,'audit veto'))
            data.append(r)
    buf=io.BytesIO()
    np.savez(buf,**archive)
    atomic(curves,buf.getvalue())
    save(log,data)

def start(label,splits,configs,caps=(35,),reps=1,files=(),options=None):
    path=lock(label,splits,list(configs),caps,reps,files,options)
    q=mp.Queue()
    for cpu in CPUS:q.put(cpu)
    # Load a pilot before forking. No inference, process startup or static map I/O is timed.
    load('pilot',batches('pilot')[0])
    with mp.get_context('fork').Pool(len(CPUS),initializer=init,initargs=(q,configs)) as pool:
        for cap in caps:
            for rep in range(reps):
                for split in splits:
                    if sha(manifest(split))!=json.loads((path/'protocol.json').read_text())['inputs'][split]:
                        raise RuntimeError('changed input')
                    jobs=[(split,r,k,path,cap,rep) for r in batches(split) for k in range(0,len(r['tasks']),5)]
                    tic=time.perf_counter()
                    for i,_ in enumerate(pool.imap_unordered(work,jobs),1):
                        if i%300==0 or i==len(jobs):print(split,cap,rep,i,len(jobs),round(time.perf_counter()-tic,2),flush=True)
    atomic(path/'complete',b'ok\n')
    return path

if __name__=='__main__':
    start('first',['original','hard','ipa'],dict.fromkeys(['B2','B3','B4','C1']))
