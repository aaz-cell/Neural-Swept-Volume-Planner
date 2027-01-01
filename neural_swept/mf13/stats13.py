"""Map-clustered, UID-paired summaries. Round zero always primary."""
import csv,gzip,json,sys,itertools,os
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from freeze13 import OUT,sha
from first13 import rows,write

DEST=OUT/'tables'
LEVELS=(90,95,100,110,120,140)
JERK=('jerk_xy','jerk_yaw')
FIELDS='''split dataset map uid shape initial evidence resolution n method budget repeat seed cpu order success reason online_ok late_result wrong ms over sync_ms sync_ok
audit_ms verify_ms b3_reason b3_raw b3_exit b3_evals b3_hit b3_steps b3_native_ms b3_area_ms b3_ms decision_ms sub_ms
b4_request fallback b4_enter b4_left_ms b4_ms switched_ms b4_steps before_research pre_ms portal_ms events_ms qp_ms refit_ms inserted repair_front front_ms reconstructed stop_count new_knots
raw_reason steps queries total_steps total_queries area_checks area_ms integer_code integer_ms third_inside veto_ms veto_code replay_code extra_why recheck_ok lower
length lateral rms_xy rms_yaw speed omega acc alpha dynamic join limit_upper stops segments min_dt short_ratio peak_by_stop_xy peak_by_stop_yaw peak_dt_xy peak_dt_yaw max_segment_xy max_segment_yaw jerk_xy jerk_yaw pva_err seam_err time_err
endpoint110 endpoint_clearance p90 p95 p100 p110 p120 p140 status90 status95 status100 status110 status120 status140
initial_sha body_sha coef_sha batch slot archive protocol'''.split()
def mean(x):
    return float(np.mean(x)) if len(x) else None
def stats(x,name):
    if not len(x):return {}
    y=np.percentile(x,[50,90,95,99])
    return {name:mean(x),'max_'+name:max(x),**{f'p{k}_{name}':v for k,v in zip((50,90,95,99),y)}}
def frac(a,b):
    return a/b if b else None
def arr(data,k):
    return np.array([float(r.get(k) or 0) for r in data])
def source(label):
    paths=list((OUT/'runs'/label).glob('*/complete'))
    if len(paths)!=1:raise ValueError((label,paths))
    return paths[0].parent

def summary(a):
    good=[r for r in a if r['success']]
    failed=[r for r in a if not r['success']]
    certified=[r for r in a if r['evidence']=='feasible']
    viol=[r for r in a if r['initial'] not in ('verified','unknown')]
    allowed=[r for r in good if r['endpoint110']]
    back=[r for r in a if r['fallback']]
    post=[r for r in a if r.get('sub_ms') and r['b3_ms']>r['sub_ms']]
    return dict(n=len(a),passed=len(good),rate=len(good)/len(a),online=sum(r['online_ok'] for r in a),
          timeout=sum(r['reason']=='timeout' for r in a),wrong=sum(r['wrong'] for r in a),
          unresolved=sum('unresolved' in r['reason'] for r in a),over_mean=mean(arr(a,'over')),
          over_max=max(arr(a,'over')),late=sum(r['late_result'] for r in a),sync_ok=sum(r['sync_ok'] for r in a),
          feasible=len(certified),feasible_ok=sum(r['success'] for r in certified),
          violated=len(viol),repaired=sum(r['success'] for r in viol),
          initial_safe=sum(r['initial']=='verified' for r in a),
          safe_ok=sum(r['initial']=='verified' for r in good),
          unknown=sum(r['initial']=='unknown' for r in a),
          endpoint110=len(allowed),ep110_pass=sum(r['p110'] for r in allowed),
          fallback=len(back),rescued=sum(r['success'] for r in back),
          entered=sum(r['b4_enter'] for r in a),inserted=sum(bool(r.get('inserted')) for r in a),
          search=sum(bool(r.get('repair_front')) for r in a),reconstructed=sum(r['reconstructed'] for r in a),
          reconstructed_ok=sum(r['reconstructed'] for r in good),
          soft_over=len(post),late_b3=sum(not r['fallback'] and r['success'] for r in post),
          **stats(arr(a,'ms'),'ms'),**stats(arr(a,'sync_ms'),'sync_ms'),
          **stats(arr(a,'audit_ms'),'audit_ms'),success_ms=mean(arr(good,'ms')),failure_ms=mean(arr(failed,'ms')),
          **{f'p{v}':int(sum(r['p'+str(v)] for r in good)) for v in LEVELS},
          **{f'unknown{v}':sum(r['status'+str(v)]=='unresolved' for r in good) for v in LEVELS},
          **{f'witness{v}':sum(r['status'+str(v)]=='witness' for r in good) for v in LEVELS},
          **{k:mean(arr(good,k)) for k in ('lower','length','lateral','speed','acc','omega','alpha','stops','rms_xy','rms_yaw')},
          **{k:mean(arr(a,k)) for k in ('total_steps','total_queries')},
          **stats(arr(good,'jerk_xy'),'jerk_xy'),**stats(arr(good,'jerk_yaw'),'jerk_yaw'))

def stages(a):
    back=[r for r in a if r['fallback']]
    gate=[r for r in a if r['b4_enter']]
    return dict(n=len(a),**{k:mean(arr(a,k)) for k in ('ms','decision_ms','b3_ms','b3_area_ms','b3_native_ms',
           'switched_ms','b4_ms','pre_ms','portal_ms','events_ms','qp_ms','refit_ms','front_ms','integer_ms',
           'third_inside','veto_ms','audit_ms','sync_ms')},
           requested=sum(r['b4_request'] for r in a),gate=len(gate),fallback=len(back),entry_left=mean(arr(back,'b4_left_ms')),
           switch_cond=mean(arr(back,'switched_ms')),fallback_cond=mean(arr(back,'b4_ms')),
           correction_count=sum(r['b4_steps']>0 for r in gate),
           insertion_count=sum(bool(r.get('inserted')) for r in gate),
           insertion_attempt_ms=mean(arr([r for r in gate if r.get('refit_ms')],'refit_ms')),
           research_count=sum(bool(r.get('repair_front')) for r in gate),
           research_cond_ms=mean(arr([r for r in gate if r.get('repair_front')],'front_ms')),
           b4_correction_ms=mean([r.get('events_ms',0)+r.get('qp_ms',0) for r in gate]))
def ci(x,name):
    finite=x[np.isfinite(x)]
    if len(finite)<.95*len(x):return {}
    l,h=np.percentile(finite,[2.5,97.5])
    return {name+'_lo':l,name+'_hi':h}

class Bootstrap:
    """Map repetitions are weights for the complete sample including failures."""
    def __init__(self,data):
        keys=[(r['dataset'],r['map']) for r in data]
        idx={v:k for k,v in enumerate(sorted(set(keys)))}
        self.m=len(idx)
        self.i=np.array([idx[v] for v in keys])
        self.pool={}
        if self.m>=8:
            rng=np.random.default_rng(130219)
            self.w=rng.multinomial(self.m,np.full(self.m,1/self.m),5000).astype(float)
            self.n=self.total(np.ones(len(keys)))
    def total(self,x):
        return self.w @ np.bincount(self.i,weights=x,minlength=self.m)
    def q95(self,name,x):
        if name not in self.pool:
            order=np.argsort(x)
            ix=self.i[order]
            t=x[order]
            out=[]
            for first in range(0,len(self.n),256):
                w=self.w[first:first+256,ix].astype(np.int32)
                np.cumsum(w,axis=1,out=w)
                at=.95*(w[:,-1]-1)
                lo=np.floor(at).astype(int)
                hi=np.ceil(at).astype(int)
                out.append(t[(w<=lo[:,None]).sum(1)]*(hi-at)+t[(w<=hi[:,None]).sum(1)]*(at-lo)+(lo==hi)*t[(w<=lo[:,None]).sum(1)])
            self.pool[name]=np.concatenate(out)
        return self.pool[name]

def compare(a,b,boot=None,mask=None):
    assert [r['uid'] for r in a]==[r['uid'] for r in b]
    x=arr(a,'success').astype(bool);y=arr(b,'success').astype(bool)
    common=(x&y) if mask is None else mask
    assert not (common&~(x&y)).any()
    dx=x.astype(float)-y
    ta,tb=arr(a,'ms'),arr(b,'ms')
    da=arr(a,'p110')-arr(b,'p110')
    joint=np.flatnonzero(common)
    at=np.array([r['reason']=='timeout' for r in a])
    bt=np.array([r['reason']=='timeout' for r in b])
    rec=dict(method=a[0]['method'],base=b[0]['method'],n=len(a),win=sum(x&~y),loss=sum(y&~x),
             both=sum(x&y),neither=sum(~x&~y),loss_timeout=sum(at&y),win_timeout=sum(bt&x),
             timeout_plus=sum(at&~bt),timeout_minus=sum(bt&~at),net=int(dx.sum()),delta_pp=100*mean(dx),
             delta_ms=mean(ta-tb),mean_ratio=mean(ta)/mean(tb),p95_ratio=np.percentile(ta,95)/np.percentile(tb,95),
             common=len(joint),common_ms=mean(ta[joint]),common_base_ms=mean(tb[joint]),
             same_curve=sum(a[i]['coef_sha']==b[i]['coef_sha'] for i in joint),
             margin_pp=100*mean(da),common_p110=sum(a[i]['p110'] for i in joint),common_base_p110=sum(b[i]['p110'] for i in joint),
             clusters=boot.m if boot else len({(r['dataset'],r['map']) for r in a}))
    infer=boot and boot.m>=8
    if infer:
        rec.update(ci(100*boot.total(dx)/boot.n,'delta_pp'))
        rec.update(ci(100*boot.total(da)/boot.n,'margin_pp'))
        rec.update(ci(boot.total(ta-tb)/boot.n,'delta_ms'))
        rec.update(ci(boot.total(ta)/boot.total(tb),'mean_ratio'))
        rec.update(ci(boot.q95(rec['method'],ta)/boot.q95(rec['base'],tb),'p95_ratio'))
    if len(joint):
        for k in ['length','rms_xy','lateral','stops','min_dt','lower','p95','p100','p120','p140',*JERK]:
            v,z=arr(a,k)[joint],arr(b,k)[joint]
            rec.update({k:mean(v),'base_'+k:mean(z)})
            if k not in JERK:continue
            d=v-z
            rec.update(stats(v,k));rec.update(stats(z,'base_'+k))
            rec.update({k+'_ratio':frac(mean(v),mean(z)),k+'_delta':mean(d),
                        k+'_worse':mean(d>1e-10),k+'_max_delta':max(d),
                        k+'_worst_uid':a[joint[np.argmax(d)]]['uid']})
            if infer:
                tot=boot.total(common)
                av=boot.total(arr(a,k)*common)
                bv=boot.total(arr(b,k)*common)
                with np.errstate(invalid='ignore',divide='ignore'):
                    rec.update(ci((av-bv)/tot,k+'_delta'))
                    rec.update(ci(av/bv,k+'_ratio'))
    return rec

def annotate(r,quality,path):
    r['protocol']=path.name
    # B3-only has no scheduler. Only serial policies can request a second attempt.
    if r['method'] in ['B3','B2']:r['b4_request']=0
    if r['success']:
        q=quality[r['split'],r['uid'],r['initial_sha'],r['coef_sha']]
        r.update(q)
    return r

def read_quality(path):
    assert json.loads((path/'quality.lock.json').read_text())['quality_sha']==sha(path/'quality.csv')
    records={}
    with (path/'quality.csv').open() as f:
        for r in csv.DictReader(f):
            records[r['split'],r['uid'],r['initial_sha'],r['coef_sha']]={k:(v if k.startswith('status') or k=='dyadic_status' else float(v)) for k,v in r.items() if k not in ('uid','split','initial_sha','coef_sha')}
    return records

def group(records,key):
    d=defaultdict(list)
    for r in records:d[key(r)].append(r)
    return d

def branch(r):
    if r.get('repair_front'):return 'research'
    if r.get('inserted'):return 'inserted'
    if r.get('b4_enter'):return 'original_support'
    return 'first_only'

def generate(tags,target,only=None):
    target.mkdir(parents=True,exist_ok=True)
    tables=defaultdict(list)
    def add(k,**r):tables[k].append(r)
    with gzip.open(target/'per_uid.csv.gz','wt',compresslevel=2) as f:
        writer=csv.DictWriter(f,FIELDS,extrasaction='ignore')
        writer.writeheader()
        for tag in tags:
            path=source(tag)
            cfg=json.loads((path/'protocol.json').read_text())
            if tag in ('primary','external','curve'):
                assert cfg['configuration']['analysis']['protocol']==sha(OUT/'protocol.json')
            proof=read_quality(path)
            print(path,'quality',len(proof),flush=True)
            for split in cfg['inputs']:
                if not (path/split).is_dir() or (only and split!=only):continue
                for cap,rep in itertools.product(cfg['cap_ms'],range(cfg['rounds'])):
                    raw=rows(path,split,cap,rep)
                    arms=cfg['methods']
                    data={a:[annotate(v[a],proof,path) for v in raw.values()] for a in arms}
                    keys=dict(split=split,budget=cap,repeat=rep,protocol=path.name)
                    full=cap==35 and rep==0
                    boot=Bootstrap(data[arms[0]]) if not rep else None
                    for arm,records in data.items():
                        ident=dict(**keys,method=arm)
                        writer.writerows(records)
                        add('summary',**ident,**summary(records))
                        add('stage_times',**ident,**stages(records))
                        for code,fails in group([r for r in records if not r['success']],lambda r:r['reason']).items():
                            add('failures',**ident,reason=code,n=len(fails),ms=mean(arr(fails,'ms')))
                        if full:
                            for name,grp in group(records,lambda r:r['dataset']).items():
                                add('families',**ident,dataset=name,**summary(grp))
                            for name,grp in group(records,branch).items():
                                add('branches',**ident,branch=name,**summary(grp))
                            for code,grp in group([r for r in records if r['fallback']],lambda r:r['b3_reason']).items():
                                add('triggers',**ident,trigger=code,**summary(grp),entry_left=mean(arr(grp,'b4_left_ms')))
                            for r in records:
                                if not r['success']:continue
                                add('quality',**ident,uid=r['uid'],branch=branch(r),**{k:r[k] for k in (*JERK,'stops','min_dt','peak_by_stop_xy','peak_by_stop_yaw','lateral','lower','endpoint110','coef_sha',*[f'status{i}' for i in LEVELS])})
                        if 'B4' in data and arm!='B4':
                            for b in ['B4','B3','C1','QG','QJ','L106','SG','SJ','QX']:
                                if b=='QX' and arm!='QRT':continue
                                if b not in data or arm==b:continue
                                if b=='B3' and arm not in ['C1','QX','B4','C2','C3']:continue
                                if b=='C1' and arm not in ['C2','C3','L106','SG','SJ','SX','QX']:continue
                                if b in ['QG','QJ'] and arm!='QX':continue
                                if b=='L106' and arm!='C1':continue
                                if b in ['SG','SJ'] and arm!='SX':continue
                                add('paired',**keys,**compare(records,data[b],boot))
                                if full:
                                    losses=[r for r,bx in zip(records,data[b]) if not r['success'] and bx['success']]
                                    for r in losses:
                                        add('losses',**ident,base=b,**{k:r.get(k) for k in ('uid','reason','ms','b3_reason','b3_ms','b4_left_ms','b4_ms','before_research','inserted','repair_front')})
                    if full and all(k in data for k in ('B3','B4','C1','QX')):
                        mask=np.logical_and.reduce([arr(data[k],'success').astype(bool) for k in ['B3','B4','C1','QX']])
                        for k in ('B3','C1','QX'):
                            add('intersection',**keys,**compare(data[k],data['B4'],boot,mask))
                        fixed=np.logical_and.reduce([arr(data[k],'success').astype(bool) for k in ['B3','B4','QX']])
                        for k in ('B3','QX'):
                            add('fixed_intersection',**keys,**compare(data[k],data['B4'],boot,fixed))
                    if full:
                        for a,b in [('C1','B4'),('QX','B4'),('SX','C1'),('C1','L106')]:
                            if not {a,b}<=data.keys():continue
                            joint=[(aa,bb) for aa,bb in zip(data[a],data[b]) if aa['success'] and bb['success']]
                            for (x,y),pairs in group(joint,lambda ab:(branch(ab[0]),branch(ab[1]))).items():
                                row=dict(**keys,method=a,base=b,left=x,right=y,n=len(pairs))
                                for k in (*JERK,'p110','stops'):
                                    row[k]=mean([r[k] for r,t in pairs])
                                    row['base_'+k]=mean([t[k] for r,t in pairs])
                                    row['sum_delta_'+k]=sum(r[k]-t[k] for r,t in pairs)
                                add('mechanism',**row)
                    print(split,cap,rep,len(raw),flush=True)
    for k,d in tables.items():write(target/(k+'.csv'),d)
    print('tables',target,flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:generate(sys.argv[1:],OUT/('check_'+sys.argv[1]))
    else:generate(['primary','external','curve'],DEST)
