"""Freeze ALL decisions before the first confirmation repair."""
from develop13 import stage1,gate,Policy,choices,experiment,immutable,one,sha,verify
from inputs13 import manifest,prepare
from freeze13 import OUT
from bench13 import HERE,CPUS,SEED
import sys,json

MAIN=['original','hard','ipa','confirm','unseen']
EXTERNAL=['maps2','ros2','bonn','wc3']
def config():
    decision=json.loads((one('quality_dev')/'choice.json').read_text())
    mode,j=decision['mode'],decision['penalty']
    assert stage1()['S']=='B4'
    return dict(B2=None,B3=None,B4=None,**choices(),QG=gate(mode),QJ=gate(penalty=j),QX=gate(mode,j),
                L106=Policy(target=.106),SG=Policy(mode=mode),SJ=Policy(penalty=j),SX=Policy(mode=mode,penalty=j))

def freeze():
    cfg=config()
    from dataclasses import asdict
    from smooth13 import build
    docs=dict(
        protocol='MF13 static SE(2), fixed endpoint PVA and total duration, no learning. Experimental arms do not change defaults.',
        source={k:sha(HERE/k) for k in ['bench13.py','formal13.py','serial13.py','schedule13.py','develop13.py',
            'decision13.py','verify13.py','env.sh','smooth13.py','jerk13.hpp','audit13.py','inputs13.py','generate13.py','wc3hold13.py']},
        binary=sha(build()),freeze=sha(OUT/'freeze/assets.json'),train=[],dev=['dev'],confirm=['confirm','unseen'],
        manifests={k:sha(prepare(k)) for k in MAIN+EXTERNAL+['dev','pilot']},
        sites=sha(manifest('unseen').parent/'lock.json'),
        decisions={k:sha(one(k)/f) for k,f in [('fixed','selection.json'),('compare','stage1.json'),('quality_dev','choice.json')]},
        chosen=stage1(),configs={k:asdict(v) if v else k for k,v in cfg.items()},
        main=MAIN,supplemental=EXTERNAL,cpus=CPUS,threads=1,seed=SEED,first=0,
        design=dict(primary=[list(cfg),[35],3],external=[['B3','B4','C1','QX'],[35],3],
                    curve=[['B3','B4','C1','C2','C3','QX'],[10,20,50,100],3]),
        hypothesis='C1 vs B4, QX vs B4, QG vs B4, QJ vs B4. Auxiliary C2,C3 vs C1, SX vs C1, C1 vs L106. C2 fixed, C3 reserve from 4 size strata. First round primary; never union.',
        statistics='5000 cluster resamples, seed 130219, descriptive if <8 sites. Quality on joint successes, plus fixed B3/B4/C1/QX common subset. Groups separate. Paired percentile intervals.',
        safety='Only joint on time, integer code=1 and replay, 90 mm, limits 1.25/2.1/1.55/4.5, PVA and total time 1e-7. Extra replay veto only; no post-processing.',
        success='difference >= -0.5pp original and >=498 hard. Require CI lower >=-1pp on new sets separately.',
        latency='original and hard: mean,p95 <= 105% B4 and p95 <=35 ms; hard mean goal <=80% B4',
        quality='original and hard p110 per full cohort >=5pp above B4. Both jerk mean ratios hard <=.90, original <=1.05. Report losses and IPA separately.')
    immutable(OUT/'protocol.json',docs)
    h=sha(OUT/'protocol.json')
    f=OUT/'protocol.sha256'
    if f.exists():assert f.read_text().split()[0]==h
    else:f.write_text(h+'  protocol.json\n')
    print('formal lock',h,flush=True)
    return docs,h

def formal(stages):
    docs,h=freeze()
    for stage in stages:
        if stage=='lock':continue
        names,caps,reps=docs['design'][stage]
        policies=config()
        path=experiment(stage,EXTERNAL if stage=='external' else MAIN,
                        {k:policies[k] for k in names},caps,reps,dict(protocol=h))
        verify(path)
if __name__=='__main__':formal(sys.argv[1:] or ['primary','external','curve'])
