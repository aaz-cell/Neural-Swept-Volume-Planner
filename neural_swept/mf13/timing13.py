"""Stop-arc ablation on retrospective cohorts. No held-out results used to select."""
from dataclasses import dataclass
from functools import partial
from bench13 import start,sha,OUT
import retime13
from verify13 import verify
from first13 import rows,write
from stats13 import generate,read_quality
from protocol import SAFE
from schedule13 import Policy

@dataclass(frozen=True)
class Retime:
    quality: bool=False
    only_gate: bool=True
    def second(self):
        return partial(retime13.backend,quality=self.quality)

def analyse(root):
    generate(['timing'],OUT/'timing')
    out=[]
    proof=read_quality(root)
    for split in ('original','hard','ipa'):
        for rep in range(3):
            records=rows(root,split,35,rep)
            for uid,v in records.items():
                for policy,baseline in [('RT','B4'),('QRT','QX')]:
                    a,b=v[policy],v[baseline]
                    if not (a.get('retime_called') or b.get('repair_front') or a.get('repair_front')):continue
                    rec=dict(split=split,repeat=rep,uid=uid,method=policy,base=baseline,
                         **{k:r for k,r in a.items() if k.startswith('retime_')},
                         rt=a['reason'],control=b['reason'],rt_ms=a['ms'],control_ms=b['ms'])
                    for arm,r in [('rt',a),('control',b)]:
                        if not r['success']:continue
                        q=proof[split,uid,r['initial_sha'],r['coef_sha']]
                        rec.update({arm+'_'+k:q[k] for k in ['jerk_xy','jerk_yaw','p110','stops','min_dt']})
                    out.append(rec)
    write(OUT/'timing'/'retime.csv',out)

if __name__=='__main__':
    assert SAFE==.09
    result=start('timing',['original','hard','ipa'],
        dict(B4=None,RT=Retime(),QX=Policy(mode='high',penalty=.0003,only_gate=True),QRT=Retime(True)),[35],3,
        ('timing13.py','retime13.py','smooth13.py','audit13.py','schedule13.py'),
        dict(scope='Stopped paths only, 15% bounded, .5% joint reduction, no worsening of either jerk, 2 ms minimum. RT vs B4; QRT vs QX. No tuning.',
             main_lock=sha(OUT/'protocol.json')))
    verify(result)
    analyse(result)
