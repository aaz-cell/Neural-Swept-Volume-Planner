"""Select proposal parameters only on the dedicated development maps."""
from decision13 import one,immutable,choices
from schedule13 import Policy,experiment,describe,rows,write,sha
from verify13 import verify
import csv,json,numpy as np,sys
LAMBDA=.0003
MODES=('high','allow','adaptive')

def gate(mode='default',penalty=0.):
    return Policy(mode=mode,penalty=penalty,only_gate=True)
def stage1():
    return json.loads((one('compare')/'stage1.json').read_text())
def options():
    assert stage1()['S']=='B4','pre-registered B4 safety fallback path requires serial screen failure'
    configs=dict(B4=None,B3=None,C1=None,low=Policy(target=.106),regular=gate(penalty=LAMBDA),Jserial=Policy(penalty=LAMBDA))
    for mode in MODES:
        configs[mode]=gate(mode)
        configs['serial_'+mode]=Policy(mode=mode)
        configs['joint_'+mode]=gate(mode,LAMBDA)
    return configs

def develop():
    path=experiment('quality_dev',['dev'],options(),extra=dict(stage1=stage1(),lambda_seconds5=LAMBDA,
        choose='B4 alternative margin: keep within 1pp dev success of B4, then max p110, then lower mean. If none admissible use highest success for diagnosis only. Test factorial regardless of failures. No post refinement.'))
    summary=describe(path)
    verify(path)
    q={(r['uid'],r['coef_sha']):r for r in csv.DictReader((path/'quality.csv').open())}
    tasks=rows(path,'dev')
    for row in summary:
        a=row['arm']
        data=[q[u,v[a]['coef_sha']] for u,v in tasks.items() if v[a]['success']]
        row.update(p110=sum(int(r['p110']) for r in data),jerk_xy=np.mean([float(r['jerk_xy']) for r in data]),
                   jerk_yaw=np.mean([float(r['jerk_yaw']) for r in data]))
        print(a,row['passed'],row['p110'],row['jerk_xy'],row['jerk_yaw'])
    write(path/'quality_selection.csv',summary)
    baseline=next(r for r in summary if r['arm']=='B4')
    modes=[r for r in summary if r['arm'] in MODES]
    pool=[r for r in modes if r['passed']>=baseline['passed']-5]
    best=min(pool or modes,key=lambda r:(0 if pool else -r['passed'],-r['p110'],r['ms']))
    selection=dict(mode=best['arm'],penalty=LAMBDA,accepted=bool(pool),source=sha(path/'quality_selection.csv'))
    immutable(path/'choice.json',selection)
    print('locked quality',selection)
if __name__=='__main__':develop()
