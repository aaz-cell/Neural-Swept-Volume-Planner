"""Small review copy. Heavy, locally replayable NPZ/JSON and all stats stay in results."""
import csv, json, hashlib, shutil, sys
from pathlib import Path
from stats13 import source, OUT, DEST as T
from reproduce13 import check
from protocol import atomic

def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as src:
        for x in iter(lambda:src.read(1048576),b''):h.update(x)
    return h.hexdigest()

def publish():
    check()
    docs=Path('docs/mf13_assets')
    files={}
    batches={}
    def keep(path):
        files[str(path)]={'sha256':digest(path),'bytes':path.stat().st_size}
    def expose(path,shortname=None):
        keep(path)
        dest=docs/(shortname or path.name)
        shutil.copyfile(path,dest)
        keep(dest)
    for k in ('first','fixed','compare','quality_dev','primary','external','curve','timing','switchback'):
        root=source(k)
        lock=json.loads((root/'quality.lock.json').read_text())
        assert lock['protocol']==digest(root/'protocol.json') and lock['quality_sha']==digest(root/'quality.csv')
        batches[k]=dict(directory=str(root),**lock)
        for f in [*root.glob('*.csv'),*root.glob('*.json')]:keep(f)
    expose(OUT/'switchback/hypothesis.json','switchback_registration.json')
    keep(OUT/'switchback/confirm/manifest.json')
    expose(OUT/'switchback/declined.csv','declined.csv')
    expose(OUT/'clock'/source('switchback').name/'summary.csv','switchback_clock.csv')
    for name in ['smoke_final','formal','formal_resume','switchback','retime','diagnose','freeze_full']:
        path=OUT/'logs'/(name+'.log')
        if path.exists():keep(path)
    for k in ['summary','paired']:
        expose(OUT/'switchback/stats'/(k+'.csv'),'switchback_'+k+'.csv')
    for folder in ['tables','figures','timing','cases','freeze']:
        for f in (OUT/folder).iterdir():
            if f.is_file():keep(f)
    for f in (OUT/'clock').glob('*/*.*'):keep(f)
    for f in Path('neural_swept/mf13').iterdir():
        if f.is_file():keep(f)
    for f in [OUT/'protocol.json',docs/'protocol.json',*list((OUT/'build').glob('*.json'))]:keep(f)
    expose(OUT/'cases/index.json','case_index.json')
    expose(OUT/'cases/cases.csv')
    for f in [OUT/'cases/paired_cases.png',*(OUT/'figures').glob('*.png')]:expose(f)
    for k in ('first','posthoc','paired'):expose(source('first')/(k+'.csv'),'pilot_'+k+'.csv')
    for k in ('summary','stage_times','mechanism','fixed_intersection','intersection','paired','families','triggers','losses','failures','branches'):
        with (T/(k+'.csv')).open() as f:
            rd=csv.DictReader(f)
            with (docs/(k+'.csv')).open('w') as dst:
                out=csv.DictWriter(dst,rd.fieldnames)
                out.writeheader()
                for r in rd:
                    if k=='summary' or (int(r['budget'])==35 and int(r['repeat'])==0):
                        out.writerow(r)
        keep(docs/(k+'.csv'))
    for k in ['paired','summary']:expose(OUT/'timing'/(k+'.csv'),'retime_'+k+'.csv')
    expose(OUT/'clock'/source('primary').name/'summary.csv','clock.csv')
    expose(source('quality_dev')/'quality_selection.csv')
    for k in ('fixed','compare'):expose(source(k)/'dev_summary.csv',k+'.csv')
    summary={'path_rule':'relative to MF13 checkout. Coverage hashes include raw JSON and NPZ. See verify13.py.',
             'batches':batches,'files':files}
    atomic(docs/'index.json',(json.dumps(summary,indent=2,sort_keys=True)+'\n').encode())
    print('sealed local records',sum(b['attempts'] for b in batches.values()),'files',len(files))
if __name__=='__main__':publish()
