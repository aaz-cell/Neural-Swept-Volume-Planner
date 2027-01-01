"""Use the locked MF13 treatment choices even when development timings drift."""
from pathlib import Path
import json,sys
from formal13 import OUT, HERE, sha, prepare, manifest, Policy, experiment, verify, CPUS, SEED
from decision13 import immutable
from smooth13 import build

REFERENCE='bf8c3571e423cb039e940175fd087a9bfb4f3da82990bdd920e83575bbcdb025'
def check():
    template=Path('docs/mf13_assets/protocol.json')
    if sha(template)!=REFERENCE:raise ValueError('unexpected original registration')
    d=json.loads(template.read_text())
    for k,v in d['source'].items():
        if sha(HERE/k)!=v:raise ValueError(k)
    for k,v in d['manifests'].items():
        if sha(prepare(k))!=v:raise ValueError('wrong task manifest '+k)
    if d['sites']!=sha(manifest('unseen').parent/'lock.json'):raise ValueError('sites')
    if CPUS!=d['cpus'] or SEED!=d['seed']:raise ValueError('different timing conditions')
    if d['binary']!=sha(build()) or d['freeze']!=sha(OUT/'freeze/assets.json'):
        raise RuntimeError('Different compiler output, paths or baseline. Keep separate and register a new study.')
    immutable(OUT/'protocol.json',d)
    digest=OUT/'protocol.sha256'
    if not digest.exists():digest.write_text(REFERENCE+'  protocol.json\n')
    if sha(OUT/'protocol.json')!=digest.read_text().split()[0] or sha(OUT/'protocol.json')!=REFERENCE:
        raise RuntimeError('refuse to merge batches')
    return d

def replay(stages):
    d=check()
    for label in stages:
        if label=='lock':continue
        names,caps,reps=d['design'][label]
        cfg={k:Policy(**d['configs'][k]) if isinstance(d['configs'][k],dict) else None for k in names}
        groups=d['supplemental'] if label=='external' else d['main']
        path=experiment(label,groups,cfg,caps,reps,dict(protocol=REFERENCE))
        verify(path)
if __name__=='__main__':replay(sys.argv[1:] or ['primary','external','curve'])
