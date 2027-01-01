"""Snapshot hashes in the MF13 worktree. Never refresh an existing seal."""
from pathlib import Path
import os, sys, hashlib, json, subprocess, csv
BASE=Path(os.environ['MF13_BASE'])
R=BASE/'results/mf12'
OUT=Path('results/mf13')
TAG='mf12-frozen-15a3cd0'
SHA='15a3cd0e488cb6f126c510dac086d829fc9f0457'
PARENT='602e6b693749c4eb253996a768fe1fb641fd1ed6'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*args):
    return subprocess.check_output(['git','-C',str(BASE),*args],text=True).strip()
def lock():
    assert git('rev-parse',TAG)==SHA and git('rev-parse',TAG+'^')==git('rev-parse','mf11-frozen-602e6b6')==PARENT
    assert not git('diff','--name-only',SHA,'--','neural_swept','docs/mf12*','results/mf12')
    files={}
    for path in [BASE/'neural_swept',R/'tasks',R/'tables',R/'replay/external',R/'replay/fresh/wc3',R/'freeze']:
        for p in sorted(path.rglob('*')):
            if p.is_file() and '__pycache__' not in str(p):files[str(p.relative_to(BASE))]=sha(p)
    for p in [*BASE.glob('docs/mf12*'),*R.glob('replay/*.so'),*R.glob('replay/compat/*'),*R.glob('runs/*/*/protocol.json'),*BASE.glob('results/mf*-build/*.so')]:
        if p.is_file():files[str(p.relative_to(BASE))]=sha(p)
    with (R/'freeze/tree.csv').open() as f:
        for row in csv.DictReader(f):
            path=row['path']
            if path in files:
                assert files[path]==row['sha256_or_symlink_target']==sha(R/'frozen'/PARENT/'tree'/path),path
    assert files['results/mf12/freeze/seal.json']=='4c6e566dae4cfb085044dd551ec7c07eeaa82f374cb7468b04b9255c02755dbe'
    data=dict(git=SHA,parent=PARENT,tag=TAG,root=str(BASE),files=files)
    dest=OUT/'freeze/assets.json'
    raw=json.dumps(data,indent=1,sort_keys=True)+'\n'
    if not dest.exists() and sys.argv[1]=='freeze':
        with dest.open('x') as f:f.write(raw)
    if dest.read_text()!=raw:
        old=json.loads(dest.read_text())['files']
        raise RuntimeError([f for f in files.keys()|old.keys() if old.get(f)!=files.get(f)])
    print('matched',len(files),sha(dest),flush=True)
if __name__=='__main__':lock()
