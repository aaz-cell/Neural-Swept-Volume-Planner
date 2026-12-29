"""Build and verify an offline research bundle without changing Git."""
from dual6 import out, models6, root, rows6
import zipfile
import hashlib
import json
import subprocess
import platform
from importlib.metadata import version

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def package():
    totals={}
    for tag in 'main gates confirm serial grid clock oracle loss trigger'.split():
        rows=rows6(tag)
        totals[tag]=dict(attempts=len(rows),passed=sum(int(r['success']) for r in rows),
                         wrong=sum(int(r['wrong']) for r in rows))
    files=list((root/'docs').glob('neural_swept_mf6*.md'))
    for base in [root/'neural_swept/mf6',models6,out]:
        for p in base.rglob('*'):
            if not p.is_file() or p.suffix not in '.py .cpp .sh .json .csv .log .npz .pt .ckpt .pkl .pdf .gif .svg .png'.split():
                continue
            if base==out and p.relative_to(out).parts[0] in ['fresh','final_smoke','checkrun','build5','mpl','manifest.json']:
                continue
            files.append(p)
    def name(p):
        if p.is_relative_to(models6):return 'models/mf6/'+str(p.relative_to(models6))
        if p.is_relative_to(out):return 'results/mf6/'+str(p.relative_to(out))
        return str(p.relative_to(root))
    manifest=out/'manifest.json'
    data=dict(base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
              python=platform.python_version(),packages={k:version(k) for k in ['torch','scipy','numpy','osqp','matplotlib','Pillow','shapely']},
              totals=totals,sha256={name(p):sha(p) for p in sorted(files)})
    manifest.write_text(json.dumps(data,indent=2))
    target=out/'MF6-evidence.zip'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(files+[manifest]):z.write(p,name(p))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        print(len(z.namelist()),target.stat().st_size)
    print(sha(target))
    (out/'MF6-evidence.sha256').write_text(sha(target)+'  '+target.name+'\n')
if __name__=='__main__':package()
