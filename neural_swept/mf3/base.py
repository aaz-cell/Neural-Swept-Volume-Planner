"""Paired MF2 reruns on archived inputs. One atomic shard per instance."""

import os, sys, json, csv, platform, hashlib, subprocess, time, multiprocessing as mp, zipfile
from pathlib import Path
import numpy as np
from regions2 import ROOT, SHAPES, partition
from engine import CFG, evaluate, shape
from solver import solve, verify, objective, mask
from run import dump, write

OUT = Path(os.environ.get("MF3_OUT", ROOT / "results/mf3")).resolve()
D = Path(__file__).parent


def inputs():
    d = ROOT / "results/mf2/clear/raw"
    if not d.exists():
        d = OUT / "archive/results/mf2/clear/raw"
        if not d.exists():
            with zipfile.ZipFile(ROOT / "results/mf2/MF2-clear.zip") as z:
                for f in z.namelist():
                    if f.startswith("results/mf2/clear/raw/") and f.endswith(".json"):
                        z.extract(f, OUT / "archive")
    return sorted(d.glob("*.json"))


def scene(file):
    z = json.loads(file.read_text())
    return (z["name"], *[np.array(z[k], float) for k in ["q", "dt", "obstacles"]])


BASE = "E0 E2 E5 E7 E8 E9 G5".split()
CONFIG = CFG | dict(groups=CFG["groups"] | {"G5": ["adaptive", "hard_min", "local"]})


def shard(task):
    file, folder = task
    path = folder / file.name
    if path.exists():
        return
    s = scene(file)
    shape(s[0])
    rng = np.random.default_rng(
        int(hashlib.sha256(file.name.encode()).hexdigest()[:8], 16)
    )
    rows = []
    tr = {}
    for budget in ("fixed", "long"):
        for key in rng.permutation(BASE):
            r, t = solve(s, key, budget, CONFIG)
            rows.append(dict(id=file.stem, **r))
            tr[budget + key] = t
    dump(path.with_suffix(".tmp"), dict(rows=rows, trace=tr))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    folder = OUT / "baseline"
    folder.mkdir(parents=True, exist_ok=True)
    files = inputs()
    assert len(files) == 420
    with mp.Pool(12) as pool:
        for i, _ in enumerate(pool.imap(shard, [(f, folder) for f in files])):
            if i % 50 == 0:
                print(i, flush=True)
    rows = [a for f in files for a in json.loads((folder / f.name).read_text())["rows"]]
    write(OUT / "baseline.csv", rows)
    for k in BASE:
        a = [r for r in rows if r["method"] == k]
        print(
            k,
            *[
                sum(r["success"] for r in a if r["budget"] == b)
                for b in ["fixed", "long"]
            ],
            np.mean([r["total_ms"] for r in a if r["budget"] == "long"])
        )
