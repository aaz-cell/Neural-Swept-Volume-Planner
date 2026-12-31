"""Matched shape and scale queries. No tuned threshold, solver, or discarded failure."""

from collections import Counter
import ast, hashlib, io, json, sys, zipfile
from pathlib import Path
from functools import partial
from typing import NamedTuple
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt
import maps2
from trial11 import scene_hash
from protocol import (
    OUT,
    Grid,
    read,
    write,
    dump,
    group,
    parallel,
    sha,
    partition,
    old,
    legacy,
    atomic,
)

root = OUT / "even4"
config = Path(__file__).with_suffix(".json")
design = json.loads(config.read_text())


class Campaign(NamedTuple):
    root: Path
    config: Path
    design: dict
    previous: tuple
    prefix: str


CURRENT = Campaign(root, config, design, ("maps2", "junction", "junction3"), "e4")


def bodies(study=CURRENT):
    design = study.design
    name = "bay11"
    b = np.array(design[name], float)
    poly = sh.Polygon(b)
    assert poly.is_valid and poly.exterior.is_ccw and poly.area < poly.convex_hull.area
    assert poly.convex_hull.equals(sh.Polygon(partition("rect")[0]))
    legacy.register(name, b)
    assert np.array_equal(b, partition(name)[0])
    return {
        key: hashlib.sha256(partition(key)[0].tobytes()).hexdigest()
        for key in design["bodies"]
    }


def asset(study=CURRENT):
    root, config = study.root, study.config
    return {
        "footprints": bodies(study),
        "config": sha(config),
        "manifest": sha(root / "tasks.csv"),
        "ancestors": {key: sha(OUT / key / "tasks.csv") for key in study.previous},
        "inputs": {n: sha(maps2.source / n) for n in maps2.spec["archives"]},
        "cache": {p.name: sha(p) for p in sorted((root / "cache").glob("*.npz"))},
    }


def jobs(study=CURRENT):
    design = study.design
    used = {}
    for key in study.previous:
        for r in read(OUT / key / "tasks.csv"):
            val = tuple(sorted(tuple(ast.literal_eval(r[u])) for u in ("src", "dst")))
            used.setdefault(r["map"], set()).add(val)
    maps = [u for u in read(OUT / "maps2" / "maps.csv") if not u["repeated"]]
    assert len(maps) == design["nfiles"]
    for r in maps:
        for scale in design["cell_m"]:
            yield r, scale, used[r["file"]]


def read_map(job, study=CURRENT):
    design = study.design
    info, r, seen = job
    file = info["file"]
    with zipfile.ZipFile(maps2.source / "mapf-map.zip") as z:
        a = maps2.bitmap(z, file)
    assert maps2.fingerprint(a) == info["bitmap"]
    g = Grid(a, r).setup()
    g.front = np.ascontiguousarray(distance_transform_edt(~a) * g.r < 0.21, np.uint8)
    file2 = "scen-even/" + file[:-4] + "-" + design["scenario"] + ".scen"
    with zipfile.ZipFile(maps2.source / "mapf-scen-even.zip") as z:
        scenarios = z.read(file2).decode().splitlines()
    assert scenarios[0].strip() == "version 1"
    chosen = []
    excluded = set(seen)
    for idx, txt in enumerate(scenarios[1:]):
        if not txt.strip():
            continue
        f = txt.split()
        assert (
            len(f) == 9 and f[1] == file and tuple(int(f[k]) for k in (3, 2)) == a.shape
        )
        x, y, x1, y1 = map(int, f[4:8])
        u, v = [len(a) - 1 - y, x], [len(a) - 1 - y1, x1]
        pair = tuple(sorted((tuple(u), tuple(v))))
        for ij in pair:
            assert 0 <= ij[0] < len(a) and 0 <= ij[1] < a.shape[1] and not a[ij]
        if pair in excluded:
            continue
        excluded.add(pair)
        assert np.array_equal(g.index(g.world(np.asarray([u, v]))), [u, v])
        chosen.append((idx, u, v, float(f[-1])))
    N = min(design["rows"], len(chosen))
    assert N
    return g, [chosen[i] for i in np.linspace(0, len(chosen) - 1, N, dtype=int)]


def path(job, study=CURRENT):
    root = study.root
    f, r, _ = job
    return root / "cache" / (f["file"] + "_" + str(int(100 * r)))


def cache(job, study=CURRENT):
    config, design = study.config, study.design
    bodies(study)
    target = path(job, study)
    label = Path(str(target) + ".csv")
    zfile = Path(str(target) + ".npz")
    if label.is_file() and zfile.is_file():
        with np.load(zfile, allow_pickle=False) as z:
            assert str(z["setup"]) == sha(config)
        return read(label)
    g, samples = read_map(job, study)
    info, r, seen = job
    res = []
    data = {"setup": sha(config)}
    for name in design["bodies"]:
        for t in samples:
            v, sc = old.prep(g, t, name)
            v.pop("front_ms", None)
            index = len(res)
            v.update(
                id=index,
                scenario_row=t[0],
                name=name,
                map=info["file"],
                dataset=info["family"],
                uid=f"{study.prefix}.{info['file']}.{t[0]}.{name}.{int(r*100)}",
                resolution=r,
            )
            assert (sc is not None) == (v["front"] == "repair")
            if sc is not None:
                v.update(scene_sha=scene_hash(sc))
                for k, w in zip("qtp", sc[1:], strict=True):
                    data[f"{index}_{k}"] = w
            res.append(v)
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    atomic(zfile, buf.getvalue())
    write(label, res)
    return read(label)


def freeze(study=CURRENT):
    root, design = study.root, study.design
    maps2.fetch()
    assert maps2.settings() == json.loads((OUT / "maps2" / "lock.json").read_text())
    bodies(study)
    trials = [
        r
        for batch in parallel(partial(cache, study=study), list(jobs(study)))
        for r in batch
    ]
    assert len(trials) == len({r["uid"] for r in trials})
    for candidates in group(trials, "map", "src", "dst").values():
        assert len(candidates) == len(design["bodies"]) * len(design["cell_m"])
        assert len({r["scenario_row"] for r in candidates}) == 1
    lock = root / "lock.json"
    if not lock.exists():
        write(root / "tasks.csv", trials)
        dump(lock, asset(study))
    # A map with no repair rows has no optional repair columns. The
    # aggregate header is the union of per-map keys, padded only with "".
    keys = set().union(*(v.keys() for v in trials))
    padded = [{k: r.get(k, "") for k in keys} for r in trials]
    assert padded == read(root / "tasks.csv") and asset(study) == json.loads(
        lock.read_text()
    )
    print(
        root.name,
        len(trials),
        sha(root / "tasks.csv"),
        Counter((r["resolution"], r["name"], r["front"]) for r in trials),
        flush=True,
    )


def stream(study=CURRENT):
    root, design = study.root, study.design
    assert asset(study) == json.loads((root / "lock.json").read_text())
    index = group(read(root / "tasks.csv"), "map", "resolution")
    for i, job in enumerate(jobs(study)):
        g, queries = read_map(job, study)
        instances = []
        meta = index.pop((job[0]["file"], str(job[1])))
        with np.load(str(path(job, study)) + ".npz", allow_pickle=False) as z:
            for j, (r, t) in enumerate(
                zip(meta, queries * len(design["bodies"]), strict=True)
            ):
                assert (
                    int(r["id"]) == j
                    and r["name"] == design["bodies"][j // len(queries)]
                )
                assert int(r["scenario_row"]) == t[0] and (r["src"], r["dst"]) == (
                    str(t[1]),
                    str(t[2]),
                )
                sc = None
                if r["front"] == "repair":
                    sc = (r["name"], *(z[f"{j}_{k}"] for k in "qtp"))
                    assert scene_hash(sc) == r["scene_sha"]
                instances.append((r, sc))
        yield i, g, instances
    assert not index


if __name__ == "__main__":
    freeze()
    print("verified", sum(len(items) for i, g, items in stream()), flush=True)
