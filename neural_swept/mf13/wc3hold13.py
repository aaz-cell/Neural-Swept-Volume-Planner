"""WC3 512 remaining maps. Frozen MF12 site-exclusion logic and front end."""
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import distance_transform_edt

from inputs13 import BASE, MF12, STORE, _register, load
from generate13 import grid_fields, store_npz, task_record
from protocol import Grid, atomic, dump, old, sha, write
from maps2 import canonical, fingerprint

OUT = STORE / "unseen"
SPEC_FILE = BASE / "neural_swept/mf12/replay/wc3.json"
SPEC = json.loads(SPEC_FILE.read_text())
SOURCES = [BASE / f"results/mf10/raw/{n}-map.zip" for n in ("room", "maze", "random", "street")]
SOURCES.append(BASE / "results/mf11/raw/maps2/mapf-map.zip")


def source(kind):
    file = MF12 / "replay/fresh/raw" / f"wc3maps512-{kind}.zip"
    if sha(file) != SPEC[kind + "_archive_sha256"]:
        raise ValueError(file)
    return file


def grid(z, name):
    # Same classification as dedup12.grid, with file rows pointing down.
    rows = z.read(name).splitlines()
    if rows[0].strip() != b"type octile" or rows[3].strip() != b"map":
        raise ValueError(name)
    h, w = [int(x.split()[1]) for x in rows[1:3]]
    a = np.frombuffer(b"".join(rows[4:]), np.uint8).reshape(h, w)
    return np.ascontiguousarray(~np.isin(a[::-1], [46, 71, 83]))


def trimmed(a):
    def crop(mask):
        y = np.flatnonzero(mask.any(axis=1))
        x = np.flatnonzero(mask.any(axis=0))
        return a[y[0]:y[-1]+1, x[0]:x[-1]+1] if len(x) else a
    return {canonical(crop(a)), canonical(crop(~a))}


def contains(a, b):
    # Same exact row anchoring as MF12. Accept only full array matches.
    h, w = b.shape
    H, W = a.shape
    if h > H or w > W:
        return False
    if a.shape == b.shape:
        return np.array_equal(a, b)
    row = int(np.argmax(np.count_nonzero(b[:, 1:] != b[:, :-1], axis=1)))
    needle = b[row].tobytes()
    hay = a[row:H-h+row+1].tobytes()
    pos = hay.find(needle)
    while pos >= 0:
        y, x = divmod(pos, W)
        if x+w <= W and np.array_equal(a[y:y+h, x:x+w], b):
            return True
        pos = hay.find(needle, pos+1)
    return False


def relation(a, b):
    if not a.any() or a.all() or not b.any() or b.all():
        return "uniform"
    for i in range(4):
        x = np.rot90(a, i)
        for v in (x, x[::-1]):
            if contains(v, b) or contains(b, v):
                return "D4" if v.shape == b.shape else "crop"
    return "distinct"


def disjoint_sites():
    # Split whole game maps BEFORE deriving endpoints. No access to repair scores.
    out = OUT / "dedup.csv"
    with ZipFile(source("map")) as maps:
        files = sorted(n for n in maps.namelist() if n.endswith(".map"))
        if files[:6] != SPEC["files"] or len(files) != 36:
            raise ValueError("unexpected WC3 version")
        sites = {k: grid(maps, k) for k in files[6:]}
    locks = {str(p.relative_to(BASE)): sha(p) for p in [*SOURCES, source("map"), source("scen"), SPEC_FILE]}
    sig = {k: trimmed(v) for k,v in sites.items()}
    records = []
    def compare(other, a, pool):
        border, h = trimmed(a), fingerprint(a)
        for name, b in pool:
            code = "border_crop" if border & sig[name] else relation(a, b)
            records.append(dict(map=name, against=other, against_sha=h, state=code))
    for src in SOURCES:
        with ZipFile(src) as z:
            for file in sorted(z.namelist()):
                if file.endswith(".map"):
                    compare(src.name + "/" + file, grid(z, file), sites.items())
    if len(records) != 293*30:
        raise ValueError("MF10+11 archive size changed")
    with ZipFile(source("map")) as maps:
        for k in files[:6]:
            compare("mf12/" + k, grid(maps, k), sites.items())
    for i, (name, a) in enumerate(sites.items()):
        compare("mf13/" + name, a, list(sites.items())[:i])
    write(out, records)
    overlaps = [r for r in records if r["state"] not in ("distinct", "uniform")]
    if overlaps:
        raise ValueError(overlaps)
    return sites, locks


def holdout():
    _register("unseen")
    sites, archive_hashes = disjoint_sites()
    rows, manifest = [], []
    with ZipFile(source("scen")) as scenarios:
        for k, (file, a) in enumerate(sites.items()):
            part = OUT / f"batch{k}.json"
            if part.exists():
                prior = json.loads(part.read_text())
                if prior["archives"] != archive_hashes or prior["map_sha"] != fingerprint(a):
                    raise ValueError("stale site manifest")
                rows.extend(prior["rows"])
                manifest.append(prior["record"])
                load("unseen", prior["record"])
                continue
            g = Grid(a, SPEC["metres_per_cell"]).setup()
            g.front = np.ascontiguousarray(distance_transform_edt(~a)*g.r < .21, np.uint8)
            text = scenarios.read(file + ".scen").decode().splitlines()
            if text[0].strip() != "version 1":
                raise ValueError(file)
            data = [s.split() for s in text[1:] if s.strip()]
            points = np.linspace(0, len(data)-1, SPEC["rows_per_map"], dtype=int)
            fields, tasks, raw = grid_fields(g), [], []
            for idx in map(int, points):
                v = data[idx]
                if len(v) != 9 or v[1] != file or (int(v[3]), int(v[2])) != a.shape:
                    raise ValueError(v)
                x, y, u, w = map(int, v[4:8])
                src, dst = [len(a)-1-y, x], [len(a)-1-w, u]
                if (not np.array_equal(g.index(g.world(np.array([src, dst]))), [src, dst])
                        or min(src + dst) < 0 or np.any(np.array([src, dst]) >= a.shape)):
                    raise ValueError(v)
                for name in SPEC["names"]:
                    m, sc = old.prep(g, (idx, src, dst, float(v[8])), name)
                    m.pop("front_ms", None)
                    uid = f"unseen.{file}.{idx}.{name}"
                    m.update(uid=uid, map=file, dataset="wc3", scenario_row=idx, bucket=int(v[0]))
                    raw.append(m)
                    if (sc is None) != (m["front"] != "repair"):
                        raise ValueError(uid)
                    if sc is not None:
                        tasks.append(task_record(fields, g, sc, len(tasks), uid=uid,
                                     dataset="wc3", map=file, scenario_row=idx))
            rec = dict(key=k, sha=store_npz(OUT / f"map{k}.npz", **fields), tasks=tasks)
            load("unseen", rec)
            dump(part, dict(archives=archive_hashes, map_sha=fingerprint(a), rows=raw, record=rec))
            print(file, len(tasks), flush=True)
            manifest.append(rec)
            rows.extend(raw)
    if len({r["uid"] for r in rows}) != 900 or len(rows) != 900:
        raise ValueError("expected 30 sites × 10 official pairs × 3 bodies")
    write(OUT / "raw_tasks.csv", rows)
    raw = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()
    import hashlib
    counts = Counter(r["front"] for r in rows)
    dump(OUT / "lock.json", dict(archives=archive_hashes, counts=counts,
         manifest=hashlib.sha256(raw).hexdigest(), tasks=sha(OUT / "raw_tasks.csv"),
         dedup=sha(OUT / "dedup.csv"), source=sha(Path(__file__))))
    atomic(OUT / "manifest.json", raw)
    print("WC3 new sites", len(manifest), counts, flush=True)
