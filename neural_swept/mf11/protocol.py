"""MF11 legacy adapter. Only cached initial trajectories enter the solver."""

import csv, os, io, json, hashlib, pickle, sys, time, collections, functools, multiprocessing as mp
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get("MF11_OUT", "results/mf11"))
if OUT.resolve() in {Path(f"results/mf{i}").resolve() for i in range(1, 11)}:
    raise ValueError("separate MF11 output required")
os.environ["MF9_OUT"] = str(OUT / "compat")
import public10 as old
import net10 as legacy
from public10 import geometry, partition as _legacy_partition, basis
from maps10 import Grid, certify, raw
from block import stats4, bc0
from repair import response
from data7 import coeff

geometry()
HIST = Path(os.getenv("MF11_INDEX", "results/mf10"))
BASES = ("B2", "B3", "B5", "C0", "C5", "C6")
SAFE = 0.09
_outlines = {}


def _register_outline(body):
    """Keep the exact validated polygon for geometry-only API requests.

    The MF2 network needs eight Voronoi descriptors.  A complete body query
    needs only the exterior.  Generating the descriptors here could reject
    valid symmetric or subdivided polygons before the first geometry call.
    """
    data = body.tobytes(order="C")
    name = "body11_" + hashlib.sha256(data).hexdigest()
    # Bytes-backed gives stronger protection than toggling a writable view.
    vertices = np.frombuffer(data, dtype=np.float64).reshape(-1, 2)
    stored = _outlines.setdefault(name, (vertices,))[0]
    if not np.array_equal(stored, body):
        raise ValueError("footprint registration mismatch")
    return name


def partition(name):
    """MF11 uses only item zero (the full outline). Keep all historical entries unchanged."""
    if name in _outlines:
        return _outlines[name]
    return _legacy_partition(name)


def read(file):
    with Path(file).open() as f:
        return list(csv.DictReader(f))


def atomic(file, data):
    file = Path(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".part" + str(os.getpid()))
    tmp.write_bytes(data)
    tmp.replace(file)


def write(file, rows):
    rows = list(rows)
    stream = io.StringIO()
    w = csv.DictWriter(stream, sorted(set().union(*(r.keys() for r in rows))))
    w.writeheader()
    w.writerows(rows)
    atomic(file, stream.getvalue().encode())


def dump(path, obj):
    atomic(
        path,
        (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(),
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(cpu=None):
    mask = os.sched_getaffinity(0)
    cpu = min(mask) if cpu is None else cpu
    os.sched_setaffinity(0, {cpu})
    return cpu


def group(rows, *keys):
    d = collections.defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d


def key(m):
    return f"{m['dataset']}.{m['map']}.{m['id']}"


def original(job):
    d, f, name = job
    filename = f"{d}_{f}_{name}.pkl"
    p = Path("results/mf10/inputs") / filename
    if os.getenv("MF11_REBUILD_INPUTS") == "1":
        p = OUT / "reconstructed" / filename
    if not p.exists():
        p = OUT / "reconstructed" / filename
        if not p.exists():
            atomic(p, pickle.dumps(old.prepare(job), protocol=5))
    return pickle.loads(p.read_bytes())


def load(job):
    d, f, _ = job
    return old.dataset(d, f)[0].setup(), original(job)


def check_map(job):
    d, f, name = job
    grid, data = load(job)
    body = partition(name)[0]
    rows = []
    for j, (m, sc) in enumerate(data):
        rec = dict(m, uid=key(m), ordinal=j)
        if sc is not None:
            nm, q, t, o = sc
            e = grid.distances(body, q[[0, -1]])
            c = coeff(q, t)
            dyn = stats4(c, t, np.zeros((len(t), 5)))["dynamic"]
            rec.update(
                initial_dynamic=dyn,
                d_start=e[0],
                d_end=e[1],
                endpoint_bad=int(e.min() < SAFE),
                init_sha=hashlib.sha256(
                    nm.encode() + q.tobytes() + t.tobytes() + o.tobytes()
                ).hexdigest(),
                witnesses=len(o),
            )
        # Split on immutable task identifiers, not solver outcomes.
        rec["dev"] = int(
            (int(f) % 5 == 2)
            if d == "barn"
            else (j % 10 == 2 if d != "nav" else j % 5 == 2)
        )
        rows.append(rec)
    return rows


def parallel(fn, jobs, workers=None):
    workers = int(os.getenv("WORKERS", 12)) if workers is None else workers
    if workers == 1:
        return [fn(x) for x in jobs]
    with mp.get_context("fork").Pool(workers) as p:
        return p.map(fn, jobs, chunksize=1)


def freeze():
    jobs = list(old.spec())
    rows = [v for g in parallel(check_map, jobs) for v in g]
    before = {key(m): m for m in read(HIST / "front.csv")}
    assert len(rows) == len(before) == 3850 and len(set(key(m) for m in rows)) == 3850
    for m in rows:
        for k in [
            "name",
            "front",
            "src",
            "dst",
            "rest",
            "segments",
            "block",
            "changed",
        ]:
            assert str(m.get(k, "")) == before[key(m)][k], (m, k)
    assert sum(m["front"] == "repair" for m in rows) == 3050
    write(OUT / "frozen.csv", rows)
    files = [
        HIST / p
        for p in [
            "front.csv",
            "points.csv",
            "public_manifest.csv",
            "public.csv",
            "paired.csv",
            "download.json",
        ]
    ]
    dump(OUT / "frozen.json", {str(p): sha(p) for p in files + [OUT / "frozen.csv"]})
    for (d,), v in group(rows, "dataset").items():
        g = [m for m in v if m["front"] == "repair"]
        print(
            d,
            len(v),
            len(g),
            "dev",
            sum(m["dev"] for m in g),
            "invalid chunk endpoints",
            sum(m["endpoint_bad"] for m in g),
            "initial dyn",
            sum(m["initial_dynamic"] > 1.000001 for m in g),
            "other unsafe chunks",
            sum(not m["rest"] for m in g),
        )


if __name__ == "__main__":
    freeze()
