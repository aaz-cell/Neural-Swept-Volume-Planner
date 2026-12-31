"""Procedural *solid* arenas. Training and development never load a public map.
All attempted tasks, including invalid endpoints and direct trajectories, are retained.
"""

from protocol import *
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from route11 import path10, fit10
from confirm11 import shapes

SHAPES_TRAIN = ["circle", "rect", "long", "L", "U", "asym", "hook", "jackal"]
FAMILIES = ["mazelet", "crosswall", "cells", "posts", "islands", "corridor"]
SPLITS = {
    "pilot": 1161,
    "oracle": 1162,
    "train": 1163,
    "val": 1164,
    "holdout": 1165,
    "transfer": 1166,
}


def arena(split, i):
    # Independent map for every id, independent of downstream solver behavior.
    stream = np.random.SeedSequence([SPLITS[split], i, 11599])
    rng = np.random.default_rng(stream)
    typ = FAMILIES[i % len(FAMILIES)]
    name = SHAPES_TRAIN[(i // len(FAMILIES) + i % len(FAMILIES)) % len(SHAPES_TRAIN)]
    if split == "transfer":
        name = ["chisel11", "recess11"][i // len(FAMILIES) % 2]
    if typ == "posts":
        r = rng.uniform(0.11, 0.23)
        h = int(6 / r)
        w = int(8 / r)
        a = rng.uniform(size=(h, w)) < rng.uniform(0.028, 0.080)
    elif typ == "corridor":
        r = rng.uniform(0.12, 0.3)
        h = int(8 / r)
        w = int(12 / r)
        u = np.arange(w)
        curve = (
            h / 2 + np.sin(u / w * rng.uniform(5, 11) + rng.uniform(-1, 1)) * h * 0.18
        )
        width = rng.uniform(0.46, 1.02)
        a = np.abs(np.arange(h)[:, None] - curve[None, :]) * r > width
        a[rng.integers(0, h, 6), rng.integers(0, w, 6)] = True
    elif typ == "cells":
        r = rng.uniform(0.7, 1.28)
        h = 20
        w = 24
        a = rng.uniform(size=(h, w)) < rng.uniform(0.12, 0.35)
    elif typ == "islands":
        r = rng.uniform(0.12, 0.24)
        h = int(8 / r)
        w = int(10 / r)
        a = np.zeros((h, w), bool)
        for _ in range(20):
            row, col = rng.integers((0, 0), (h, w))
            i0, i1 = rng.integers(1, 9, 2)
            a[row : row + i0, col : col + i1] = True
    elif typ == "crosswall":
        r = rng.uniform(0.28, 0.68)
        h = 24
        w = 32
        a = np.zeros((h, w), bool)
        for k in (7, 15, 23):
            center = rng.integers(2, h - 4)
            a[:, k] = True
            width = rng.integers(1, 5)
            a[center : center + width, k] = False
            a[center + width, k + 1 : k + rng.integers(2, 5)] = True
    else:
        r = rng.uniform(0.43, 1.03)
        h = 20
        w = 24
        a = np.zeros((h, w), bool)
        for k in range(3, w - 2, 4):
            p = int(rng.integers(2, h // 2))
            if k % 8 == 3:
                a[: h - p, k : k + 2] = True
            else:
                a[p:, k : k + 2] = True
    a[:, [0, -1]] = True
    a[[0, -1], :] = True
    start = np.array([h // 2, max(2, int(np.ceil(0.85 / r)))])
    end = np.array([h // 2, w - 1 - start[1]])
    for k in (start, end):
        radius = max(1, int(0.74 / r))
        a[k[0] - radius : k[0] + radius + 1, k[1] - radius : k[1] + radius + 1] = False
    g = Grid(
        a, r, (*rng.uniform(-5, 5, 2), rng.uniform(-np.pi, np.pi)), typ == "posts"
    ).setup()
    g.front = np.ascontiguousarray(distance_transform_edt(~a) * r < 0.22, np.uint8)
    return g, (i, start, end, 0.0), name, typ


def make(job):
    split, i = job
    shapes()
    g, task, name, typ = arena(split, i)
    b = partition(name)[0]
    m = dict(
        uid=f"{split}.{i}",
        name=name,
        map=i,
        dataset=typ,
        r=g.r,
        split=split,
        seed=SPLITS[split],
        sha=hashlib.sha256(
            g.a.tobytes() + g.origin.tobytes() + np.float64(g.r).tobytes()
        ).hexdigest(),
    )
    path, ep = path10(g, task)
    if path is None:
        return dict(m, front="no_path"), None
    if min(g.distances(b, ep)) < SAFE:
        return dict(m, front="endpoint"), None
    q, t, c, parts = fit10(g, path, ep)
    for j, ids in enumerate(parts):
        res = stats4(c[ids], t[ids], np.zeros((len(ids), 5)))
        if res["dynamic"] > 1.000001 or certify(g, b, c[ids], t[ids])[0] != "ok":
            z = q[ids[0] : ids[-1] + 2].copy()
            return dict(m, front="repair", ordinal=j, dyn0=res["dynamic"]), (
                name,
                z,
                t[ids],
                g.cloud(z),
            )
    return dict(m, front="direct"), None


def collection(split, n, make_if_missing=True):
    root = OUT / "solids" / split
    allcases = []
    for k in range(0, n, 100):
        f = root / f"part_{k}.pkl"
        if not f.exists():
            if not make_if_missing:
                raise FileNotFoundError(f)
            a = parallel(
                make,
                [(split, i) for i in range(k, min(n, k + 100))],
                int(os.getenv("WORKERS", 4)),
            )
            atomic(f, pickle.dumps(a, protocol=5))
        allcases.extend(pickle.loads(f.read_bytes()))
    assert len(allcases) == n
    return allcases


def samples(split, n):
    shapes()
    for m, sc in collection(split, n, False):
        if sc is None:
            continue
        g, _, _, _ = arena(split, m["map"])
        assert (
            hashlib.sha256(
                g.a.tobytes() + g.origin.tobytes() + np.float64(g.r).tobytes()
            ).hexdigest()
            == m["sha"]
        )
        yield g, m, sc


if __name__ == "__main__":
    for x in sys.argv[1:]:
        k, n = x.split(":")
        data = collection(k, int(n))
        a = [m for m, _ in data]
        write(OUT / "solids" / (k + ".csv"), a)
        print(k, collections.Counter(m["front"] for m in a))
        for (d,), v in group(a, "dataset").items():
            print(d, len(v), sum(r["front"] == "repair" for r in v))
