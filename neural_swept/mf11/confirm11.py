"""Frozen new map/footprint families. No access by model fitting or policy selection."""

from protocol import *
from route11 import prepare
from zipfile import ZipFile
from scipy.ndimage import distance_transform_edt
import shapely as sh

SHAPES11 = {
    "chisel11": [
        [-0.375, -0.31],
        [0.15, -0.31],
        [0.45, -0.09],
        [0.30, 0.27],
        [-0.18, 0.33],
        [-0.375, 0.14],
    ],
    "recess11": [
        [-0.41, -0.33],
        [0.39, -0.33],
        [0.39, 0.10],
        [0.25, 0.10],
        [0.25, -0.08],
        [-0.08, -0.08],
        [-0.08, 0.32],
        [-0.41, 0.32],
    ],
}


def shapes():
    for n, b in SHAPES11.items():
        legacy.register(n, np.asarray(b, float))


def jobs(kind):
    if kind == "barnshape":
        for j in range(300):
            yield "barn", j, "chisel11" if j % 2 else "recess11", 0.15
        return
    previous = dict(old.maps())
    for d in ["room", "maze", "random", "street"]:
        with ZipFile(raw / (d + "-map.zip")) as z:
            files = sorted(
                f
                for f in z.namelist()
                if f.endswith(".map") and (d != "street" or f.endswith("_256.map"))
            )
        if d == "street":
            files = [
                f
                for f in files
                if f.split("_")[0] not in [oldf.split("_")[0] for oldf in previous[d]]
            ]
        files = [f for f in files if f not in previous[d]]
        chosen = [files[i] for i in np.linspace(0, len(files) - 1, 8, dtype=int)]
        assert len(set(chosen)) == 8
        for f in chosen:
            if kind == "confirm":
                for n in ["rect", "chisel11", "recess11"]:
                    yield d, f, n, 1.0
            elif kind == "scale":
                for r in [0.80, 1.25]:
                    yield d, f, "rect", r
            else:
                raise ValueError(kind)


def setup(job):
    d, f, n, r = job
    g, ts = old.dataset(d, f)
    g = Grid(g.a, r, g.origin, g.discs).setup()
    g.front = np.ascontiguousarray(
        distance_transform_edt(~g.a) * g.r < (0.30 if d == "barn" else 0.21), np.uint8
    )
    return g, ts if d == "barn" else [ts[i] for i in np.linspace(1, 98, 24, dtype=int)]


def uid(job, m):
    d, f, n, r = job
    return f'{d}.{f}.{m["id"]}.{n}.{r}'


def generate(job):
    shapes()
    d, f, n, r = job
    filename = OUT / "confirm_inputs" / f"{d}_{f}_{n}_{r}.pkl"
    if not filename.exists():
        g, t = setup(job)
        initial = []
        for v in t:
            meta, sc = old.prep(g, v, n)
            meta.update(uid=uid(job, meta), dataset=d, map=f, resolution=r)
            initial.append((meta, sc))
        atomic(filename, pickle.dumps(initial, protocol=5))
    return pickle.loads(filename.read_bytes())


def freeze(kind):
    shapes()
    alljobs = list(jobs(kind))
    entries = parallel(generate, alljobs, int(os.getenv("WORKERS", 4)))
    manifest = []
    for job, data in zip(alljobs, entries):
        for m, sc in data:
            v = {k: w for k, w in m.items() if k != "front_ms"}
            if sc is not None:
                v["sha256"] = hashlib.sha256(
                    sc[1].tobytes() + sc[2].tobytes() + sc[3].tobytes()
                ).hexdigest()
            manifest.append(v)
    assert len({m["uid"] for m in manifest}) == len(manifest)
    f = OUT / (kind + "_manifest.csv")
    write(f, manifest)
    dump(
        OUT / (kind + "_manifest.json"),
        dict(sha=sha(f), tasks=len(manifest), jobs=alljobs, shapes=SHAPES11),
    )
    print(kind, len(manifest), sha(f), flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        freeze(k)
