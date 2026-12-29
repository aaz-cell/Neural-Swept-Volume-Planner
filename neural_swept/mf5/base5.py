"""Threshold-specific independent replay. No changes to MF4 libraries or records."""

from strict4 import *
from data3 import extra

extra("gear", 24, np.tile([0.55, 0.34, 0.38], 8))
names = NAMES + ["gear"]
O = Path(os.getenv("MF5_OUT", ROOT / "results/mf5")).resolve()
M5 = Path(os.getenv("MF5_MODEL", ROOT / "models/mf5")).resolve()
M5.mkdir(exist_ok=True, parents=True)
lib = ct.CDLL(str(O / "gate5.so"))
lib.gate5.argtypes = ev.gate4.argtypes + [ct.c_double, ct.c_int]
lib.gate5.restype = None
clock = perf_counter


def gate5(name, c, t, o, delta=0.09, cap=4096):
    c, t, o = [np.ascontiguousarray(x, float) for x in (c, t, o)]
    assert (
        c.shape == (len(t), 6, 3)
        and o.shape == (len(o), 2)
        and t.ndim == 1
        and (t > 0).all()
    )
    assert (
        all(np.isfinite(x).all() for x in (c, t, o))
        and delta >= 0
        and 128 <= cap <= 65536
        and not cap & (cap - 1)
    )
    v = np.empty((len(t), 5))
    lib.gate5(world(name), len(t), c, t, len(o), o, v, delta, cap)
    return v


def reason(m, delta=0.09):
    if not np.isfinite(list(m.values())).all():
        return "invalid"
    if m["clearance"] <= 0:
        return "collision"
    if m["clearance"] < delta:
        return "below90"
    if m["lower"] < delta or m["lower"] <= 0:
        return "unresolved"
    if m["dynamic"] > 1.000001:
        return "dynamics"
    if m["join"] >= 1e-7:
        return "join"
    return "ok"


def save5(tag, rows):
    with (O / (tag + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(x.keys() for x in rows))))
        w.writeheader()
        w.writerows(rows)


def read5(tag):
    with (O / (tag + ".csv")).open() as f:
        return list(csv.DictReader(f))


def batch(tag, jobs, fn):
    folder = O / tag
    folder.mkdir(exist_ok=True)
    for name in names:
        world(name)
    rest = [j for j in jobs if not (folder / (j[0] + ".json")).exists()]
    with mp.get_context("fork").Pool(int(os.getenv("WORKERS", "12"))) as pool:
        for i, (id, z) in enumerate(pool.imap_unordered(fn, rest)):
            atomic(folder / (id + ".json"), z)
            if i % 50 == 0:
                print(tag, i, len(rest), flush=True)
    return [json.loads((folder / (j[0] + ".json")).read_text()) for j in jobs]


def history(job):
    id, path = job
    d = json.loads(path.read_text())
    name = d["name"]
    t, o = map(np.asarray, [d["t"], d["o"]])
    rows = []
    for r in d["rows"]:
        c = np.array(d["tr"][r["key"]]["coeff"])
        for delta in [0.0, 0.09]:
            v = gate5(name, c, t, o, delta)
            m = stats4(c, t, v)
            rows.append(
                dict(
                    id=id,
                    key=r["key"],
                    delta=delta,
                    old=reason({k: r[k] for k in m}, delta),
                    new=reason(m, delta),
                    old_lb=r["lower"],
                    calls=v[:, 4].sum(),
                    **m,
                )
            )
    return id, rows


def rerun(job):
    id, s = job
    rows = []
    for k in ["Fast", "FullFast", "Safe", "FullSafe"]:
        r, z = (strict if "Safe" in k else refine)(s, k)
        rows.append(dict(id=id, **r))
    return id, rows


if __name__ == "__main__":
    jobs = [
        (k + "-" + p.stem, p)
        for k in ["last", "strict", "paired", "length"]
        for p in sorted((R4 / k).glob("*.json"))
    ]
    if jobs:
        save5("replay", [r for x in batch("replay", jobs, history) for r in x])
    jobs = [
        (f"{n}_{d}_{i}", long_scene(n, d, i))
        for n in [20, 50, 100]
        for d in [1, 5, 20, 60]
        for i in range(120, 150)
    ]
    save5("rerun", [r for x in batch("rerun", jobs, rerun) for r in x])
