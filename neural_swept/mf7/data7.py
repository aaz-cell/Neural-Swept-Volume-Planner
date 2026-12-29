"""Deterministic scenes, atomic per-scene results and native regression."""

from solve6 import *
import experiments as old
import sys
from pathlib import Path

OUT = Path(os.getenv("MF7_OUT", root / "results/mf7")).resolve()
MODEL = Path(os.getenv("MF7_MODEL", root / "models/mf7")).resolve()
for directory in (OUT, MODEL):
    directory.mkdir(parents=True, exist_ok=True)


def save(tag, rows):
    p = OUT / (tag + ".csv")
    with p.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(x.keys() for x in rows))))
        w.writeheader()
        w.writerows(rows)
    p.with_suffix(".tmp").replace(p)


def read(tag):
    with (OUT / (tag + ".csv")).open() as f:
        return list(csv.DictReader(f))


def batch(tag, jobs, fn):
    d = OUT / tag
    d.mkdir(exist_ok=True)
    for n in names:
        world(n)
    path = lambda j: d / ("_".join(map(str, j)) + ".pkl")
    todo = [j for j in jobs if not path(j).exists()]
    with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS", 12))) as pool:
        for i, (j, x) in enumerate(zip(todo, pool.map(fn, todo, chunksize=1))):
            p = path(j)
            p.with_suffix(".tmp").write_bytes(pickle.dumps(x, protocol=5))
            p.with_suffix(".tmp").replace(p)
            if i % 100 == 0:
                print(tag, i, len(todo), flush=True)
    return [pickle.loads(path(j).read_bytes()) for j in jobs]


def coeff(q, t):
    return spline(t, bc0(q), q[1:-1], False)[0]


def known(seed, s):
    rng = np.random.default_rng(seed)
    for attempt in range(120):
        name = (
            "long"
            if s in [5, 11, 12]
            else str(rng.choice(["L", "T", "U"] if s == 9 else names[:6]))
        )
        n = int(rng.choice([10, 14, 18]))
        j = n // 2
        u = np.arange(n + 1) - j
        t = np.full(n, 2.6)
        yaw = np.zeros(n + 1)
        if s == 6:
            yaw = np.pi / 4 * (1 + np.tanh(u))
        if s in [5, 11, 12]:
            yaw = 0.85 * np.tanh(u * 0.9)
        p = np.c_[np.cos(yaw), np.sin(yaw)] * 0.62
        ref = np.c_[np.vstack([np.zeros(2), p[:-1].cumsum(0)]), yaw]
        c = coeff(ref, t)
        poly = partition(name)[0]
        side = rng.choice([-1.0, 1.0])
        obs = []
        ids = {
            4: [-2, 0, 2],
            7: [-2, -1, 0, 1, 2],
            8: list(range(-3, 4)),
            10: [-1, 1],
            13: [-3, 0, 3],
            14: list(range(-3, 4)),
        }.get(s, [0])
        for h, k in enumerate(ids):
            pose = ref[j + k]
            sign = side * (-1) ** h if s in [4, 10, 13] else side
            for a in ([sign, -sign] if s in [3, 8, 10, 14] else [sign]):
                offset = np.array(
                    [
                        rng.uniform(-0.1, 0.1),
                        a * ((a * poly[:, 1]).max() + rng.uniform(0.103, 0.21)),
                    ]
                )
                if s in (5, 11, 12):
                    offset[0] = rng.uniform(-0.45, 0.45)
                if s == 7:
                    offset[1] += a * (k / 2) ** 2 * 0.4
                obs.append(pose[:2] + rot(pose[2]) @ offset)
        o = np.array(obs)
        # Push individual points away from the complete safe swept reference.
        for m in range(16):
            v = gate5(name, c, t, o)
            if v[:, 1].min() >= 0.09:
                break
            for k in np.unique(v[v[:, 1] < 0.09, 3].astype(int)):
                off = o[k] - ref[j, :2]
                o[k] += off / max(np.linalg.norm(off), 0.01) * 0.07
        if reason(stats4(c, t, v)) != "ok":
            continue
        q = ref.copy()
        width = 3 if s == 14 else rng.uniform(0.72, 1.6)
        amp = 0.12 if s == 1 else 0.48 if s == 2 else rng.uniform(0.21, 0.48)
        for h, k in enumerate(ids if s in [4, 13] else [0]):
            f = np.exp(-(((u - k - rng.uniform(-0.42, 0.42)) / width) ** 2))
            f[[0, -1]] = 0
            q[:, :2] += (
                side
                * (-1) ** h
                * f[:, None]
                * rot(yaw)[:, :, 1]
                * (0.03 if s in (5, 11, 12) else amp)
            )
            q[:, 2] += f * (
                rng.choice([-1, 1]) * rng.uniform(0.65, 1.45)
                if s in [5, 11, 12]
                else rng.uniform(-0.35, 0.35)
            )
        sc = (name, q, t, o)
        z = coeff(q, t)
        dist = gate5(name, z, t, o)[:, 0].min()
        if dist >= (0.085 if s == 1 else -0.1 if s == 2 else 0.02):
            continue
        a = events(name, z, t, o, 10)
        lift = Lift(t, windows(a, t, 1))
        local = lift.add(z, (ref - q)[lift.ids])
        compatible = reason(evaluate5(sc, local, Counter())) == "ok"
        return (
            sc,
            c,
            dict(
                name=name,
                n=n,
                kind="S" + str(s),
                status="local" if compatible else "global",
                reference_lower=v[:, 1].min(),
                local_dof=3 * len(lift.ids),
                attempt=attempt,
            ),
        )
    raise RuntimeError((seed, s))


bases = dict(
    blind=8600000,
    smoke=7100000,
    base=7200000,
    pilot2=7350000,
    pilot=7300000,
    train=7400000,
    val=7500000,
    ID=7600000,
    hard=7700000,
    confirm=7800000,
    clock=7900000,
    Shape=8000000,
    Length=8100000,
    Density=8200000,
    Topology=8300000,
    Conflict=8400000,
    Combined=8500000,
)


def scene7(split, i):
    seed = bases[split] + i
    if (
        split in ("blind", "pilot", "pilot2", "hard", "smoke")
        or split in ("train", "val", "confirm", "clock")
        and i % 2
    ):
        sc, ref, m = known(
            seed,
            (i if split in ("blind", "pilot", "pilot2", "hard", "smoke") else i // 2)
            % 15
            + 1,
        )
    else:
        shift = (
            "-" + split
            if split in ("Shape", "Length", "Density", "Topology", "Combined")
            else ""
        )
        sc, m, ref = make6("test" + shift, seed - 6300000)
        if ref is not None:
            ref = coeff(ref, sc[2])
        if split == "Conflict":
            name, q, t, o = sc
            centre = q[
                np.argmin(np.linalg.norm(o[:, None] - q[None, :, :2], axis=2), 1), :2
            ]
            sc = name, q, t, np.vstack([o, 2 * centre - o])
            m.update(kind="opposed", status="unknown")
        if m["status"] == "known":
            m["status"] = "global"
        if m["status"] == "unknown":
            name, q, t, o = sc
            if any(
                sh.distance(
                    sh.Polygon(partition(name)[0]), sh.points((o - p[:2]) @ rot(p[2]))
                ).min()
                < 0.09
                for p in q[[0, -1]]
            ):
                m["status"] = "endpoint"
    m.update(seed=seed, split=split, id=i, obstacles=len(sc[3]))
    return sc, m, ref


def baseline(job):
    sc, m, ref = scene7(*job)
    res = []
    for j, k in enumerate(
        ["B0", "B1", "B2", "B4", "M0", "M4", "Coarse", "B1c", "B2c", "Row4"]
    ):
        r = old.compare(sc, k, outer=4 if j == 9 else 3)
        res.append(dict(r, **m, baseline="B" + str(j)))
    return res


if __name__ == "__main__":
    old.setup(True)
    save(
        "native",
        [
            x
            for a in batch(
                "native", [("base", i) for i in range(int(sys.argv[1]))], baseline
            )
            for x in a
        ],
    )
    for i in range(30):
        print(i, scene7("smoke", i)[1])
