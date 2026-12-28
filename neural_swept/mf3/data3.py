"""Disjoint scene-level local supervision. Never read MF2 test trajectories for training."""

from base import *
import ctypes as ct
from functools import lru_cache
from engine import arr
from scenarios import CASES, make
import shapely as sh
from math import comb


def extra(name, n, r):
    a = np.arange(n) * 2 * np.pi / n
    p = np.c_[np.cos(a), np.sin(a)] * r[:, None]
    ring = sh.Polygon(p).exterior
    pts = sh.get_coordinates(
        sh.line_interpolate_point(ring, np.arange(256) / 256, normalized=True)
    )
    c = [pts[0]]
    for _ in range(7):
        c.append(pts[np.linalg.norm(pts[:, None] - c, axis=2).min(1).argmax()])
    SHAPES[name] = (p, np.c_[c, np.zeros(8)])


extra("star", 18, np.tile([0.53, 0.31], 9))
extra("wave", 128, 0.43 + 0.07 * np.cos(np.arange(128) * 2 * np.pi * 7 / 128))
NAMES = list(SHAPES)
L = ct.CDLL(str(OUT / "local.so"))
ptr = ct.c_void_p
L.prepare.argtypes = [ptr]
L.prepare.restype = ptr
L.teacher.argtypes = [ptr, ct.c_int, arr, ct.c_int, arr, arr]
L.teacher.restype = None


@lru_cache(None)
def geo(name):
    return L.prepare(shape(name))


def teach(name, x, steps=256):
    y = np.zeros((len(x), 24))
    f = np.empty((len(x), 27))
    L.teacher(geo(name), len(x), np.ascontiguousarray(x, float), steps, y, f)
    return y, f


def sensitivity(name, dt):
    # Fixed durations imply an affine MINCO map. Unit columns are shared by x,y,yaw.
    u = np.zeros((4, 3))
    u[1, 0] = u[2, 1] = 1
    return evaluate(name, u, dt, [], "all", "hard_min", "global").c[:, :, :2]


def task(arg):
    split, sid, case, rep, steps = arg
    seed = 1010000 * (split + 1) + sid * 10000 + case * 100 + rep
    rng = np.random.default_rng(seed)
    name = NAMES[sid]
    _, q, t, o = make(CASES[case], seed * 7 + sid % 7)
    q += rng.normal(0, [0.012, 0.012, 0.025], q.shape)
    t *= rng.uniform(0.84, 1.15, 3)
    o += rng.normal(0, 0.015, o.shape)
    # E0 final iterate and initial iterate belong to one split.
    scene0 = (name, q, t, o)
    _, tr = solve(
        scene0, "E0", "long", CONFIG | dict(iterations=8, repair=0, long_ms=60000)
    )
    p, b, parts, _ = partition(name)
    S = sensitivity(name, t)
    X = []
    I = []
    J = []
    for state, Q in enumerate([q, np.array(tr["q"])]):
        if state and np.max(abs(Q - q)) < 1e-7:
            continue
        c = evaluate(name, Q, t, [], "all", "hard_min", "global").c
        for w in range(6):
            i = w // 2
            l = w % 2 * t[i] / 2
            h = l + t[i] / 2
            u = np.linspace(l, h, 9)
            poses = np.vander(u, 6, increasing=True) @ c[i]

            def add(pt, k, source, K):
                X.append([*c[i].ravel(), t[i], l, h, *pt, k])
                I.append([split, sid, seed, case, state, w, source, K])
                J.append(S[i])

            co, sn = np.cos(poses[:, 2]), np.sin(poses[:, 2])
            dx, dy = (o[:, None] - poses[None, :, :2]).transpose(2, 0, 1)
            z = np.stack((dx * co + dy * sn, dy * co - dx * sn), 2)
            d = (
                np.linalg.norm(z[:, :, None] - b[None, None, :, :2], axis=-1).min(1)
                - b[:, 2]
            )
            for j in np.argsort(d.min(1))[:5]:
                picks = np.flatnonzero(d[j] < 0.18)
                if len(picks) == 0:
                    picks = [d[j].argmin()]
                for k in picks:
                    add(o[j], k, 0, len(picks))
            for j in range(8):
                k = int(rng.integers(8))
                ring = parts[k][0]
                edge = int(rng.integers(len(ring)))
                a = ring[edge]
                v = ring[(edge + 1) % len(ring)] - a
                z = (
                    a
                    + v * (0 if j % 3 == 0 else rng.random())
                    + rng.normal(0, [0.012, 0.07, 0.15][j % 3], 2)
                )
                m = int(rng.integers(9))
                add(
                    poses[m, :2] + np.array([[co[m], -sn[m]], [sn[m], co[m]]]) @ z,
                    k,
                    1,
                    -1,
                )
    x = np.array(X)
    info = np.array(I)
    jac = np.array(J)
    y, f = teach(name, x, steps)
    time = x[:, 19] + y[:, 1] * (x[:, 20] - x[:, 19])
    phi = np.einsum("ij,ijk->ik", np.vander(time, 6, increasing=True), jac)
    support = phi[:, :, None] * y[:, None, 6:9]
    valid = (
        (y[:, 11] == 0)
        & (y[:, 12] == 0)
        & (y[:, 23] < 1e-5)
        & (y[:, 20] <= 1)
        & (abs(y[:, 0]) > 1e-6)
    )
    assert np.isfinite(y).all() and (y[:, 22] <= y[:, 0] + 1e-8).all()
    return dict(x=x, y=y, f=f, info=info, jac=jac, support=support, valid=valid)


def generate(tag, reps, steps):
    folder = OUT / tag
    folder.mkdir(exist_ok=True)
    for name in NAMES:
        geo(name)
    with mp.get_context("fork").Pool(12) as pool:
        for split, n in enumerate(reps):
            file = folder / f"split{split}.npz"
            if file.exists():
                continue
            ids = range(6) if split < 3 else range(9)
            tasks = [
                (split, i, j, r, steps)
                for i in ids
                for j in range(14)
                for r in range(n)
            ]
            rows = pool.map(task, tasks)
            a = {k: np.concatenate([z[k] for z in rows]) for k in rows[0]}
            print(
                split,
                len(a["x"]),
                "valid",
                a["valid"].sum(),
                "inside",
                a["y"][:, 10].sum(),
                "real",
                sum(a["info"][:, 6] == 0),
                flush=True,
            )
            with file.with_suffix(".tmp").open("wb") as fp:
                np.savez(fp, **a)
            file.with_suffix(".tmp").replace(file)
    dump(
        folder / "teacher.json",
        dict(
            steps=steps,
            version=hashlib.sha256((D / "local.cpp").read_bytes()).hexdigest(),
            reps=reps,
            shapes=NAMES,
            cases=CASES,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        generate("pilot", [1, 1, 1, 1], 96)
    else:
        generate("data", [8, 2, 2, 2], 384)
