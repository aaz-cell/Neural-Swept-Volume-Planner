from repair import *
from dual6 import *
from math import comb
from concurrent.futures import ProcessPoolExecutor
import pickle


def paired6(split, i):
    # Independent streams for shape, trajectory, layout. Same test seed for counterfactual shifts.
    phase, _, shift = split.partition("-")
    seed = (
        dict(
            train=6100000,
            val=6200000,
            test=6300000,
            oracle=6400000,
            confirm=6500000,
            grid=6600000,
            case=6700000,
            serial=6950000,
            clock=6800000,
            smoke=6900000,
        )[phase]
        + i
    )
    rng = np.random.default_rng(seed)
    novel = lambda x: x in shift or shift == "Combined"
    name = str(rng.choice(names[6:] if novel("Shape") else names[:6]))
    n = int(rng.choice([10, 15, 20, 30]))
    if novel("Length"):
        n = 60
    density = float(rng.choice([0.06, 0.15, 0.26]))
    if novel("Density"):
        density = 0.55
    kind = str(
        rng.choice(
            [
                "single",
                "deep",
                "pinch",
                "curve",
                "bend",
                "turn",
                "corridor",
                "multi",
                "witness",
                "witness",
            ]
        )
    )
    if phase == "case":
        kind = ["single", "pinch", "turn"][i % 3]
        if kind == "turn":
            name = "long"
    yaw = np.full(n + 1, rng.uniform(-np.pi, np.pi))
    u = np.arange(n + 1)
    if kind == "curve":
        yaw += 0.45 * np.sin(u * 0.6)
    if kind == "bend":
        yaw += 0.8 * np.tanh((u - n / 2) / 1.6)
    t = np.full(n, rng.uniform(1.7, 2.1))
    step = 0.64 * np.c_[np.cos(yaw), np.sin(yaw)]
    if kind == "turn":
        yaw[n // 2 :] += rng.uniform(1.1, 2.35)
        t[:] = 2.8
        step = 0.64 * np.c_[np.cos(yaw), np.sin(yaw)]
        step[n // 2 - 1 : n // 2 + 1] = 0
    q = np.c_[np.vstack([np.zeros(2), step[:-1].cumsum(0)]), yaw]
    c = spline(t, bc0(q), q[1:-1], False)[0]
    rng = np.random.default_rng(seed + 4000000)
    ids = rng.permutation(np.arange(1, n - 1))[: max(1, round(n * density))]
    if kind in ("single", "witness"):
        ids = ids[:1]
    if kind == "turn":
        ids = [n // 2 - 1]
    poly = partition(name)[0]
    obs = []
    for j in ids:
        p = basis(t[j] * rng.uniform(0.3, 0.7)) @ c[j]
        side = rng.choice([-1, 1])
        gap = {"deep": -0.21, "witness": 0.127}.get(kind, rng.uniform(-0.09, 0.055))
        for sign in ([side, -side] if kind in ("corridor", "pinch") else [side]):
            h = (poly[:, 1] * sign).max()
            off = gap if side == sign else (0.18 if kind == "corridor" else 0.04)
            obs.append(p[:2] + rot(p[2]) @ np.array([0.0, sign * (h + off)]))
        if kind == "turn":
            obs.append(
                p[:2]
                + rot(p[2])
                @ np.array([rng.uniform(-0.7, 0.7), -side * rng.uniform(0.36, 0.64)])
            )
    o = np.array(obs)
    if novel("Topology"):
        # Same number of obstacles; pull their distribution onto a U-shaped boundary.
        p = q[n // 2]
        arc = np.linspace(0, 3, len(o) + 2)[1:-1]
        uv = np.c_[
            np.clip(arc - 1, 0, 1) * 1.2 - 0.6,
            np.maximum(1 - arc, arc - 2) * 1.1 + 0.42,
        ]
        o = p[:2] + uv @ rot(-p[2])
    if phase in ["train", "val", "test", "confirm"] and i % 47 == 0:
        o = np.vstack([o, q[0, :2]])
    ref = None
    if kind == "witness" and reason(stats4(c, t, gate5(name, c, t, o))) == "ok":
        ref = q.copy()
        q[1:-1, :2] += (
            np.exp(-(((u[1:-1] - ids[0] - 0.5) / 1.3) ** 2))[:, None]
            * side
            * rng.uniform(0.15, 0.29)
            * rot(p[2])[:, 1]
        )
    end = min(
        sh.distance(sh.Polygon(poly), sh.points((o - p[:2]) @ rot(p[2]))).min()
        for p in q[[0, -1]]
    )
    return (
        (name, q, t, o),
        dict(
            seed=seed,
            split=split,
            id=i,
            kind=kind,
            name=name,
            n=n,
            obstacles=len(o),
            status=(
                "endpoint" if end < 0.09 else "known" if ref is not None else "unknown"
            ),
        ),
        ref,
    )


from online9 import *
from scipy.ndimage import distance_transform_edt
from PIL import Image
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix


def evaluate(sc, m):
    group = [
        (0, "Long"),
        (1, "Long"),
        (2, "Long"),
        (7, "Long"),
        (7, "Value"),
        (7, "R7"),
    ]
    np.random.default_rng(m["seed"]).shuffle(group)
    return [dict(**m, **solve(sc, sel, key)[0]) for sel, key in group]


def factors(job):
    sp, k = job
    sc, m, _ = paired6("test-" + sp, 17000000 + k)
    m["split"] = sp
    return evaluate(sc, m)


def external(job):
    (k,) = job
    start = now()
    im = np.array(Image.open(O / "turtlebot3_world.pgm"))
    occ = np.argwhere(im == 0) * 0.05
    free = distance_transform_edt(im == 254) * 0.05
    valid = free > 0.23
    p = np.argwhere(valid)
    rng = np.random.default_rng(95200 + k)
    ids = np.flatnonzero(free[valid] > 0.52)
    i, j = rng.choice(ids, 2, replace=False)
    for h in range(50):
        if np.linalg.norm(p[i] - p[j]) > 44:
            break
        j = rng.choice(ids)
    m = dict(seed=95200 + k, id=k, src=str(p[i]), dst=str(p[j]), split="Nav2")
    idx = np.full(im.shape, -1)
    idx[valid] = np.arange(len(p))
    a = []
    b = []
    w = []
    for off in [[0, 1], [1, 0], [1, 1], [1, -1]]:
        nbr = idx[tuple((p + off).T)]
        ix = np.flatnonzero(nbr >= 0)
        a.extend(ix)
        b.extend(nbr[ix])
        w.extend(np.full(len(ix), np.linalg.norm(off)))
    graph = csr_matrix((w, (a, b)), shape=(len(p), len(p)))
    dist, prev = shortest_path(
        graph, directed=False, indices=i, return_predecessors=True
    )
    if not np.isfinite(dist[j]):
        return [dict(**m, frontend="no_path")]
    path = [j]
    while path[-1] != i:
        path.append(prev[path[-1]])
    points = p[path[::-1]] * 0.05
    u = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    knots = np.linspace(0, u[-1], max(6, int(u[-1] / 0.32)))
    pos = np.stack([np.interp(knots, u, row) for row in points.T], 1)
    vel = np.gradient(pos, axis=0)
    q = np.c_[pos, np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))]
    m.update(frontend="ok", frontend_ms=elapsed(start), name="circle", n=len(q) - 1)
    return evaluate(
        ("circle", q, np.full(len(q) - 1, 2.5), np.ascontiguousarray(occ)), m
    )


if __name__ == "__main__":
    params(801)
    weights8(801)
    rules()
    group = [
        "None",
        "Length",
        "Shape",
        "Topology",
        "Density",
        "LengthDensity",
        "LengthShape",
        "LengthTopology",
        "DensityTopology",
        "ShapeTopology",
        "Combined",
    ]
    for tag, jobs, fn in [
        ("external", [(k,) for k in range(50)], external),
        ("factors", list(it.product(group, range(120))), factors),
    ]:
        write(tag, [r for rows in runbatch(tag, jobs, fn) for r in rows])
