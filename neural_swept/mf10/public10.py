from maps10 import *
import ctypes as ct
from scipy.ndimage import distance_transform_edt

search = ct.CDLL(str(O / "astar.so")).search10
search.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_void_p]


def geometry():
    for name, p in [
        (
            "jackal",
            [[-0.254, -0.215], [0.254, -0.215], [0.254, 0.215], [-0.254, 0.215]],
        ),
        (
            "asym",
            [[-0.32, -0.14], [0.24, -0.23], [0.38, 0.06], [0.03, 0.29], [-0.3, 0.16]],
        ),
        (
            "hook",
            [
                [-0.32, -0.26],
                [0.38, -0.26],
                [0.38, 0.17],
                [0.2, 0.17],
                [0.2, -0.08],
                [-0.08, -0.08],
                [-0.08, 0.29],
                [-0.32, 0.29],
            ],
        ),
    ]:
        register(name, np.array(p))


def dataset(d, f):
    if d == "barn":
        return barn(f)
    if d == "nav":
        grid = ros(raw / "turtlebot3_world.yaml")
        r = table("points")[::6]
        pair = lambda x: [len(grid.a) - 1 - int(x[0]), int(x[1])]
        return grid, [
            (
                int(v["id"]),
                pair(v["src"].strip("[]").split()),
                pair(v["dst"].strip("[]").split()),
                0.0,
            )
            for v in r
        ]
    return moving(d, f)


def prep(grid, task, name, check=False):
    idx, a, b, level = task
    t0 = now()
    body = partition(name)[0]
    yaw = np.pi / 2 if grid.discs else grid.origin[2]
    meta = dict(id=idx, name=name, difficulty=level, src=str(a), dst=str(b))

    def finish(why, sc=None, rest=False):
        return dict(**meta, front=why, front_ms=elapsed(t0), rest=int(rest)), sc

    p = grid.world(np.array([a, b]))
    endpoints = getattr(grid, "poses", np.c_[p, [yaw, yaw]])
    if grid.distances(body, endpoints).min() < 0.09:
        return finish("endpoint")
    arr = grid.front
    path = np.empty(arr.size, np.int32)
    m = search(
        arr.ctypes.data,
        *arr.shape,
        *[int(np.ravel_multi_index(x, arr.shape)) for x in [a, b]],
        path.ctypes.data,
    )
    if m < 2:
        return finish("no_path")
    points = grid.world(np.array(np.unravel_index(path[:m][::-1], arr.shape)).T)
    points[[0, -1]] = endpoints[:, :2]
    u = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    knots = np.linspace(
        0, u[-1], max(7, int(np.ceil(u[-1] / max(0.48, 1.65 * grid.r))) + 1)
    )
    pos = np.stack([np.interp(knots, u, v) for v in points.T], 1)
    v = np.gradient(pos, axis=0)
    heading = np.unwrap(
        np.r_[endpoints[0, 2], np.arctan2(v[1:-1, 1], v[1:-1, 0]), endpoints[1, 2]]
    )
    q = np.c_[pos, heading]
    n = len(q) - 1
    meta.update(segments=n)
    # Rest at chunk joins. Audit the entire route, including unchanged chunks.
    chunks = np.array_split(
        np.arange(n), int(np.ceil(n / getattr(grid, "block_size", 12)))
    )
    t = np.full(n, 3.8 if grid.r > 0.5 else 2.6)
    cs = []
    try:
        for r in chunks:
            cs.append(coeff(q[r[0] : r[-1] + 2], t[r]))
    except (ValueError, ArithmeticError):
        return finish("fit")
    allc = np.vstack(cs)
    if not np.isfinite(allc).all():
        return finish("fit")

    def valid(c, t):
        res = stats4(c, t, np.zeros((len(t), 5)))
        ok = (
            res["join"] < 1e-7
            and res["dynamic"] <= 1.000001
            and certify(grid, body, c, t)[0] == "ok"
        )
        if check and ok:
            audit_grid(grid, body, c, t)
        return ok

    if valid(allc, t):
        return finish("direct", rest=True)
    # Select the first failing rest-to-rest block, independently test all remaining pieces.
    for k, r in enumerate(chunks):
        if not valid(cs[k], t[r]):
            tail = r[-1] + 1
            rest = tail == n or valid(allc[tail:], t[tail:])
            qs = q[r[0] : r[-1] + 2].copy()
            meta.update(block=k, changed=len(r))
            return finish("repair", (name, qs, t[r], grid.cloud(qs)), rest)
    return finish("unresolved")


def spec():
    for d, files in maps():
        for i, f in enumerate(files):
            yield d, f, (
                "jackal"
                if d == "barn"
                else ["circle", "rect", "long", "L", "U", "asym", "hook"][i % 7]
            )
    yield "nav", 0, "circle"


def prepare(job, check=False):
    d, f, name = job
    grid, tasks = dataset(d, f)
    grid.setup()
    grid.front = np.ascontiguousarray(
        distance_transform_edt(~grid.a) * grid.r < (0.30 if d == "barn" else 0.21),
        np.uint8,
    )
    return [
        (dict(**m, dataset=d, map=f), sc)
        for m, sc in [prep(grid, t, name, check) for t in tasks]
    ]


def run(job):
    d, f, name, mode = job
    cache = O / "inputs" / f"{d}_{f}_{name}.pkl"
    tasks = pickle.loads(cache.read_bytes())
    grid = dataset(d, f)[0].setup()
    out = []
    for m, sc in (
        tasks[:3]
        if mode == "timed"
        else tasks[::10] if mode in ("confirm", "transfer", "more") else tasks
    ):
        methods = (
            ["B2", "B3", "B5"]
            if mode == "early"
            else ["B2", "B3", "B5", "C0", "C4", "C5", "C6"]
        )
        if mode == "more":
            methods = ["B0", "B1", "B4", "B6", "C1", "C2", "C3"]
        if mode == "transfer":
            methods = [
                k + "-" + str(j) for k in ["C4", "C5", "C6"] for j in [1001, 1002, 1003]
            ]
        np.random.default_rng(m["id"] + 981).shuffle(methods)
        for method in methods:
            row = dict(**m, method=method)
            if sc is not None:
                if method[0] == "B":
                    r, c = baseline(sc, int(method[1:]))
                else:
                    from net10 import repair

                    r, c = repair(
                        sc,
                        method.split("-")[0],
                        seed=int(method.split("-")[-1]) if "-" in method else 1001,
                    )
                row.update(r)
                row["point_ok"] = r["success"]
                start = now()
                if c is not None:
                    body = partition(sc[0])[0]
                    status, lo, hi, n = certify(grid, body, c, sc[2])
                    row.update(
                        grid_lower=lo, grid_upper=hi, grid_calls=n, grid_reason=status
                    )
                    if status != "ok":
                        row["reason"] = "grid_" + status
                    row["success"] = int(status == "ok")
                row["area_ms"] = elapsed(start)
                row["ms"] += row["area_ms"]
                if row["ms"] > 35:
                    row.update(success=0, reason="timeout", over=row["ms"] - 35)
                if row["success"]:
                    t0 = now()
                    # Independent half-step audit with stricter temporal envelopes.
                    try:
                        audit_grid(grid, body, c, sc[2])
                    except AssertionError:
                        row.update(success=0, reason="audit_grid_reject")
                    row["audit_ms"] += elapsed(t0)
            row["plan_ok"] = int(
                m["front"] == "direct" or (row.get("success") and m["rest"]) or 0
            )
            row["total_ms"] = m["front_ms"] + row.get("ms", 0)
            out.append(row)
    return out


def audit_grid(grid, body, c, t):
    ctrl = Bmat @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    dv = 5 * np.diff(ctrl, axis=1) / t[:, None, None]
    speed = (
        np.linalg.norm(dv[:, :, :2], axis=2)
        + np.linalg.norm(body, axis=1).max() * abs(dv[:, :, 2])
    ).max(1)
    ix = np.arange(len(t))
    for n in [16, 64, 256, 1024]:
        v = (basis(t[ix, None] * (np.arange(n) + 0.5) / n) @ c[ix]).reshape(-1, 3)
        d = grid.distances(body, v).reshape(len(ix), n).min(1)
        assert np.min(d) >= 0.09
        ix = ix[d - speed[ix] * t[ix] / (2 * n) - 1e-8 < 0.09]
        if not len(ix):
            return
    assert certify(grid, body, c[ix], t[ix], 14)[0] == "ok"


if __name__ == "__main__":
    geometry()
    jobs = list(spec())
    mode = sys.argv[1]
    if mode == "prep":
        rows = runbatch("inputs", jobs, prepare)
        write("front", [m for part in rows for m, sc in part])
    else:
        if mode == "early":
            jobs = [x for x in jobs if x[0] in ["room", "maze", "barn"]]
        if mode == "timed":
            jobs = [x for x in jobs if x[0] != "barn" or int(x[1]) % 10 == 0]
        if mode in ("serialpublic", "timed", "confirm", "transfer", "more"):
            from net10 import warm, model

            pin()
            warm()
            if mode == "transfer":
                for v in ["C4", "C5", "C6"]:
                    for j in [1002, 1003]:
                        model(v, j)
            rows = [run((*x, mode)) for x in jobs]
        else:
            rows = runbatch(mode, [(*x, mode) for x in jobs], run)
        write(mode, [r for v in rows for r in v])
