"""11.58. Cheaper search on the unchanged heading graph. Alternate front only.
A projection witness is never a plan: recover all angles or re-enter the full graph.
"""

from integer11 import (
    route as common_route,
    paired11,
    audit_route,
    Plan,
    check_map as _map,
)
from route11 import AxialMap
from front11 import *
from tiles11 import attempt
from bracket11 import C as TILES
from flow11 import limits

module = ct.CDLL(str(OUT / "angle11.so"))
engine = module.angle11
engine.restype = I
engine.argtypes = [P] + [I] * 5 + [P, I, D, P]
edge_test = module.angle_edges11
edge_test.argtypes = [P, P]
edge_test.restype = I
KEYS = (
    "expanded",
    "graph_edges",
    "stencils",
    "fixed_found",
    "lifted",
    "retried",
    "flat_nodes",
    "projected_nodes",
    "full_nodes",
    "price",
    "fail_step",
)
MODES = ["bucket", "lift", "union", "full"]


def graph(s, task, kind, cap):
    p = np.empty((65536, 3))
    values = np.zeros(len(KEYS))
    code = engine(
        s.handle,
        *task[1],
        *task[2],
        (MODES + ["heap"]).index(kind),
        ptr(p),
        len(p),
        max(0.0, cap * 0.001),
        ptr(values)
    )
    if code == -3:
        raise RuntimeError("inconsistent cost bucket or lift")
    return (
        code,
        p[:code].copy() if code > 0 else None,
        dict(zip(KEYS, map(int, values))),
    )


def one(g, task, name, k, cap, sol):
    tic = now()
    s = Solid(partition(name)[0], g, gate=2)
    ep = np.c_[g.world(np.array(task[1:3])), np.full(2, g.origin[2])]
    if s.query(ep, 0.1)[:, DIST].min() < SAFE:
        return finish(
            s, g, None, None, ep, collections.Counter(), "endpoint", tic, cap, sol
        )
    code, p, info = graph(s, task, k, cap - ms(tic))
    stats = collections.Counter(info)
    stats["front_ms"] = ms(tic)
    if code < 2:
        return finish(
            s,
            g,
            None,
            None,
            ep,
            stats,
            {-2: "limit", -1: "timeout", 0: "front", 1: "zero_length"}[code],
            tic,
            cap,
        )
    p[:, 2] = np.unwrap(p[:, 2])
    p = compact(p)
    c, t = profile(p)
    stats.update(
        dict(
            n=len(t),
            turns=int((abs(np.diff(p[:, 2])) > 1.0e-8).sum()),
            fit_ms=ms(tic) - stats["front_ms"],
        )
    )
    return finish(s, g, c, t, ep, stats, "ok", tic, cap, sol)


def measure(g, task, name, k, cap):
    start = now()
    _map(g)
    if (
        k == "axial"
        or g.discs
        or g.r < 0.4
        or 1.5 * g.r <= np.linalg.norm(partition(name)[0], axis=1).max() + 0.091
        or g.a.size > 6.0e6
    ):
        r, p = common_route(g, task, name, "axial", cap)
        r.update(eligible=0 if k != "axial" else None)
    elif np.array_equal(task[1], task[2]):
        r, p = (
            dict(
                eligible=1,
                success=0,
                reason="zero_length",
                queries=0,
                audit_ms=0.0,
                wrong=0,
            ),
            None,
        )
    else:
        angle = AxialMap(g)
        total = collections.Counter()
        stages = {}
        p = None
        R = np.max(np.linalg.norm(partition(name)[0], axis=1))
        for phase in TILES["frontends"]:
            sol = {}
            left = cap - ms(start)
            if left <= 0:
                break
            if phase == "turn":
                r = one(angle, task, name, k, left, sol)
            else:
                level = TILES[phase]
                if R + 0.090001 >= g.r * (1 - 1 / level["phase"]):
                    continue
                r = attempt(
                    angle,
                    task,
                    name,
                    level["phase"],
                    level["angles"],
                    level["joint"],
                    left,
                    sol,
                )
            selected = phase
            for key in (
                "queries",
                "poses",
                "pairs",
                "front_ms",
                "graph_edges",
                "expanded",
                "stencils",
                "verify_ms",
                "audit_ms",
                "area_checks",
                "fit_ms",
                "splits",
            ):
                total[key] += r.get(key, 0)
            stages.update({key: r[key] for key in KEYS[3:] if key in r})
            stages[phase + "_why"] = r["reason"]
            if r["reason"] != "front":
                break
        if not stages:
            return (
                dict(
                    success=0,
                    ms=ms(start),
                    reason="timeout",
                    queries=0,
                    audit_ms=0.0,
                    wrong=0,
                ),
                None,
            )
        r.update(total)
        r.update(
            stages,
            eligible=1,
            selected=selected,
            independent_inside=total["audit_ms"],
            integer_ms=total["audit_ms"],
            audit_ms=0.0,
        )
        if r["success"]:
            c, t = sol["c"], sol["t"]
            assert r["integer_code"] == 1 and r["lower"] >= SAFE and r["wrong"] == 0
            valid, bounds = limits(c, t)
            if not (valid == 1).all():
                r.update(success=0, reason="continuous_limits")
            else:
                r.update(derivative_upper=bounds[:, 1].max())
                p = Plan(c, t)
    elapsed = ms(start)
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        p = None
    r.update(ms=elapsed, over=max(0.0, elapsed - cap))
    return r, p


def explicit(s, task):
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse import coo_matrix

    H, W = s.mask.shape
    v = np.zeros((8, H, W, 10), np.uint8)
    assert edge_test(s.handle, ptr(v)) == 0
    a, y, x, d = v.nonzero()
    row = (a * H + y) * W + x
    Y = y + np.array([0, 0, 1, -1, 1, 1, -1, -1, 0, 0])[d]
    X = x + np.array([1, -1, 0, 0, 1, -1, 1, -1, 0, 0])[d]
    A = (a + np.array([0] * 8 + [1, -1])[d]) % 8
    col = (A * H + Y) * W + X
    turn = int(np.floor(0.5 + 12 * max(0.14, 0.7 * s.radius) * np.pi / 4 / s.r))
    weights = np.array([12] * 4 + [17] * 4 + [turn, turn])[d]
    n = 8 * H * W
    matrix = coo_matrix((weights, (row, col)), shape=(n, n)).tocsr()
    st, dst = [int(np.ravel_multi_index(j, s.mask.shape)) for j in task[1:3]]
    return [dijkstra(matrix[:u, :u], indices=st)[dst] for u in (H * W, n)]


def test():
    pin()
    rng = np.random.default_rng(115801)
    rows = []
    for i in range(168):
        g0 = rng.random((13, 15)) < rng.uniform(0.11, 0.38)
        task = (i, [2, 1], [10, 13], 0.0)
        g0[:4, :4] = False
        g0[-4:, -4:] = False
        name = ("rect", "U", "L", "long", "hook", "circle", "jackal")[i % 7]
        g = Grid(
            g0,
            [0.62, 1.0, 1.15][i // 7 % 3],
            [rng.uniform(-40, 40), 2.6, rng.uniform(-8, 8)],
        ).setup()
        b = partition(name)[0]
        s = Solid(b, g, gate=2)
        flat, total = explicit(s, task)
        for k in MODES:
            code, p, extra = graph(s, task, k, 10000.0)
            assert code >= 0 and (code > 0) == bool(np.isfinite(total)), (
                k,
                code,
                i,
                total,
            )
            if code > 0:
                assert extra["price"] >= total
                if k == "full" or (k == "bucket" and not np.isfinite(flat)):
                    assert extra["price"] == total
                if k in ("bucket", "lift") and np.isfinite(flat):
                    assert extra["price"] == flat
                p[:, 2] = np.unwrap(p[:, 2])
                c, t = profile(compact(p))
                why, v = full_audit(g, b, c, t, p[[0, -1]])
                if why != "ok":
                    raise AssertionError((i, k, why))
            rows.append(
                dict(try_id=i, method=k, found=code > 0, opt=total, fixed=flat, **extra)
            )
    print(
        "cases",
        len(rows),
        "found",
        sum(i["found"] for i in rows),
        "lifts",
        sum(i["lifted"] for i in rows),
        "fallbacks",
        sum(i["retried"] for i in rows),
    )
    write(OUT / "angle_tests.csv", rows)


def run(split):
    spec = json.loads(Path(__file__).with_suffix(".json").read_text())
    paired11.compare(
        "angle_" + split,
        split,
        True,
        spec["methods"][split],
        spec["budget_ms"],
        spec["seed"],
        measure,
        audit_route,
        stamp=spec,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test()
        else:
            run(k)
