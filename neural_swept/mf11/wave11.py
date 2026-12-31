"""Isolate the contribution of the queue. Keep the exact same directed edges,
heuristic, cost and tie order. Test the approximation to the search metric
independently of the new interval checker's effectiveness.
"""

from angle11 import *
from angle11 import _map
import raster11
from portfolio11 import iterator

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def evaluate(g, task, name, kind, cap, *, fine_search=raster11.search, reducer=None):
    if kind != "hybrid" or g.r >= 0.4 or g.discs:
        return measure(g, task, name, kind if kind != "hybrid" else "bucket", cap)
    start = now()
    _map(g)
    if np.array_equal(task[1], task[2]):
        return (
            dict(
                success=0,
                reason="zero_length",
                ms=ms(start),
                queries=0,
                audit_ms=0.0,
                wrong=0,
            ),
            None,
        )
    sol = {}
    r = raster11.plan(
        AxialMap(g),
        task,
        name,
        "fine16",
        cap,
        sol,
        searcher=fine_search,
        reducer=reducer,
    )
    r.update(
        integer_ms=r["audit_ms"],
        independent_inside=r["audit_ms"],
        audit_ms=0.0,
        selected="fine16",
        eligible=0,
    )
    plan = None
    if r["success"]:
        assert (
            r["integer_code"] == 1
            and r["integer_ms"] > 0
            and r["wrong"] == 0
            and r["lower"] >= SAFE
        )
        c, t = sol["c"], sol["t"]
        status, bounds = limits(c, t)
        if (status == 1).all():
            r.update(derivative_upper=bounds[:, 1].max())
            plan = Plan(c, t)
        else:
            r.update(success=0, reason="continuous_limits")
    elapsed = ms(start)
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        plan = None
    r.update(ms=elapsed, over=max(0.0, elapsed - cap))
    return r, plan


def test():
    pin()
    rng = np.random.default_rng(115904)
    rows = []
    for i in range(512):
        h, w = map(int, rng.integers(9, 105, 2))
        obs = rng.random((h, w)) < rng.uniform(0.005, 0.46)
        task = (i, [1, 2], [h - 3, w - 2], 0.0)
        obs[:4, :4] = False
        obs[-4:, -4:] = False
        name = ("rect", "U", "L", "long", "hook", "circle", "jackal")[i % 7]
        g = Grid(
            obs,
            [0.62, 1.0, 1.15][i // 7 % 3],
            [rng.uniform(-40, 40), 2.6, rng.uniform(-8, 8)],
        ).setup()
        b = partition(name)[0]
        s = Solid(b, g, gate=2)
        code, curve, info = graph(s, task, "bucket", 20000.0)
        alt, c, q = graph(Solid(b, g, gate=2), task, "heap", 20000.0)
        assert code >= 0 and code == alt and np.array_equal(curve, c) and info == q, (
            i,
            code,
            alt,
            info,
            q,
        )
        if i < 32:
            # Use compact subsets for the explicit Dijkstra checks in angle11.test.
            assert info["expanded"] >= 0 and info["price"] >= 0
        rows.append(dict(index=i, shape=name, rows=h, cols=w, vertices=code, **info))
    write(OUT / "wave_tests.csv", rows)
    print(
        len(rows),
        "independent finite graphs",
        sum(r["vertices"] > 0 for r in rows),
        "paths, all identical",
    )


def run(split):
    ext = (
        {"source": lambda: iterator("ros2"), "population": 339}
        if split == "ros2"
        else {}
    )
    name = "wave_" + split
    paired11.compare(
        name,
        split,
        True,
        SPEC["methods"][split],
        SPEC["budget_ms"],
        SPEC["seed"],
        evaluate,
        audit_route,
        stamp=SPEC,
        **ext
    )
    data = read(OUT / (name + ".csv"))
    if "heap" in SPEC["methods"][split]:
        common = 0
        for rows in group(data, "uid").values():
            a, b = [
                next(r for r in rows if r["method"] == key)
                for key in ("heap", "bucket")
            ]
            if "timeout" in (a["reason"], b["reason"]):
                continue
            assert (a["reason"], a["coef_sha"]) == (b["reason"], b["coef_sha"]), (
                a["uid"],
                a["reason"],
                b["reason"],
            )
            if int(a["success"]):
                common += 1
        print("identical confirmed trajectories when both completed", common)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test()
        else:
            run(k)
