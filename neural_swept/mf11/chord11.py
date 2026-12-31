"""11.98. Control the construction of a convex hull, not any safety bound."""

from collections import Counter
import json, sys
from pathlib import Path
import numpy as np
import shapely as sh
from protocol import OUT, Grid, partition, pin, read, group, write
from threshold11 import threshold
from oneclock11 import startup, execute, paired11, control

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
TAG = SPEC["tag"]


def timed(g, sc, name, k, cap):
    method = k.removesuffix("_points")
    mode = "boxes" if k.endswith("_points") else "chords"
    return execute(g, sc, name, method, cap, verification=mode)


def run():
    methods = SPEC["methods"]
    startup([k.removesuffix("_points") for k in methods])
    paired11.compare(
        TAG,
        "original",
        False,
        methods,
        SPEC["cap_ms"],
        SPEC["seed"],
        timed,
        control,
        stamp=SPEC,
        population=SPEC["population"],
    )


def report():
    from late_report11 import record
    import inference11

    record(TAG, SPEC["contrasts"])
    rows = inference11.compute(TAG, SPEC["contrasts"])
    p = 0.0
    for i, w in enumerate(sorted(rows, key=lambda x: x["cluster_p"])):
        p = max(p, w["cluster_p"] * (len(rows) - i))
        w["cluster_holm"] = min(1.0, p)
    target = OUT / "tables" / TAG
    write(target / "map_signs.csv", rows)
    out = []
    for (uid,), part in group(read(OUT / (TAG + ".csv")), "uid").items():
        arms = {r["method"]: r for r in part}
        for k in ("gate", "base"):
            a, b = arms[k], arms[k + "_points"]
            same = bool(int(a["success"]) * int(b["success"]))
            if same:
                assert (
                    a["coef_sha"] == b["coef_sha"]
                    and a["veto_hull_calls"] == b["veto_hull_calls"]
                ), (k, uid)
            out.append(
                dict(
                    method=k,
                    uid=uid,
                    map=a["map"],
                    dataset=a["dataset"],
                    reason=a["reason"],
                    ref=b["reason"],
                    both=int(same),
                    delta=int(a["success"]) - int(b["success"]),
                    delta_ms=float(a["ms"]) - float(b["ms"]),
                    chord_ms=a["veto_hull_ms"],
                    point_ms=b["veto_hull_ms"],
                )
            )
    write(target / "control.csv", out)
    print(Counter((r["method"], r["delta"], r["both"]) for r in out))


def test():
    from entry11 import World, footprint
    from unittest.mock import patch

    pin()
    rng = np.random.default_rng(SPEC["seed"])
    # Degenerate vertex sets: repeats, collinearity, very thin polygons.
    for n in (3, 4, 96):
        p = rng.normal(size=(100, n, 2))
        p[0] = 0.0
        p[1, :, 1] = p[1, :, 0]
        p[2, :, 0] = np.arange(n)
        p[2, :, 1] *= 1.0e-16
        p[3, 1:] = p[3, 0]
        for cloud in (p, p[:, ::-1], p[:, rng.permutation(n)]):
            assert sh.equals(
                sh.convex_hull(sh.linestrings(cloud)), sh.convex_hull(sh.multipoints(p))
            ).all()
    out = []
    for i in range(768):
        a = rng.random((21, 25)) < 0.05
        g = Grid(a, [0.21, 0.5, 1.5][i % 3], rng.normal(size=3), i % 2 == 1).setup()
        b = partition(["rect", "circle", "L", "U", "jackal", "long", "hook"][i % 7])[
            0
        ] * rng.uniform(0.2, 1.8)
        t = rng.uniform(0.12, 3.5, 1 + i % 6)
        c = (
            rng.normal(size=(len(t), 6, 3))
            * 0.035
            / t[:, None, None] ** np.arange(6)[None, :, None]
        )
        c[:, 0, :2] += g.world(rng.uniform([0, 0], [24, 20], (len(t), 2)))
        c[:, 0, 2] += rng.normal(0, 4, len(t))
        if i % 3 == 0:
            c[:, 1, 2] += rng.normal(0, 13) / t
        depth = 0 if i % 11 == 0 else 17
        u = threshold(g, b, c, t, depth=depth)
        v = threshold(g, b, c, t, depth=depth, chords=True)
        assert u == v, (i, u, v)
        out.append(dict(i=i, discs=int(g.discs), status=u[0], calls=u[3], depth=u[4]))
    a = np.zeros((16, 16), bool)
    a[8, 8] = True
    g = Grid(a, 0.2).setup()
    b = partition("long")[0]
    c = np.zeros((1, 6, 3))
    c[0, 0] = [1.1, 1.7, -np.pi / 2]
    c[0, 1] = [0.0, 0.0, np.pi]
    assert threshold(g, b, c, np.ones(1), chords=True)[0] == "witness"
    assert threshold(g, b, c, np.ones(1), depth=0, chords=True)[0] == "unresolved"
    world = World(a, 1.0)
    body = footprint([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)
    for method in ("boxes", "chords"):
        good = world.repair(body, q, t, cap_ms=500.0, review=method)
        assert good.plan is not None and good.stats["veto_code"] == "ok"
        with patch("veto11.threshold", return_value=("unresolved", 0.0, 0.0, 1, 1)):
            bad = world.repair(body, q, t, cap_ms=500.0, review=method)
            assert (
                bad.plan is None and bad.stats["reason"] == "veto_threshold_unresolved"
            )
        with patch("oneclock11.ms", return_value=502.0):
            late = world.repair(body, q, t, cap_ms=500.0, review=method)
            assert late.plan is None and late.stats["reason"] == "timeout"
    write(OUT / "chord_tests.csv", out)
    print("chords", Counter(r["status"] for r in out), flush=True)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        {"test": test, "run": run, "report": report}[op]()
