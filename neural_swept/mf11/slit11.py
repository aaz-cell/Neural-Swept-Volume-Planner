"""An explicit post-hoc feasible trajectory through a sub-cell doorway.

The evidence is a complete trajectory, including lift of the final rotation.
This code is never imported as an action of a planner.
"""

import numpy as np
import hashlib, io, json, sys
from pathlib import Path
from bonn11 import lock, make_grid, data, shapes, grid_hash
from protocol import OUT, partition, write, read, sha, atomic
from closure11 import check
from front11 import profile
from lift11 import lift

S = json.loads(Path(__file__).with_suffix(".json").read_text())
dest = OUT / "slit"


def source():
    shapes()
    h = lock()
    assert h["tasks"] == S["lock"]
    g = make_grid("mit")
    assert grid_hash(g) == h["grids"]["mit"] and g.r == 0.05 and g.origin[2] == 0
    ((m, sc),) = [v for v in data("mit", g, "rect")[0] if v[0]["uid"] == S["uid"]]
    b = partition(sc[0])[0]
    assert hashlib.sha256(b.tobytes()).hexdigest() == h["bodies"][sc[0]]
    assert np.ptp(b, axis=0).tolist() == [0.8, 0.6]
    return g, b, sc


def knots(g, sc):
    q = sc[1]
    a, b, c = np.array(S["guide"])
    for x, y in [a, b, c]:
        assert g.a[y - 1 : y + 1, x - 1 : x + 1].sum() == 1
    assert g.a[972, 1086] and g.a[989, 1087] and g.a[988, 1092]
    d = c - b
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    strip = (b - a) @ n * g.r
    assert abs(strip - 0.8 * 5 / np.sqrt(26)) < 1e-12
    mid = (a + b) / 2.0

    def axis(x):
        return [x, mid[1] + (x - mid[0]) * d[1] / d[0], np.arctan2(d[1], d[0])]

    p = np.array(
        [[1111.5, 979, 0], axis(S["entry_x"]), axis(S["exit_x"])]
        + [[x, y, -np.deg2rad(deg)] for x, y, deg in S["pivot_xy_clockwise_degrees"]]
    )
    p[:, :2] = p[:, :2] * g.r + g.origin[:2]
    return np.vstack([q[0], p, q[-1]]), n, strip


def inspect(g, b, p, n):
    # Exact distance at finite samples gives a violation witness or an upper
    # bound only. The pass below requires complete independent verifiers.
    z = np.linspace(p[2], p[3], 257)
    results = []
    for clockwise in [None] + S["clockwise_degrees"]:
        for mm in S["sensitivity_mm"]:
            v = z.copy()
            v[:, :2] += mm * 0.001 * n
            if clockwise is not None:
                v[:, 2] = -np.deg2rad(clockwise)
            d = g.distances(b, v)
            j = int(d.argmin())
            results.append(
                dict(
                    deg=-np.rad2deg(v[0, 2]),
                    shift_mm=mm,
                    index=j,
                    upper_mm=d[j] * 1000,
                    violated=int(d[j] < 0.09),
                )
            )
    assert all(
        x["violated"] == 1
        for x in results
        if abs(x["shift_mm"]) == 3 and x["deg"] == results[0]["deg"]
    )
    write(dest / "sensitivity.csv", results)


def test():
    g, b, sc = source()
    p, n, w = knots(g, sc)
    inspect(g, b, p, n)
    t0 = sc[2]
    c, t = lift(p, t0)
    ok, entry = check(g, sc, c, t)
    assert ok and abs(p[-1, 2] - p[0, 2] + 2 * np.pi) < 1e-10
    x = io.BytesIO()
    np.savez_compressed(x, path=p, c=c, t=t)
    target = dest / "pass.npz"
    atomic(target, x.getvalue())
    rec = dict(
        uid=S["uid"],
        archive=target.name,
        sha=sha(target),
        coef_sha=hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest(),
        width=w,
        nominal_half_gap=(w - 0.6) / 2,
        required_s=sum(profile(p)[1]),
        **entry
    )
    write(dest / "pass.csv", [rec])
    print(rec, flush=True)
    replay()


def replay():
    g, b, sc = source()
    p, _, _ = knots(g, sc)
    (row,) = read(dest / "pass.csv")
    path = dest / row["archive"]
    assert row["uid"] == S["uid"] and sha(path) == row["sha"]
    with np.load(path, allow_pickle=False) as a:
        c = a["c"]
        t = a["t"]
        assert np.array_equal(p, a["path"])
    assert hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest() == row["coef_sha"]
    ok, info = check(g, sc, c, t)
    assert ok
    write(dest / "replay.csv", [dict(uid=row["uid"], coef_sha=row["coef_sha"], **info)])


if __name__ == "__main__":
    replay() if "replay" in sys.argv else test()
