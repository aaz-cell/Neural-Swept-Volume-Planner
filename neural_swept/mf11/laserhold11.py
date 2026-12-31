"""Additional independent endpoint cells, including two newly registered bodies.

No selection by initial collision, feasibility evidence, timing or a model.
Only aggregated evidence about the enrolled maps is intended.
"""

import os, json, sys, hashlib, pickle
from pathlib import Path
from collections import Counter
import numpy as np
import shapely as sh
from protocol import (
    OUT,
    write,
    dump,
    read,
    atomic,
    sha,
    partition,
    parallel,
    legacy,
    old,
    group,
)
from bonn11 import (
    container,
    grid_hash,
    poses,
    manifest,
    make_grid,
    uid,
    shapes,
    S,
    lock as original_lock,
)

ROOT = OUT / "laserhold"
CONF = Path(__file__).with_suffix(".json")
H = json.loads(CONF.read_text())


def register():
    shapes()
    for name, points in H["new"].items():
        body = np.array(points, float)
        poly = sh.Polygon(body)
        assert poly.is_valid and poly.exterior.is_ccw and poly.contains(sh.Point(0, 0))
        assert (poly.area < 0.99 * poly.convex_hull.area) == (name == "slot126")
        legacy.register(name, body)
        if not np.array_equal(partition(name)[0], body):
            raise ValueError("unexpected shape registration")


def identity():
    return {
        name: hashlib.sha256(partition(name)[0].tobytes()).hexdigest()
        for name in H["bodies"]
    }


def distinct(key, g):
    with container() as z:
        xy = poses(z, key, "val")[0][:, :2, -1]
        other = poses(z, key, "test")[0][:, :2, -1]
    occupied = set(map(tuple, g.index(other)))
    ij = g.index(xy)
    if (ij < 0).any() or (ij >= g.a.shape).any():
        raise ValueError("position outside file")
    ids = [
        k
        for k in np.unique(ij, axis=0, return_index=True)[1]
        if tuple(ij[k]) not in occupied
    ]
    values = ij[ids]
    i, j = np.triu_indices(len(ids), 1)
    delta = np.linalg.norm(values[i] - values[j], axis=1) * g.r
    lo, hi = S["distance_m"]
    pool = np.flatnonzero((delta >= lo) & (delta <= hi))
    rng = np.random.default_rng(H["seed"] + H["maps"].index(key))
    for number, k in enumerate(rng.choice(pool, size=H["pairs"], replace=False)):
        p, q = ids[i[k]], ids[j[k]]
        if rng.integers(2):
            p, q = q, p
        a, b = ij[p], ij[q]
        assert not ({tuple(a), tuple(b)} & occupied)
        src = dict(
            source_pose=int(p), goal_pose=int(q), unique_cells=len(ids), pool=len(pool)
        )
        yield (number, a, b, delta[k]), src


def path(key, name):
    return ROOT / (key + "_" + name + ".pkl")


def make(key):
    register()
    g = make_grid(key)
    tasks = list(distinct(key, g))
    for name in H["bodies"]:
        where = path(key, name)
        if where.exists():
            continue
        rows = []
        for t, side in tasks:
            m, sc = old.prep(g, t, name)
            m.update(
                **side,
                uid=uid(("laserhold", key, name, g.r), m),
                map=key,
                resolution=g.r,
                dataset="laserhold",
            )
            rows.append((m, sc))
        atomic(where, pickle.dumps(rows, protocol=5))
        print(key, name, Counter(m["front"] for m, _ in rows), flush=True)
    return key, grid_hash(g)


def pairs(key, g, name):
    rows = pickle.loads(path(key, name).read_bytes())
    choices = list(distinct(key, g))
    for (m, sc), ((number, a, b, d), src) in zip(rows, choices, strict=True):
        assert m["map"] == key and m["name"] == name and m["id"] == number
        assert (m["src"], m["dst"]) == (str(a), str(b)) and all(
            m[k] == v for k, v in src.items()
        )
        if (sc is not None) != (m["front"] == "repair"):
            raise ValueError("slice mismatch")
    return rows, choices


def frozen(prepare=False):
    register()
    prev = original_lock()
    if prev["tasks"] != H["first_manifest"]:
        raise ValueError("old data changed")
    f = ROOT / "tasks.csv"
    lock = ROOT / "lock.json"
    if prepare:
        grids = dict(
            parallel(make, H["maps"], min(3, int(os.environ.get("WORKERS", 2))))
        )
        if grids != prev["grids"]:
            raise ValueError("unexpected raster")
        a = []
        for key in H["maps"]:
            g = make_grid(key)
            for name in H["bodies"]:
                a.extend(manifest(m, sc) for m, sc in pairs(key, g, name)[0])
        assert (
            len(a)
            == H["pairs"] * len(H["maps"]) * len(H["bodies"])
            == len(group(a, "uid"))
        )
        assert all(
            set(r["name"] for r in batch) == set(H["bodies"])
            for batch in group(a, "map", "src", "dst").values()
        )
        staged = ROOT / f"preparation_{os.getpid()}.csv"
        write(staged, a)
        current = dict(
            tasks=sha(staged),
            protocol=sha(CONF),
            grids=grids,
            profiles=identity(),
            n=len(a),
            cases=Counter(r["front"] for r in a),
        )
        if lock.exists() and current != json.loads(lock.read_text()):
            raise ValueError("immutable protocol")
        staged.replace(f)
        dump(lock, current)
    state = json.loads(lock.read_text())
    if (
        state["tasks"] != sha(f)
        or state["protocol"] != sha(CONF)
        or state["profiles"] != identity()
        or state["grids"] != prev["grids"]
    ):
        raise ValueError("identity mismatch")
    return state


def stream(route=False):
    state = frozen()
    schedules = {r["uid"]: r for r in read(ROOT / "tasks.csv")}
    j = 0
    for key in H["maps"]:
        g = make_grid(key)
        if grid_hash(g) != state["grids"][key]:
            raise ValueError("grid changed")
        for name in H["bodies"]:
            rows, task = pairs(key, g, name)
            for m, sc in rows:
                assert {k: str(v) for k, v in manifest(m, sc).items()} == {
                    k: v for k, v in schedules.pop(m["uid"]).items() if v
                }
            if route:
                rows = [(m, t) for (m, _), (t, _) in zip(rows, task, strict=True)]
            yield j, g, rows
            j += 1
    assert not schedules


def run(op):
    state = frozen()
    if op == "window":
        from joint_trial11 import compare

        compare(
            "laserhold_window",
            "laserhold",
            {**H, "inputs": state},
            state["cases"]["repair"],
        )
    elif op == "route":
        from guard11 import solve, audit
        from traverse11 import paired11, audit_route
        from subcover_trial11 import report

        paired11.compare(
            "laserhold_route",
            "laserhold",
            True,
            H["routes"],
            H["route_cap"],
            H["seed"],
            solve,
            audit_route,
            stamp=dict(inputs=state, trial=H),
            population=state["n"] - state["cases"].get("endpoint", 0),
            source=lambda: stream(True),
        )
        report("laserhold_route", H["route_contrasts"])
        audit("laserhold_route")
    else:
        raise ValueError(op)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "freeze":
            print(frozen(True))
        elif op == "test":
            assert sum(len(rows) for j, g, rows in stream()) == frozen()["n"]
            print("disjoint endpoint cells and pinned profiles", frozen()["n"])
        else:
            run(op)
