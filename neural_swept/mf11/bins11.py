"""Paired transfer on extra IPA trash-bin layers with unseen endpoint cells.

These are new views and queries of known layouts. Keep both views and all
front-end outcomes. Do not use the holdout to tune any optimizer.
"""

from collections import Counter
from pathlib import Path
import hashlib, json, os, pickle, sys
import numpy as np
import shapely as sh
import ipa11 as ipa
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
from bonn11 import manifest, grid_hash, uid

ROOT = OUT / "bins"
SPEC = Path(__file__).with_suffix(".json")
S = json.loads(SPEC.read_text())
TAG = "bins_window"
LAYOUTS = ipa.S["maps"]


def register():
    oldstate = ipa.frozen()
    if oldstate["tasks"] != S["prior"]:
        raise ValueError("different source floor layouts")
    vertices = np.array(S["new"], dtype=float)
    b = sh.Polygon(vertices)
    assert b.is_valid and b.exterior.is_ccw and b.contains(sh.Point(0.0, 0.0))
    assert 0.5 * b.convex_hull.area < b.area < 0.96 * b.convex_hull.area
    legacy.register("lip183", vertices)
    assert np.array_equal(partition("lip183")[0], vertices)
    return {
        name: hashlib.sha256(partition(name)[0].tobytes()).hexdigest()
        for name in S["bodies"]
    }


def draw(key):
    source = ipa.white(key)
    earlier = {tuple(cell) for t in ipa.draw(key, source) for cell in t[1:3]}
    layers = ipa.white(key, S["variants"])
    assert np.array_equal(layers["plain"], source["plain"])
    common = layers["plain"] & layers["bins"]
    for a, b in earlier:
        common[a, b] = False
    cells = np.argwhere(common)
    rng = np.random.default_rng(S["seed"] + LAYOUTS.index(key))
    low, high = S["distance_m"]
    used = set()
    tasks = []
    for _ in range(100000):
        i, j = rng.integers(len(cells), size=2)
        if i in used or j in used:
            continue
        a, b = cells[[i, j]]
        d = np.linalg.norm(a - b) * ipa.S["pitch"]
        if low <= d <= high:
            tasks.append((len(tasks), a, b, d))
            used.update((i, j))
            if len(tasks) == S["pairs"]:
                assert not any(tuple(cell) in earlier for t in tasks for cell in t[1:3])
                return layers, tasks
    raise ValueError(key)


def path(layout, view, name):
    return ROOT / (layout + "_" + view + "_" + name + ".pkl")


def prepare(layout):
    register()
    layers, tasks = draw(layout)
    grids = []
    for view, a in layers.items():
        grid = ipa.grid(a)
        cluster = ipa.S["clusters"].get(layout, layout)
        grids.append(
            dict(
                layout=layout,
                view=view,
                map=cluster,
                grid=grid_hash(grid),
                occupied=int((~a).sum()),
                added=int((layers["plain"] & ~a).sum()),
                removed=int((~layers["plain"] & a).sum()),
            )
        )
        for name in S["bodies"]:
            dest = path(layout, view, name)
            if dest.exists():
                continue
            data = []
            for t in tasks:
                r, sc = old.prep(grid, t, name)
                domain = "ipa_office" if layout in ipa.S["primary"] else "ipa_other"
                r.update(
                    layout=layout,
                    view=view,
                    uid=uid(("bins", layout + "_" + view, name, grid.r), r),
                    map=cluster,
                    dataset=domain,
                    resolution=grid.r,
                )
                data.append((r, sc))
            atomic(dest, pickle.dumps(data, protocol=5))
    return grids


def frozen(build=False):
    names = register()
    lock = ROOT / "lock.json"
    grids = ROOT / "grids.csv"
    inputs = ROOT / "tasks.csv"
    design = dict(
        prior=S["prior"], design=sha(SPEC), archive=ipa.S["sha256"], profiles=names
    )
    if build:
        groups = parallel(prepare, LAYOUTS, min(6, int(os.environ.get("WORKERS", 3))))
        rows = []
        for layout in LAYOUTS:
            for view in S["fields"]:
                for name in S["bodies"]:
                    rows.extend(
                        manifest(m, sc)
                        for m, sc in pickle.loads(path(layout, view, name).read_bytes())
                    )
        assert len(rows) == len(group(rows, "uid")) == len(LAYOUTS) * S["pairs"] * 4
        for r in group(rows, "layout", "id").values():
            assert (
                len(r) == 4
                and len(group(r, "src", "dst")) == 1
                and len(group(r, "name", "view")) == 4
            )
        temp = ROOT / "building"
        write(temp / "grids.csv", [r for part in groups for r in part])
        write(temp / "tasks.csv", rows)
        state = dict(
            design,
            n=len(rows),
            cases=Counter(r["front"] for r in rows),
            grids=sha(temp / "grids.csv"),
            tasks=sha(temp / "tasks.csv"),
        )
        if lock.exists() and json.loads(lock.read_text()) != state:
            raise ValueError("different cohort")
        for p in (inputs, grids):
            (temp / p.name).replace(p)
        dump(lock, state)
    record = json.loads(lock.read_text())
    if (
        any(record[k] != v for k, v in design.items())
        or sha(inputs) != record["tasks"]
        or sha(grids) != record["grids"]
    ):
        raise ValueError("corrupted bins manifest")
    return record


def stream(route=False):
    frozen()
    masks = {(r["layout"], r["view"]): r["grid"] for r in read(ROOT / "grids.csv")}
    check = {m["uid"]: m for m in read(ROOT / "tasks.csv")}
    i = 0
    for layout in LAYOUTS:
        layers, tasks = draw(layout)
        for view in S["fields"]:
            g = ipa.grid(layers[view])
            assert grid_hash(g) == masks.pop((layout, view))
            for name in S["bodies"]:
                data = pickle.loads(path(layout, view, name).read_bytes())
                for t, (m, sc) in zip(tasks, data, strict=True):
                    assert (layout, view, name, t[0]) == (
                        m["layout"],
                        m["view"],
                        m["name"],
                        m["id"],
                    )
                    assert (str(t[1]), str(t[2])) == (m["src"], m["dst"])
                    assert (m["front"] == "repair") == (sc is not None)
                    assert {k: str(v) for k, v in manifest(m, sc).items()} == {
                        k: v for k, v in check.pop(m["uid"]).items() if v
                    }
                yield i, g, (
                    [(m, t) for (m, _), t in zip(data, tasks, strict=True)]
                    if route
                    else data
                )
                i += 1
    assert not masks and not check


def run():
    from joint_trial11 import compare, attempt
    from subset_screen11 import run_one

    state = frozen()

    def repair(g, sc, name, arm, cap):
        handler = (
            run_one if arm in ("crop_joint", "pin_joint", "defer_joint") else attempt
        )
        return handler(g, sc, name, arm, cap)

    compare(TAG, "bins", {**S, "inputs": state}, state["cases"]["repair"], run=repair)


if __name__ == "__main__":
    for method in sys.argv[1:]:
        if method == "freeze":
            print(frozen(True), flush=True)
        elif method == "test":
            ipa.check_geometry(frozen(), stream(True), S["seed"], ROOT)
        elif method == "run":
            run()
        else:
            raise ValueError(method)
