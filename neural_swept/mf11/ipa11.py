"""Predeclared paired transfers on IPA room segmentation maps.

No IPA input is used for network training. Views of the same layout have
the same source and destination cells, body, and initial endpoint heading.
"""

from pathlib import Path
from collections import Counter
import sys, os, hashlib, io, json, tarfile, pickle
from PIL import Image
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt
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
    Grid,
)
from bonn11 import manifest, grid_hash, uid
from laserhold11 import register as previous

ROOT = OUT / "ipa"
CONF = Path(__file__).with_suffix(".json")
S = json.loads(CONF.read_text())
RAW = Path(os.getenv("MF11_IPA", str(OUT / "raw/ipa-986c1838.tar.gz")))


def register():
    previous()
    b = np.asarray(S["new"], float)
    geom = sh.Polygon(b)
    assert geom.is_valid and geom.exterior.is_ccw and geom.contains(sh.Point(0, 0))
    assert geom.area < 0.99 * geom.convex_hull.area
    legacy.register("arm141", b)
    if not np.array_equal(partition("arm141")[0], b):
        raise ValueError("unexpected shape registration")
    return {
        n: hashlib.sha256(partition(n)[0].tobytes()).hexdigest() for n in S["bodies"]
    }


def white(key, views=None):
    if sha(RAW) != S["sha256"]:
        raise ValueError("IPA sha256")
    result = {}
    prefix = (
        "ipa_coverage_planning-"
        + S["ref"]
        + "/ipa_room_segmentation/common/files/test_maps/"
    )
    with tarfile.open(RAW, "r:gz") as z:
        for name, suffix in (S["views"] if views is None else views).items():
            f = z.getmember(prefix + key + suffix + ".png")
            if not f.isfile() or not 0 < f.size < 10485760:
                raise ValueError(f.name)
            png = z.extractfile(f).read()
            with Image.open(io.BytesIO(png)) as image:
                rgba = np.asarray(image.convert("RGBA"))
                a = (rgba[:, :, :3].min(axis=-1) >= 250) & (rgba[:, :, 3] == 255)
                result[name] = np.ascontiguousarray(a[::-1])
    if len({a.shape for a in result.values()}) != 1:
        raise ValueError("unaligned raster size")
    return result


def grid(a):
    r = S["pitch"]
    g = Grid(~a, r, (0.0, 0.0, 0.0))
    edge = np.diff(np.pad(g.a.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    left, right = np.argwhere(edge == 1), np.argwhere(edge == -1)
    assert (
        np.array_equal(left[:, 0], right[:, 0])
        and np.sum(right[:, 1] - left[:, 1]) == g.a.sum()
    )
    g.ij = left
    g.tree = sh.STRtree(
        sh.box(left[:, 1] * r, left[:, 0] * r, right[:, 1] * r, (left[:, 0] + 1) * r)
    )
    g.wall = sh.box(0, 0, *g.size)
    g.front = np.ascontiguousarray(
        distance_transform_edt(a) * r < S["front_radius"], np.uint8
    )
    return g


def draw(key, both):
    common = both["plain"] & both["furnished"]
    cells = np.argwhere(common)
    rng = np.random.default_rng(S["seed"] + S["maps"].index(key))
    low, high = S["distance_m"]
    used = set()
    tasks = []
    for _ in range(100000):
        i, j = rng.integers(0, len(cells), size=2)
        if i in used or j in used:
            continue
        a, b = cells[[i, j]]
        d = np.linalg.norm(b - a) * S["pitch"]
        if low <= d <= high:
            tasks.append((len(tasks), a, b, d))
            used.update((i, j))
            if len(tasks) == S["pairs"]:
                return tasks
    raise ValueError("insufficient endpoint pairs")


def path(key, view, name):
    return ROOT / (key + "_" + view + "_" + name + ".pkl")


def make(key):
    register()
    both = white(key)
    tasks = draw(key, both)
    meta = []
    for view, a in both.items():
        g = grid(a)
        folder = key + "_" + view
        cluster = S["clusters"].get(key, key)
        dataset = "ipa_office" if key in S["primary"] else "ipa_other"
        meta.append(
            dict(
                layout=key,
                view=view,
                dataset=dataset,
                map=cluster,
                width=a.shape[1],
                height=len(a),
                grid=grid_hash(g),
                free=int(a.sum()),
                runs=len(g.ij),
                added=int((both["plain"] & ~a).sum()),
                removed=int((~both["plain"] & a).sum()),
            )
        )
        for name in S["bodies"]:
            target = path(key, view, name)
            if target.exists():
                continue
            rows = []
            for t in tasks:
                m, sc = old.prep(g, t, name)
                m.update(
                    layout=key,
                    view=view,
                    uid=uid(("ipa", folder, name, g.r), m),
                    dataset=dataset,
                    map=cluster,
                    resolution=g.r,
                )
                rows.append((m, sc))
            atomic(target, pickle.dumps(rows, protocol=5))
            print(key, view, name, Counter(m["front"] for m, _ in rows), flush=True)
    return meta


def frozen(build=False):
    shapes = register()
    file = ROOT / "lock.json"
    goal = ROOT / "tasks.csv"
    if build:
        segments = parallel(make, S["maps"], min(6, int(os.getenv("WORKERS", "3"))))
        meta = [v for batch in segments for v in batch]
        write(ROOT / "grids.csv", meta)
        records = []
        for key in S["maps"]:
            for view in S["views"]:
                for name in S["bodies"]:
                    records.extend(
                        manifest(m, sc)
                        for m, sc in pickle.loads(path(key, view, name).read_bytes())
                    )
        assert (
            len(records)
            == len(S["maps"]) * len(S["views"]) * len(S["bodies"]) * S["pairs"]
            == len(group(records, "uid"))
        )
        for key, rows in group(records, "layout", "id").items():
            assert (
                len(group(rows, "src", "dst")) == 1
                and len(group(rows, "name", "view")) == len(rows) == 6
            )
        tmp = ROOT / ("prepare_" + str(os.getpid()) + ".csv")
        write(tmp, records)
        state = dict(
            n=len(records),
            archive=sha(RAW),
            profiles=shapes,
            protocol=sha(CONF),
            tasks=sha(tmp),
            grids=sha(ROOT / "grids.csv"),
            cases=Counter(r["front"] for r in records),
        )
        if file.exists() and json.loads(file.read_text()) != state:
            raise ValueError("inconsistent lock")
        tmp.replace(goal)
        dump(file, state)
    s = json.loads(file.read_text())
    if (
        s["archive"] != S["sha256"]
        or s["profiles"] != shapes
        or s["protocol"] != sha(CONF)
        or s["tasks"] != sha(goal)
        or s["grids"] != sha(ROOT / "grids.csv")
    ):
        raise ValueError("corrupt identity")
    return s


def stream(route=False):
    frozen()
    grids = {(r["layout"], r["view"]): r["grid"] for r in read(ROOT / "grids.csv")}
    expected = {r["uid"]: r for r in read(ROOT / "tasks.csv")}
    j = 0
    for key in S["maps"]:
        both = white(key)
        tasks = draw(key, both)
        for view, a in both.items():
            g = grid(a)
            assert grid_hash(g) == grids.pop((key, view))
            for name in S["bodies"]:
                rows = pickle.loads(path(key, view, name).read_bytes())
                for (m, sc), t in zip(rows, tasks, strict=True):
                    assert (m["layout"], m["view"], m["name"], m["id"]) == (
                        key,
                        view,
                        name,
                        t[0],
                    )
                    assert (m["src"], m["dst"]) == (str(t[1]), str(t[2]))
                    assert (sc is not None) == (m["front"] == "repair")
                    assert {k: str(v) for k, v in manifest(m, sc).items()} == {
                        k: v for k, v in expected.pop(m["uid"]).items() if v
                    }
                if route:
                    rows = [(m, t) for (m, _), t in zip(rows, tasks, strict=True)]
                yield j, g, rows
                j += 1
    assert not grids and not expected


def tests():
    check_geometry(frozen(), stream(True), S["seed"], ROOT)


def check_geometry(state, source, seed, folder):
    n = 0
    profile = []
    gen = np.random.default_rng(seed)
    for j, g, rows in source:
        n += len(rows)
        label = rows[0][0]
        ij = np.vstack([t[1:3] for m, t in rows])
        assert len(np.unique(ij, axis=0)) == len(ij) and not g.a[tuple(ij.T)].any()
        xy = (ij[:, ::-1] + 0.5) * g.r
        np.testing.assert_allclose(g.world(ij), xy, rtol=0, atol=1.0e-12)
        assert np.array_equal(g.index(xy), ij)
        # Geometry check: isolated cells versus exact horizontal runs at rotated poses.
        b = partition(label["name"])[0]
        diffs = []
        for i in range(len(ij)):
            lo = np.maximum(ij[i] - 26, 0)
            hi = np.minimum(ij[i] + 27, g.a.shape)
            k = np.argwhere(g.a[lo[0] : hi[0], lo[1] : hi[1]]) + lo
            if not len(k):
                continue
            p = k[:, ::-1] * g.r
            boxes = sh.box(p[:, 0], p[:, 1], p[:, 0] + g.r, p[:, 1] + g.r)
            yaw = gen.uniform(-np.pi, np.pi)
            c, s = np.cos(yaw), np.sin(yaw)
            shape = sh.Polygon(xy[i] + b @ np.array([[c, s], [-s, c]]))
            boundary = shape.distance(g.wall.boundary)
            d = min(float(sh.distance(shape, boxes).min()), boundary)
            if d > 0.38:
                continue
            actual = g.distances(b, np.array([[*xy[i], yaw]]))[0]
            diffs.append(abs(d - actual))
            if len(diffs) >= 10:
                break
        assert diffs and max(diffs) < 1.0e-8
        profile.append(
            dict(
                layout=label["layout"],
                view=label["view"],
                name=label["name"],
                cases=len(diffs),
                worst=max(diffs),
            )
        )
    assert n == state["n"]
    write(folder / "geometry_tests.csv", profile)
    print(
        "matched raw endpoints",
        n,
        "cases",
        sum(r["cases"] for r in profile),
        "worst",
        max(r["worst"] for r in profile),
    )


def run(mode):
    state = frozen()
    if mode == "window":
        from joint_trial11 import compare

        compare("ipa_window", "ipa", {**S, "inputs": state}, state["cases"]["repair"])
    elif mode == "route":
        from guard11 import solve, audit
        from activegraph11 import attempt
        from traverse11 import paired11, audit_route
        from subcover_trial11 import report

        def arm(g, task, name, kind, cap):
            fn = solve if kind in ("compact_pages", "compact_diagonal") else attempt
            return fn(g, task, name, kind, cap)

        paired11.compare(
            "ipa_route",
            "ipa",
            True,
            S["routes"],
            S["route_cap"],
            S["seed"],
            arm,
            audit_route,
            stamp=dict(inputs=state, trial=S),
            population=state["n"] - state["cases"].get("endpoint", 0),
            source=lambda: stream(True),
        )
        report("ipa_route", S["route_contrasts"])
        audit("ipa_route")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        if cmd == "freeze":
            print(frozen(True))
        elif cmd == "test":
            tests()
        else:
            run(cmd)
