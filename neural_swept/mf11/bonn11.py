"""Independent, custom path tasks on IR-MCL laser scan map products.

No dataset split in this file is used for training or selecting a learned
parameter. 'train.json' is read for a units / axes consistency check only.
"""

import os, sys, hashlib, io, json, pickle
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt
from protocol import OUT, Grid, atomic, sha, dump, read, write, old, parallel, partition
from confirm11 import shapes, uid

S = json.loads(Path(__file__).with_suffix(".json").read_text())
ROOT = OUT / "bonn"
RAW = Path(os.getenv("MF11_BONN", str(OUT / "raw/2dslam.zip")))


def container():
    if not RAW.exists() or sha(RAW) != S["sha256"]:
        raise ValueError(f"Supply MF11_BONN={RAW}, expected {S['sha256']}")
    return ZipFile(RAW)


def probability(z, key):
    n = S["maps"][key]
    a = np.load(io.BytesIO(z.read(key + "/occmap.npy")), allow_pickle=False)
    if a.shape != (n, n) or not ((a >= 0) & (a <= 1)).all():
        raise ValueError(key)
    return a


def poses(z, key, split, skip=1):
    data = json.loads(z.read(key + "/" + split + ".json"))
    scans = data["scans"][::skip]
    mat = np.array([x["transform_matrix"] for x in scans])
    if not np.allclose(mat[:, :2, -1], np.array([x["odom"][:2] for x in scans])):
        raise ValueError("mixed pose conventions")
    if not np.allclose(mat[:, 2], [0, 0, 1]) or not np.allclose(
        np.linalg.det(mat), 1.0
    ):
        raise ValueError("invalid pose")
    return mat, data, scans


def check_frame(z, key):
    """Higher P at laser hits than midrays. Vary axes/sign and pitch.
    Out-of-array hypothetical observations receive unknown probability.
    """
    a = probability(z, key)
    m, d, scans = poses(z, key, "train", 5)
    rr = np.array([x["range_readings"] for x in scans])
    t = np.arange(rr.shape[1]) * d["angle_res"] + d["angle_min"]
    dirs = np.c_[np.cos(t), np.sin(t)]
    offsets = np.einsum("ijk,lk->ilj", m[:, :2, :2], dirs) * rr[:, :, None]
    mask = (rr > 0.5) & (rr < 8.0)
    start = m[:, :2, -1]
    end = (start[:, None, :] + offsets)[mask]
    mid = (start[:, None, :] + offsets * 0.5)[mask]
    stats = []
    for resolution in [0.025, 0.05, 0.10]:
        for sx in [-1, 1]:
            for sy in [-1, 1]:
                for yfirst in [False, True]:

                    def sample(xy):
                        cells = np.floor(
                            xy * [sx, sy] / resolution + len(a) / 2
                        ).astype(np.int64)
                        use = np.all((cells >= 0) & (cells < len(a)), axis=1)
                        ans = np.full(len(xy), 0.5)
                        idx = cells[use]
                        ans[use] = a[tuple((idx[:, ::-1] if yfirst else idx).T)]
                        return ans

                    e = sample(end)
                    h = sample(mid)
                    stats.append(
                        dict(
                            map=key,
                            rays=len(end),
                            poses=len(start),
                            pitch=resolution,
                            first="y" if yfirst else "x",
                            sx=sx,
                            sy=sy,
                            delta=float(e.mean() - h.mean()),
                            hit=float(e.mean()),
                            middle=float(h.mean()),
                            mid_free=float((h < S["free_threshold"]).mean()),
                            origins_free=float(
                                (sample(start) < S["free_threshold"]).mean()
                            ),
                        )
                    )
    best = max(stats, key=lambda x: x["delta"])
    if (best["pitch"], best["first"], best["sx"], best["sy"]) != (
        S["pitch"],
        "x",
        1,
        1,
    ) or best["mid_free"] < 0.90:
        raise ValueError("data units unconfirmed")
    print("frame", best, flush=True)
    return stats


def make_grid(key):
    with container() as z:
        xy = probability(z, key)
    n = len(xy)
    r = S["pitch"]
    origin = (-n * r / 2, -n * r / 2, 0.0)
    g = Grid(np.ascontiguousarray(xy.T >= S["free_threshold"]), r, origin)
    # As in slam11.real_map(), index exact maximal horizontal occupied runs.
    change = np.diff(np.pad(g.a.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    a = np.argwhere(change == 1)
    b = np.argwhere(change == -1)
    if not np.array_equal(a[:, 0], b[:, 0]) or np.sum(b[:, 1] - a[:, 1]) != g.a.sum():
        raise ValueError("lossy cover")
    g.ij = a
    g.tree = sh.STRtree(
        sh.box(a[:, 1] * r, a[:, 0] * r, b[:, 1] * r, (a[:, 0] + 1) * r)
    )
    g.wall = sh.box(0, 0, *g.size)
    g.front = np.ascontiguousarray(
        distance_transform_edt(~g.a) * r < S["front_radius"], np.uint8
    )
    return g


def tasks(key, g):
    with container() as z:
        p = poses(z, key, "test")[0][:, :2, -1]
    ij = g.index(p)
    if (ij < 0).any() or (ij >= g.a.shape).any():
        raise ValueError("pose outside image")
    ids = np.unique(ij, axis=0, return_index=True)[1]
    u, v = np.triu_indices(len(ids), 1)
    delta = np.linalg.norm(ij[ids[u]] - ij[ids[v]], axis=1) * g.r
    lo, hi = S["distance_m"]
    rng = np.random.default_rng(S["seed"] + list(S["maps"]).index(key))
    keep = rng.choice(
        np.flatnonzero((delta >= lo) & (delta <= hi)), size=S["pairs"], replace=False
    )
    for i, k in enumerate(keep):
        aa, bb = ids[[u[k], v[k]]]
        if rng.integers(2):
            aa, bb = bb, aa
        a, b = ij[[aa, bb]]
        err = np.linalg.norm(g.world([a, b]) - p[[aa, bb]], axis=1)
        assert np.max(err) <= g.r / np.sqrt(2) + 1.0e-10
        side = dict(
            source_pose=int(aa), goal_pose=int(bb), move_start=err[0], move_goal=err[1]
        )
        yield (i, a, b, delta[k]), side


def grid_hash(g):
    return hashlib.sha256(
        g.a.tobytes()
        + np.array([*g.a.shape, g.r, *g.origin, g.discs], dtype="<f8").tobytes()
    ).hexdigest()


def check(g, key):
    """Test closed run coverage against unrelated literal cell polygons."""
    shapes()
    with container() as z:
        a = probability(z, key)
        mat = poses(z, key, "test")[0]
        x = mat[:, :2, -1]
        indices = g.index(x)
        native = np.floor(x / g.r + len(a) / 2).astype(int)
        # Pixel ties are represented explicitly. Re-indexing a cell centre
        # must give the same cell independent of metric rounding.
        assert np.abs(native - indices[:, ::-1]).max() <= 1
        assert np.array_equal(g.index(g.world(indices)), indices)
        assert np.all(g.a[a.T == 0.5])
    samples = []
    rng = np.random.default_rng(S["seed"])
    selected = rng.integers(0, len(x), size=60)
    for j in selected:
        i = indices[j]
        w = 22
        start = np.maximum(0, i - w)
        stop = np.minimum(g.a.shape, i + w + 1)
        cells = (
            np.argwhere(g.a[tuple(slice(u, v) for u, v in zip(start, stop))]) + start
        )
        if not len(cells):
            continue
        q = cells[:, ::-1] * g.r
        squares = sh.box(q[:, 0], q[:, 1], q[:, 0] + g.r, q[:, 1] + g.r)
        name = S["footprints"][j % 3]
        body = partition(name)[0]
        loc = g.local(x[j])
        yaw = float(rng.uniform(-np.pi, np.pi))
        points = loc + body @ np.array(
            [[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]
        )
        d = sh.distance(sh.Polygon(points), squares).min()
        if d > 0.42:
            continue
        flow = g.distances(body, np.array([[*x[j], yaw]]))[0]
        assert abs(d - flow) < 1.0e-9
        samples.append(abs(d - flow))
    if not samples:
        raise ValueError("no close wall tested")
    return dict(
        map=key,
        resolution=g.r,
        width=len(g.a),
        occupied=int(g.a.sum()),
        unknown=int((a == 0.5).sum()),
        runs=len(g.ij),
        pixel_ties=int(np.any(native != indices[:, ::-1], axis=1).sum()),
        tests=len(samples),
        worst=max(samples),
        grid_sha=grid_hash(g),
    )


def file(key, name):
    return ROOT / f"windows_{key}_{name}.pkl"


def prepare(key):
    shapes()
    g = make_grid(key)
    pairs = list(tasks(key, g))
    for name in S["footprints"]:
        out = file(key, name)
        if out.exists():
            continue
        rows = []
        for t, source in pairs:
            m, sc = old.prep(g, t, name)
            m.update(
                **source,
                uid=uid(("bonn", key, name, g.r), m),
                dataset="bonn",
                map=key,
                resolution=g.r,
            )
            rows.append((m, sc))
        atomic(out, pickle.dumps(rows, protocol=5))
        print(key, name, Counter(m["front"] for m, s in rows), flush=True)
    return check(g, key)


def data(key, g, name):
    taps = pickle.loads(file(key, name).read_bytes())
    pairs = list(tasks(key, g))
    if len(taps) != len(pairs):
        raise ValueError("incomplete rows")
    for (m, sc), ((i, a, b, d), source) in zip(taps, pairs):
        if (
            m["name"] != name
            or m["map"] != key
            or m["id"] != i
            or m["src"] != str(a)
            or m["dst"] != str(b)
            or any(m[k] != v for k, v in source.items())
        ):
            raise ValueError("changed task")
        if (m["front"] == "repair") != (sc is not None):
            raise ValueError("wrong slice")
    return taps, pairs


def manifest(m, sc):
    v = {k: w for k, w in m.items() if k != "front_ms"}
    if sc is not None:
        v["sha256"] = hashlib.sha256(
            sc[1].tobytes() + sc[2].tobytes() + sc[3].tobytes()
        ).hexdigest()
    return v


def freeze():
    shapes()
    with container() as z:
        write(
            ROOT / "frames.csv", [v for key in S["maps"] for v in check_frame(z, key)]
        )
    meta = parallel(prepare, list(S["maps"]), min(3, int(os.environ.get("WORKERS", 3))))
    write(ROOT / "grids.csv", meta)
    primary = []
    for key in S["maps"]:
        g = make_grid(key)
        for name in S["footprints"]:
            item, _ = data(key, g, name)
            primary.extend(manifest(m, sc) for m, sc in item)
    n = S["pairs"] * len(S["maps"]) * len(S["footprints"])
    if len(primary) != len({r["uid"] for r in primary}) or len(primary) != n:
        raise ValueError("counterbalance broken")
    output = ROOT / "tasks.csv"
    # Compute the CSV digest off to the side before committing the manifest.
    candidate = ROOT / f"candidate_{os.getpid()}.csv"
    write(candidate, primary)
    info = dict(
        n=n,
        cases=Counter(r["front"] for r in primary),
        source=sha(RAW),
        design=sha(Path(__file__).with_suffix(".json")),
        tasks=sha(candidate),
        grids={v["map"]: v["grid_sha"] for v in meta},
        bodies={
            s: hashlib.sha256(partition(s)[0].tobytes()).hexdigest()
            for s in S["footprints"]
        },
    )
    path = ROOT / "lock.json"
    if path.exists() and json.loads(path.read_text()) != info:
        raise ValueError("manifest conflict")
    candidate.replace(output)
    dump(path, info)
    print(info, flush=True)


def lock():
    state = json.loads((ROOT / "lock.json").read_text())
    if (
        state["design"] != sha(Path(__file__).with_suffix(".json"))
        or state["tasks"] != sha(ROOT / "tasks.csv")
        or state["source"] != sha(RAW)
    ):
        raise ValueError("identity mismatch")
    return state


def stream(route=False):
    shapes()
    state = lock()
    references = {row["uid"]: row for row in read(ROOT / "tasks.csv")}
    i = 0
    for key in S["maps"]:
        g = make_grid(key)
        if state["grids"][key] != grid_hash(g):
            raise ValueError("altered occupancy")
        for name in S["footprints"]:
            if (
                state["bodies"][name]
                != hashlib.sha256(partition(name)[0].tobytes()).hexdigest()
            ):
                raise ValueError("altered polygon")
            cases, pairs = data(key, g, name)
            for m, sc in cases:
                r = manifest(m, sc)
                if {k: str(v) for k, v in r.items()} != {
                    k: v for k, v in references.pop(m["uid"]).items() if v
                }:
                    raise ValueError("altered input")
            if route:
                cases = [(m, t) for (m, _), (t, _) in zip(cases, pairs)]
            yield i, g, cases
            i += 1
    if references:
        raise ValueError("missing row")


def run(mode):
    state = lock()
    n = state["n"] - state["cases"].get("endpoint", 0)
    if mode == "window":
        from factor11 import attempt as directed
        from joint_trial11 import attempt, compare

        def timed(g, sc, name, k, cap):
            return (directed if k == "directional_joint" else attempt)(
                g, sc, name, k, cap
            )

        compare(
            "bonn_window",
            "bonn",
            {**S, "inputs": state},
            state["cases"]["repair"],
            run=timed,
        )
    elif mode == "route":
        import traverse11, paired11
        from subcover_trial11 import report

        paired11.compare(
            "bonn_route",
            "bonn",
            True,
            S["routes"],
            S["route_cap"],
            S["seed"],
            traverse11.measure,
            traverse11.audit_route,
            stamp=dict(design=S, inputs=state),
            population=n,
            source=lambda: stream(True),
        )
        report("bonn_route", S["route_contrasts"])
    else:
        raise ValueError("unknown benchmark")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "freeze":
            freeze()
        elif task == "test":
            print("manifest replay", sum(len(x) for idx, g, x in stream()))
        else:
            run(task)
