"""Additional frozen single-agent split from Moving AI's even scenarios.

This file does not invoke an optimizer until the inputs have been committed to
a content-addressed protocol. The file download never executes archive code.
"""

import os
from pathlib import Path
import hashlib, json, sys, zipfile
from urllib.request import urlopen, Request
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt
from protocol import (
    OUT,
    raw,
    old,
    legacy,
    partition,
    Grid,
    read,
    write,
    group,
    atomic,
    dump,
    sha,
    parallel,
)
from trial11 import startup, scene_hash
import paired11, oneclock11, wave11, integer11
from stats11 import summaries, contrasts, load as results

source = Path(os.getenv("MF11_MAPS2", OUT / "raw" / "maps2"))
config = Path(__file__).with_suffix(".json")
spec = json.loads(config.read_text())
root = OUT / "maps2"


def fetch():
    for n, digest in spec["archives"].items():
        p = source / n
        if not p.is_file():
            req = Request(
                spec["source"] + n, headers={"User-Agent": "MF11-static-map-research"}
            )
            with urlopen(req, timeout=90) as sock:
                data = sock.read(16 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(
                    "Unexpected upstream version. Use the original pinned archive."
                )
            atomic(p, data)
        if sha(p) != digest:
            raise ValueError("Bad input archive: " + n)
        with zipfile.ZipFile(p) as f:
            assert len(f.namelist()) == len(set(f.namelist()))
            assert sum(s.file_size for s in f.infolist()) < 64 * 1024 * 1024
            assert not f.testzip()


def bitmap(z, path):
    head = z.read(path).splitlines()
    assert head[0].strip() == b"type octile" and head[3].strip() == b"map"
    a = np.asarray([list(r) for r in head[4:] if r], np.uint8)
    assert a.shape == tuple(int(r.split()[1]) for r in head[1:3])
    return np.ascontiguousarray(~np.isin(a[::-1], [46, 71, 83]))


def fingerprint(a):
    return hashlib.sha256(
        np.asarray(a.shape, dtype="<i8").tobytes() + a.tobytes()
    ).hexdigest()


def canonical(a):
    return min(
        fingerprint(b) for i in range(4) for b in (np.rot90(a, i), np.rot90(a, i)[::-1])
    )


def inventory():
    past = {}
    for d in ("maze", "random", "street", "room"):
        with zipfile.ZipFile(raw / (d + "-map.zip")) as f:
            for n in f.namelist():
                if n.endswith(".map"):
                    past[canonical(bitmap(f, n))] = n
    assert len(past) == 260
    rows = []
    with zipfile.ZipFile(source / "mapf-map.zip") as z:
        for n in sorted(z.namelist()):
            assert n.endswith(".map") and Path(n).name == n
            a = bitmap(z, n)
            sig = canonical(a)
            explicit = next(
                (
                    k
                    for k in ("warehouse", "random", "maze", "room", "empty")
                    if n.startswith(k + "-")
                ),
                None,
            )
            category = explicit or ("city" if sig in past else "irregular")
            rows.append(
                dict(
                    file=n,
                    family=category,
                    rows=len(a),
                    cols=a.shape[1],
                    raw_sha=hashlib.sha256(z.read(n)).hexdigest(),
                    bitmap=fingerprint(a),
                    canonical=sig,
                    repeated=past.get(sig, ""),
                )
            )
    assert len(rows) == spec["files"] == len({v["canonical"] for v in rows})
    assert sum(not r["repeated"] for r in rows) == spec["new_files"]
    return rows


def shapes():
    key = spec["names"][-1]
    poly = np.array(spec[key], float)
    p = sh.Polygon(poly)
    assert p.is_valid and p.exterior.is_ccw and p.area < p.convex_hull.area
    legacy.register(key, poly)
    assert np.array_equal(partition(key)[0], poly)
    return {
        n: hashlib.sha256(partition(n)[0].tobytes()).hexdigest() for n in spec["names"]
    }


def read_grid(file):
    with zipfile.ZipFile(source / "mapf-map.zip") as z:
        a = bitmap(z, file)
    scenario = "scen-even/" + file[:-4] + "-even-1.scen"
    with zipfile.ZipFile(source / "mapf-scen-even.zip") as z:
        txt = z.read(scenario).decode().splitlines()
    assert txt[0].strip() == "version 1"
    rows = [s.split() for s in txt[1:] if s.strip()]
    assert len(rows) >= spec["rows_per_map"]
    g = Grid(a, spec["metres_per_cell"]).setup()
    g.front = np.ascontiguousarray(distance_transform_edt(~a) * g.r < 0.21, np.uint8)
    chosen = []
    for i in np.linspace(0, len(rows) - 1, spec["rows_per_map"], dtype=int):
        v = rows[i]
        assert len(v) == 9 and v[1] == file and (int(v[3]), int(v[2])) == a.shape
        x, y, end_x, end_y = map(int, v[4:8])
        u = [len(a) - 1 - y, x]
        w = [len(a) - 1 - end_y, end_x]
        for ij in (u, w):
            assert 0 <= ij[0] < len(a) and 0 <= ij[1] < a.shape[1] and not a[tuple(ij)]
        assert np.array_equal(g.index(g.world(np.array([u, w]))), [u, w])
        chosen.append((int(i), u, w, float(v[8])))
    return g, chosen


def group_id(row):
    return row["family"]


def build(rec):
    shapes()
    file = rec["file"]
    target = root / "cache" / (file + ".npz")
    log = root / "cache" / (file + ".csv")
    if target.is_file() and log.is_file():
        with np.load(target, allow_pickle=False) as z:
            assert str(z["config"]) == sha(config) and str(z["bitmap"]) == rec["bitmap"]
        return read(log)
    g, tasks = read_grid(file)
    assert fingerprint(g.a) == rec["bitmap"]
    data = dict(config=sha(config), bitmap=rec["bitmap"])
    meta = []
    for k, name in enumerate(spec["names"]):
        for j, t in enumerate(tasks):
            r, s = old.prep(g, t, name)
            r.pop("front_ms", None)
            # A distinct identifier per body within the map. The scenario row
            # and the physical source/target coordinates are also preserved.
            idx = j + k * len(tasks)
            r.update(
                id=idx,
                scenario_row=t[0],
                map=file,
                dataset=group_id(rec),
                name=name,
                uid=f"maps2.{file}.{t[0]}.{name}",
                repeated=rec["repeated"],
            )
            assert (r["front"] == "repair") == (s is not None)
            if s is not None:
                r["scene_sha"] = scene_hash(s)
                for field, a in zip("qtp", s[1:], strict=True):
                    data[f"{idx}_{field}"] = a
            meta.append(r)
    import io

    blob = io.BytesIO()
    np.savez_compressed(blob, **data)
    atomic(target, blob.getvalue())
    write(log, meta)
    return read(log)


def settings():
    return dict(
        archives={n: sha(source / n) for n in spec["archives"]},
        config=sha(config),
        tasks=sha(root / "tasks.csv"),
        maps=sha(root / "maps.csv"),
        footprints=shapes(),
        cache={p.name: sha(p) for p in sorted((root / "cache").glob("*.npz"))},
    )


def freeze():
    fetch()
    rows = inventory()
    data = [v for batch in parallel(build, rows) for v in batch]
    assert (
        len(data)
        == len({v["uid"] for v in data})
        == spec["files"] * len(spec["names"]) * spec["rows_per_map"]
    )
    if not (root / "lock.json").exists():
        write(root / "maps.csv", rows)
        write(root / "tasks.csv", data)
        dump(root / "lock.json", settings())
    assert settings() == json.loads((root / "lock.json").read_text())
    from collections import Counter

    print(
        "task hash",
        sha(root / "tasks.csv"),
        "coverage",
        Counter((bool(r["repeated"]), r["front"]) for r in data),
    )


def stream(route=False):
    assert settings() == json.loads((root / "lock.json").read_text())
    index = group(read(root / "tasks.csv"), "map")
    for i, rec in enumerate(read(root / "maps.csv")):
        file = rec["file"]
        g, tasks = read_grid(file)
        assert fingerprint(g.a) == rec["bitmap"]
        cases = []
        with np.load(root / "cache" / (file + ".npz"), allow_pickle=False) as z:
            for idx, (x, t) in enumerate(
                zip(index.pop((file,)), tasks * len(spec["names"]), strict=True)
            ):
                assert (
                    x["src"] == str(t[1])
                    and x["dst"] == str(t[2])
                    and int(x["scenario_row"]) == t[0]
                )
                assert (
                    x["name"] == spec["names"][idx // len(tasks)]
                    and int(x["id"]) == idx
                )
                s = None
                if x["front"] == "repair":
                    s = (x["name"], *(z[f"{idx}_{k}"] for k in "qtp"))
                    assert scene_hash(s) == x["scene_sha"]
                cases.append((x, t if route else s))
        yield i, g, cases
    assert not index


def measure(grid, task, name, k, cap):
    return oneclock11.execute(
        grid,
        task,
        name,
        "gate" if k == "levels" else k,
        cap,
        verification="checked" if k == "levels" else "shared",
    )


def run(which):
    assert which in ("route", "window")
    route = which == "route"
    h = spec[which]
    startup(h["methods"])
    n = sum(
        (r["front"] != "endpoint" if route else r["front"] == "repair")
        for r in read(root / "tasks.csv")
    )
    paired11.compare(
        "maps2_" + which,
        "maps2",
        route,
        h["methods"],
        h["ms"],
        h["seed"],
        wave11.evaluate if route else measure,
        integer11.audit_route if route else oneclock11.control,
        stamp=spec,
        source=lambda: stream(route),
        population=n,
    )


def report():
    import paired_report11 as ev
    from stats11 import K

    K.extend(
        k
        for k in (
            "integer_ms",
            "integer_pairs",
            "veto_ms",
            "before_veto_ms",
            "veto_polygons",
            "veto_scheduled",
        )
        if k not in K
    )
    fresh = {r["file"] for r in read(root / "maps.csv") if not r["repeated"]}
    for part in ("window", "route"):
        tag = "maps2_" + part
        pairs = spec[part]["primary"]
        ev.evidence(tag, [tag], pairs)
        a = results([tag])
        for select, groupname in ((True, "fresh"), (False, "previous")):
            v = [r for r in a if (r["map"] in fresh) == select]
            name = tag + "_" + groupname
            summaries(v, name)
            contrasts(v, name, pairs)
        if part == "route":
            for v in group(a, "uid").values():
                both = [x for x in v if x["method"] in ("bucket", "heap")]
                if not any(x["reason"] == "timeout" for x in both):
                    assert len({(r["reason"], r.get("coef_sha")) for r in both}) == 1
    print("paired outcomes and map clusters saved", flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "freeze":
            freeze()
        elif k == "fetch":
            fetch()
        elif k == "report":
            report()
        else:
            run(k)
