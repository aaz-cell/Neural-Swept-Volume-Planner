"""Internal-knot visibility as an explanation for the gap between map cohorts.

Geometry-only diagnosis of the archived first attempt. Inputs to the optimizer,
training, endpoints and time budgets never depend on this label.
"""

from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import argparse, json, math, multiprocessing, hashlib, os

import numpy as np
import shapely as sh
from protocol import OUT, partition, read, sha, write, dump, group, coeff
import maps2, slam11, bonn11, laserhold11, ipa11
from start11 import result, S, P, U, require

T = json.loads(Path(__file__).with_suffix(".json").read_text())
BASE = OUT / "tables" / "exposure"


def area(v):
    return sum(x * b - y * a for (x, y), (a, b) in zip(v, v[1:] + v[:1]))


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


@lru_cache(maxsize=64)
def parts(vertices):
    """Transparent triangulation for the two sloping notches.

    Inputs are the hash-locked, validated simple polygons. Ear interiors
    and boundaries are tested over rationals. Merge sharing pieces only
    when their exact area already equals the area of their convex hull.
    """
    b = [tuple(map(Q, u)) for u in vertices]
    require(len(set(b)) == len(b) and len(b) >= 3 and area(b) > 0, "shape order")
    poly = sh.Polygon(vertices)
    require(poly.is_valid, "self intersection")
    if all(cross(a, c, v) >= 0 for a, c in zip(b, b[1:] + b[:1]) for v in b):
        return [b]
    pending = list(b)
    pieces = []
    while len(pending) > 3:
        for k, z in enumerate(pending):
            tri = [pending[k - 1], z, pending[(k + 1) % len(pending)]]
            if area(tri) <= 0:
                continue
            if any(
                all(cross(i, j, p) >= 0 for i, j in zip(tri, tri[1:] + tri[:1]))
                for p in pending
                if p not in tri
            ):
                continue
            pieces.append(tri)
            pending.pop(k)
            break
        else:
            raise ValueError("no ear")
    pieces.append(pending)
    while True:
        for i, a in enumerate(pieces):
            for j, r in enumerate(pieces[:i]):
                if len(set(a) & set(r)) < 2:
                    continue
                h = S["hull"](a + r)
                if area(h) == area(a) + area(r):
                    pieces.pop(i)
                    pieces[j] = h
                    break
            else:
                continue
            break
        else:
            break
    require(
        all(area(x) > 0 for x in pieces) and sum(map(area, pieces)) == area(b),
        "incomplete polygon",
    )
    merged = sh.union_all([sh.Polygon(x) for x in pieces])
    require(merged.equals(poly), "material differs")
    return pieces


def register(vertices):
    data = []
    for v in parts(tuple(map(tuple, vertices.tolist()))):
        p = [[float(x), float(y)] for x, y in v]
        key = hashlib.sha256(json.dumps(p).encode()).hexdigest()
        require(
            P["LOCK"]["bodies"].setdefault(key, p) == p and P["split"](key) == [v],
            "changed material",
        )
        data.append(key)
    return data


def selftest():
    ipa11.register()
    maps2.shapes()
    output = {}
    for name in [
        "rect",
        "U",
        "hook11",
        "jackal",
        "circle",
        "slot126",
        "chisel11",
        "kite126",
        "recess11",
        "arm141",
    ]:
        b = partition(name)[0]
        for i in range(len(b)):
            v = register(np.roll(b, i, axis=0))
            output[name] = len(v)
    for b in [
        [[0, 0], [1, 0], [0, 0]],
        [[0, 0], [0.2, 0.2], [0, 0.2], [0.2, 0]],
        [[0, 0], [0.1, 0.2], [0.2, 0]],
    ]:
        try:
            register(np.array(b))
        except ValueError:
            continue
        raise ValueError("invalid input accepted")
    print("contours", output, flush=True)


def mapframe(g):
    rows = [bytes(row) for row in np.ascontiguousarray(g.a, dtype=np.uint8)]
    pitch = round(Q(g.r) * U)
    h, w = len(rows), len(rows[0])
    require(
        max(w, h) * abs(Q(g.r) * U - pitch) < P["PAD"]
        and g.origin[2] == 0
        and not g.discs,
        "pitch bound",
    )
    return rows, pitch, pitch * w, pitch * h, False, tuple(map(Q, g.origin))


def stream(key):
    if key == "ros2":
        saved = {r["uid"]: r for r in read(OUT / "ros2_manifest.csv")}
        for i, job in enumerate(slam11.real_jobs()):
            rows = slam11.prepare_real(job)
            for u, sc in rows:
                rec = saved.pop(u["uid"])
                require(
                    rec["front"] == u["front"] and rec["name"] == u["name"],
                    "changed robot or tag",
                )
                # ROS 2 uses a different historic commitment from MAPF.
                if sc is not None:
                    require(
                        rec["sha256"]
                        == hashlib.sha256(
                            b"".join(a.tobytes() for a in sc[1:])
                        ).hexdigest(),
                        "different input",
                    )
            yield i, slam11.real_map(job[1])[0], rows
        require(not saved, "missing ROS pair")
    else:
        lib = {"maps2": maps2, "bonn": bonn11, "laserhold": laserhold11, "ipa": ipa11}[
            key
        ]
        yield from lib.stream()


def provider(key, pilot):
    for i, g, rows in stream(key):
        items = [
            (u["uid"], sc[0], sc[1], sc[2], partition(sc[0])[0])
            for u, sc in rows
            if sc is not None
        ]
        if pilot:
            items = items[:3]
        if items:
            yield i, mapframe(g), items
        if pilot and i >= 8:
            return


def recognize(data):
    i, g, items = data
    out = []
    for uid, name, q, t, v in items:
        c = coeff(q, t)
        chunks = register(v)
        hits = []
        for z, key in enumerate(chunks):
            r = result(
                g,
                key,
                q.tolist(),
                t.tolist(),
                c.reshape(len(c), 18).tolist(),
                {0, len(t)},
            )
            hits.append(dict(uid=uid, body=name, chunk=z, parts=len(chunks), **r))
            if r["status"] == "knot":
                break
        rank = {"knot": 0, "interior": 1, "unresolved": 2, "verified": 3}
        label = min(hits, key=lambda u: rank[u["status"]])
        label["knot_unknown"] = sum(int(h["knot_unknown"]) for h in hits)
        out.append(label)
    return i, out


def run(key, pilot, workers):
    src = OUT / "tables/linkbook/tasks.csv"
    reference = {r["uid"]: r for r in read(src) if r["cohort"] == key}
    results = []
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, rows in pool.imap_unordered(recognize, provider(key, pilot)):
            for row in rows:
                prior = reference.pop(row["uid"])
                require(prior["body"] == row["body"], "footprint")
                results.append({**prior, **row})
    if not pilot:
        require(not reference, "incomplete cohort " + key)
    require(
        results and not any(int(h["knot_unknown"]) for h in results), "knot unresolved"
    )
    results.sort(key=lambda r: r["uid"])
    dst = BASE / ("pilot" if pilot else "full")
    write(dst / (key + ".csv"), results)
    dump(
        dst / (key + ".json"),
        dict(
            source=sha(src),
            settings=T,
            n=len(results),
            counts=Counter(x["status"] for x in results),
        ),
    )
    print(
        key,
        len(results),
        Counter((r["status"], r["window"]) for r in results),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="*", default=T["cohorts"])
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", 6)))
    args = p.parse_args()
    selftest()
    for key in args.keys:
        run(key, args.pilot, args.workers)
