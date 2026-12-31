"""Retrospective fixed-endpoint tests for the *alternative* square BARN geometry."""

import json, gzip, math, sys, time, zipfile
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
import numpy as np
from scipy.ndimage import label

import fringe11
from overgrid11 import witness
from primitive11 import (
    overlays,
    validate_plan,
    dest,
    cache,
    Grid,
    OUT,
    raw,
    read,
    write,
    partition,
    original,
)
from verify_capsule11 import raster, digest
from clearpath11 import checkcurve
from extension11 import bundle
from laserbook11 import audit
from tether11 import chain
from strand11 import improve
from weave11 import correct

S = json.loads(Path(__file__).with_suffix(".json").read_text())
ROOT = cache / "recover"


def moat(mask, k):
    # A closed subcell is discarded only when ALL of it lies strictly
    # inside the forbidden radius around a single filled square or side.
    h, w = mask.shape
    assert h > 3 and w > 3 and 1 <= k <= 1024
    close = np.zeros((h * k, w * k), bool)
    for j in range(-3, 4):
        for i in range(-3, 4):
            # Can a kth cell be entirely within 304.9 mm of this obstacle?
            a = max(-j, 0)
            c = max(-i, 0)
            # target subgrid (x,y) against square at relative y=j,x=i
            f = np.arange(k)
            dx = np.maximum(0, np.maximum(i * k - f, f + 1 - (i + 1) * k))
            dy = np.maximum(0, np.maximum(j * k - f, f + 1 - (j + 1) * k))
            ok = (dx[None, :] ** 2 + dy[:, None] ** 2) * 1500**2 < (3049 * k) ** 2
            A = close[a * k : (min(h, h - j)) * k, c * k : (min(w, w - i)) * k]
            if ok.any():
                A.reshape(h - abs(j), k, w - abs(i), k)[:] |= (
                    mask[a + j : a + j + h - abs(j), c + i : c + i + w - abs(i)][
                        :, None, :, None
                    ]
                    & ok[:, None, :]
                )
    # exterior
    rr = (3049 * k - 1) // 1500
    close[:rr] = close[-rr:] = 1
    close[:, :rr] = close[:, -rr:] = 1
    return components(~close)


def components(mask):
    # Even diagonal transitions are allowed in the outer graph.
    return label(mask, np.ones((3, 3), dtype=np.int8))[0]


def wall(g, b, poses, k):
    assert np.array_equal(
        b,
        np.array([[-0.254, -0.215], [0.254, -0.215], [0.254, 0.215], [-0.254, 0.215]]),
    )
    assert g.r == 0.15 and g.origin[2] == 0 and not g.discs
    assert Q(g.r) <= Q(15, 100) and Q(0.215) + Q(9, 100) > Q(3049, 10000)
    labels = moat(g.a, k)
    tags = []
    for q in poses:
        x, y = [
            math.floor((Q(v) - Q(o)) * k / Q(g.r)) for v, o in zip(q[:2], g.origin[:2])
        ]
        assert 0 <= y < len(labels) and 0 <= x < labels.shape[1]
        tags.append(int(labels[y, x]))
    return tags[0] > 0 and tags[0] == tags[1]


def test():
    b = partition("jackal")[0]
    rows = []
    for k in [2, 4, 8, S["radial_factor"]]:
        for d in [3, 4, 5, 6]:
            a = np.zeros((30, 30), bool)
            a[15, :] = True
            a[15, 12 : 12 + d] = False
            g = Grid(a, 0.15, np.array([-4.5, 0.0, 0.0])).setup()
            q = np.c_[g.world(np.array([[7, 14], [21, 14]])), np.zeros(2)]
            ok = wall(g, b, q, k)
            assert ok == (d >= 5)
            rows.append(dict(k=k, slots=d, connected=int(ok)))
    z = components(np.eye(3, dtype=bool))
    assert z[0, 0] == z[2, 2] > 0
    write(dest / "slots.csv", rows)
    print("controls", len(rows), flush=True)


def propose(g, b, f, k):
    # As in clearpath11. Origin is irrelevant to the index-space mask.
    # Keep the BARN translation in the conversion to polynomial coordinates.
    scale = (0.09 - 1.0e-6) / (
        0.09
        + S["stamp_buffer"]
        + g.r / f / np.sqrt(2)
        + np.linalg.norm(b, axis=1).max() * np.pi / k
    )
    assert 0.0 < scale < 1.0
    return fringe11.sparse(Grid(g.a, g.r * scale), b * scale, f, k, S["graph_limit"])[0]


def diagnose(g, b, sc, r, folder):
    n = r["uid"]
    q = sc[1][[0, -1]]
    start, end = [witness(g, b, v) for v in q]
    if start is not None or end is not None:
        r.update(status="fixed", start=start, end=end)
        return
    r.update(radial=int(wall(g, b, q, S["radial_factor"])))
    if not r["radial"]:
        r.update(status="radial_cut")
        return
    trials = []
    for f, k in S["levels"]:
        h, meta = fringe11.sparse(g, b, f, k, S["graph_limit"])
        u = fringe11.classify(g, b, h, f, k, q)
        r.update(depth=f, angles=k, cover=digest(h.tobytes()))
        if u == "separated":
            r.update(status="cut")
            break
        assert u == "undetermined"
        for kind, z in [("outer", h), ("inner_bias", propose(g, b, f, k))]:
            sub = folder / f"{kind}{f}"
            p, info = chain(g, b, q, f, k, z)
            row = dict(uid=n, f=f, k=k, proposal=kind, phase="chain", **info)
            trials.append(row)
            if p is None:
                continue
            meta, log, arr = improve(g, b, q, p)
            write(sub / (n + ".trace.csv"), log)
            if "c" not in arr:
                meta, log, arr = correct(g, b, q, arr["failed"], False)
                write(sub / (n + ".witness.csv"), log)
            row.update(phase="projection", projection=meta.get("status", ""))
            if "c" not in arr:
                continue
            row.update(phase="duration")
            answer = checkcurve(g, b, sc, arr["path"], row, sub)
            if answer is not None:
                r.update(bundle(g, b, sc, q, r, "square", kind, sub, answer))
                assert r["agreed"]
                r.update(status="constructed", used=row["law"])
                row["phase"] = "verified"
                break
        if r["status"] == "constructed":
            break
    if trials:
        write(folder / (n + ".trials.csv"), trials)


def run():
    doc = json.loads(
        gzip.decompress((OUT / "portable/capsule_full.json.gz").read_bytes())
    )
    b = partition("jackal")[0]
    pool = read(dest / "trial.csv")
    xml = {r["uid"]: r for r in pool if r["mode"] == "xml"}
    sq = {r["uid"]: r for r in pool if r["mode"] == "square"}
    assert len(sq) == len(xml) == 274 and xml.keys() == sq.keys()
    rows = []
    with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:
        for n, x in sq.items():
            if int(x["success"]):
                continue
            i = int(x["map"])
            _, sc = original(("barn", i, "jackal"))[0]
            a, q, t, o = sc
            assert x["init_sha"] == digest(
                a.encode() + q.tobytes() + t.tobytes() + o.tobytes()
            )
            claim = doc["tasks"][n]
            g = overlays(z, i, sc, claim)[0]["square"]
            path = ROOT / (n + ".csv")
            if path.exists():
                (r,) = read(path)
                assert r["init_sha"] == x["init_sha"] and r["uid"] == n
            else:
                r = dict(
                    uid=n,
                    init_sha=x["init_sha"],
                    part="window",
                    lost=xml[n]["success"],
                    initial=x["reason"],
                    fixed_gap=float(x["min_endpoint"]),
                    status="open",
                )
                tic = time.perf_counter()
                diagnose(g, b, sc, r, ROOT)
                r["elapsed"] = time.perf_counter() - tic
            if r["status"] == "constructed":
                assert audit(g, sc, b, q[[0, -1]], r)["agreed"]
                geom = raster(raw, claim["grid"], doc["grids"][claim["grid"]])
                with np.load(
                    OUT / r["source"] / r["archive"], allow_pickle=False
                ) as saved:
                    sig, count = validate_plan(geom, g, claim, (saved["c"], saved["t"]))
                    assert sig == r["coef_sha"] and count == int(r["n"])
            if not path.exists():
                write(path, [r])
            rows.extend(read(path))
            print(
                n,
                r["status"],
                r.get("depth"),
                r.get("method"),
                r["elapsed"],
                flush=True,
            )
    if rows:
        write(dest / "recovery.csv", rows)
    else:
        (dest / "recovery.csv").write_text("uid,status\n")
    print(Counter((r["lost"], r["status"]) for r in rows), flush=True)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        if cmd == "test":
            test()
        elif cmd == "run":
            run()
        else:
            raise ValueError(cmd)
