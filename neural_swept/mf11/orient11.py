"""Posterior axis-control experiment on PAIRs. No alternative online clock."""

from pathlib import Path
from collections import Counter
import sys, os, time, hashlib, json, io
import numpy as np
from protocol import read, write, group, parallel, atomic, sha, OUT, partition
from indoorproof11 import DEST, source, times, key
from ipa11 import grid, register, frozen
from tether11 import chain
from strand11 import path as wrapped, improve
from weave11 import correct
from reduce11 import shorten
from solid11 import Solid
from extension11 import bundle
from laserbook11 import audit
import fringe11

S = json.loads(Path(__file__).with_suffix(".json").read_text())
folder = DEST.parent / "axis"
R = np.array([[0.0, 1.0], [-1.0, 0.0]])


def turn(g, b, p, rev=False):
    assert not g.discs and not np.any(g.origin)
    h = len(g.a) * g.r
    x = p.copy()
    if rev:
        x[:, :2] = (x[:, :2] - [h, 0.0]) @ R.T
        return x
    x[:, :2] = x[:, :2] @ R + [h, 0.0]
    # Rotate the body's reference coordinates too; the unwrapped yaw is unchanged.
    return grid(np.rot90(~g.a, -1)), b @ R, x


def cell(g, v):
    return np.c_[v[:, 1], len(g.a) - 1 - v[:, 0]]


def tests():
    register()
    rng = np.random.default_rng(S["seed"])
    rows = []
    for i in range(24):
        a = rng.random((60 + i, 81)) > 0.001
        g = grid(a)
        b = partition(["slot126", "rect", "arm141"][i % 3])[0]
        ij = rng.integers([0, 0], a.shape, (96, 2))
        u = np.c_[g.world(ij), rng.uniform(-4, 4, len(ij))]
        h, d, v = turn(g, b, u)
        assert np.allclose(h.world(cell(g, ij)), v[:, :2], atol=5e-14, rtol=0)
        assert np.array_equal(a[tuple(ij.T)], ~h.a[tuple(cell(g, ij).T)])
        back = turn(g, b, v, True)
        err = abs(u - back).max()
        left = g.distances(b, u)
        right = h.distances(d, v)
        assert err < 1.0e-12 and np.max(abs(left - right)) < 2.0e-12
        rows.append(
            dict(
                i=i,
                poses=len(u),
                forward_err=err,
                distance_err=np.max(abs(left - right)),
            )
        )
    write(folder / "tests.csv", rows)
    print("rotations", len(rows), max(x["distance_err"] for x in rows))


def inputs():
    frozen()
    return [r for r in read(DEST / "evidence.csv") if r["status"] == "open"]


def one(job):
    x, rotate = job
    uid, part = key(x)
    g, b, index = source(x["layout"], x["view"], x["name"])
    sc, t, ep = index[uid]
    q = sc[1][[0, -1]] if part == "window" else ep
    h, a, v = turn(g, b, q) if rotate else (g, b, q)
    ends = np.asarray(t[1:3])
    if rotate:
        ends = cell(g, ends)
    f, k = S["lattice"]
    z = None
    history = []
    for rev in [0, 1]:
        root = folder / part / f"rotate{rotate}_reverse{rev}"
        name = root / (uid + ".csv")
        if name.is_file():
            (rec,) = read(name)
            if rec["positive"] == "1":
                audit(g, sc, b, ep, rec)
            history.append(rec)
            continue
        if z is None:
            tick = time.perf_counter()
            z, meta = fringe11.sparse(h, a, f, k, 150000000)
            cost = time.perf_counter() - tick
            digest = hashlib.sha256(memoryview(z)).hexdigest()
            if not rotate:
                assert digest == x["digest"]
        r = dict(
            uid=uid,
            part=part,
            view=x["view"],
            layout=x["layout"],
            name=x["name"],
            rotate=rotate,
            reverse=rev,
            graph=digest,
            volume=len(z),
            build_s=cost,
            positive=0,
            outcome="undetermined",
            reason="search",
        )
        tick = time.perf_counter()
        d = -1 if rev else 1
        if part == "route":
            p, info = wrapped(h, a, ends[::d], f, k, z)
        else:
            p, info = chain(h, a, v[::d], f, k, z)
        r.update(info)
        if p is not None:
            p = p[::d].copy()
            if rotate:
                p = turn(g, b, p, True)
            if not np.allclose(p[[0, -1], :2], q[:, :2], atol=1.0e-11, rtol=0):
                raise ValueError(uid)
            p[[0, -1], :2] = q[:, :2]
            if part == "window":
                assert np.array_equal(p[[0, -1]], q)
            r.update(
                l0=np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum(),
                w0=abs(np.diff(p[:, 2])).sum(),
                seed_size=len(p),
            )
            meta, log, arr = improve(g, b, q, p)
            write(root / (uid + ".trace.csv"), log)
            r.update(initial=meta["status"], passes=len(log))
            if "c" not in arr:
                meta, log, arr = correct(g, b, q, arr["failed"], False)
                write(root / (uid + ".witness.csv"), log)
            r.update(reason=meta.get("status"), spatial=int("c" in arr))
            raw = arr.get("path", arr.get("failed"))
            if raw is not None:
                buf = io.BytesIO()
                np.savez_compressed(buf, proposal=p, path=raw, endpoints=q)
                rawfile = root / (uid + ".draft.npz")
                atomic(rawfile, buf.getvalue())
                r.update(draft=rawfile.name, draft_sha=sha(rawfile))
            if "c" in arr and part == "window":
                geo = Solid(b, g, gate=2)
                spec = S["reduction"]
                costs = []
                curve = raw
                for depth in range(spec["passes"] + 1):
                    if depth:
                        short, _ = shorten(geo, curve, h=spec["width"], cap=spec["cap"])
                        if len(short) == len(curve):
                            break
                        curve = short
                    if not np.array_equal(curve[[0, -1]], q):
                        raise ValueError("window changed")
                    logs, arr = times(g, sc, curve)
                    costs.extend(
                        dict(depth=depth, points=len(curve), **t0) for t0 in logs
                    )
                    if arr is not None:
                        break
                write(root / (uid + ".timing.csv"), costs)
                r.update(
                    depth=costs[-1]["depth"],
                    reason=costs[-1]["reason"],
                    duration0=costs[0]["duration"],
                    fastest=min(t0["duration"] for t0 in costs),
                    allowed=sc[2].sum(),
                )
            if arr is not None and "c" in arr:
                record = bundle(g, b, sc, ep, r, "axes", "reorder", root, arr)
                assert record["agreed"]
                r.update(record, positive=1, reason="ok")
        r["seconds"] = time.perf_counter() - tick
        write(name, [r])
        history += read(name)
        print(
            uid,
            part,
            rotate,
            rev,
            r["reason"],
            round(r.get("l0", 0.0), 3),
            r.get("fastest", ""),
            flush=True,
        )
    return history


def run():
    cases = inputs()
    if not cases:
        atomic(folder / "all.csv", b"uid,part,positive\n")
        return
    jobs = [(r, flag) for flag in [0, 1] for r in cases]
    outputs = [
        r for v in parallel(one, jobs, min(3, int(os.getenv("WORKERS", 2)))) for r in v
    ]
    assert (
        len(outputs)
        == len(cases) * 4
        == len(group(outputs, "uid", "part", "rotate", "reverse"))
    )
    write(folder / "all.csv", outputs)
    for j, g in sorted(group(outputs, "rotate", "reverse").items()):
        print(j, Counter(x["reason"] for x in g))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            tests()
        elif arg == "run":
            run()
        else:
            raise ValueError(arg)
