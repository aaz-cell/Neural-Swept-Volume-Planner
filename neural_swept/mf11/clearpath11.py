"""Bias graph proposals away from optimistic cell contacts.

This file cannot exclude any task. Only the *unscaled* full tests apply.
"""

import io, json, hashlib, time, sys
from pathlib import Path
import numpy as np

from protocol import OUT, SAFE, Grid, write, read, partition, sha, atomic
from indoorproof11 import key, source, times
from ipa11 import ROOT, register
import fringe11
from tether11 import chain
from orient11 import turn
from strand11 import improve
from weave11 import correct
from laserbook11 import audit
from reduce11 import shorten
from solid11 import Solid
from extension11 import bundle

D = ROOT / "detour"
S = json.loads(Path(__file__).with_suffix(".json").read_text())


def propose(g, b, f, k):
    assert not g.discs and not g.origin.any()
    R = np.linalg.norm(b, axis=1).max()
    target = SAFE + S["buffer"]
    # The outer raster convention reserves pitch/sqrt(2) + pi*R/k
    # plus 1 micrometre and small directed rounding terms. Its stamp can
    # double as a heuristic for high-clearance routes. Coordinates in the
    # proposal array are always the original bin indices.
    factor = (SAFE - 1.0e-6) / (target + g.r / f / np.sqrt(2) + R * np.pi / k)
    if not (0.0 < factor < 1.0):
        raise ValueError("proposal scaling")
    temp = Grid(g.a, g.r * factor)
    z, log = fringe11.sparse(temp, b * factor, f, k, 150000000)
    return z, factor, int(log[0])


def densify(p, R, spacing):
    # Keep every original bend, even if it is very close to a sample.
    if spacing <= 0 or R <= 0 or len(p) < 2:
        raise ValueError("bad interpolation")
    width = np.linalg.norm(np.diff(p, axis=0) * [1.0, 1.0, R], axis=1)
    pieces = np.maximum(1, np.ceil(width / spacing).astype(int))
    seq = [
        a + (b - a) * (np.arange(n)[:, None] / n) for a, b, n in zip(p, p[1:], pieces)
    ]
    return np.vstack([*seq, p[-1:]])


def tests():
    register()
    rng = np.random.default_rng(S["seed"])
    checks = []
    for i in range(12):
        a = np.zeros((54, 88), bool)
        a[:, 40] = 1
        if i % 2:
            a[11:41, 40] = 0
        g = Grid(a, 0.05)
        b = partition(["rect", "slot126", "arm141"][(i // 2) % 3])[0]
        q = np.array([[1.0, 1.35, 0.05], [3.25, 1.35, 0.03]])
        digest = hashlib.sha256(
            g.a.tobytes() + g.size.tobytes() + b.tobytes() + q.tobytes()
        ).digest()
        f = 1 + i // 6
        k = 64
        z, factor, margin = propose(g, b, f, k)
        p, info = chain(g, b, q, f, k, z)
        assert (p is not None) == bool(i % 2)
        assert (
            digest
            == hashlib.sha256(
                g.a.tobytes() + g.size.tobytes() + b.tobytes() + q.tobytes()
            ).digest()
        )
        u = rng.normal(size=(20, 3))
        x = densify(u, 0.56, 0.04)
        assert (
            np.max(np.linalg.norm(np.diff(x, axis=0) * [1.0, 1.0, 0.56], axis=1))
            < 0.04000001
        )
        assert set(map(tuple, u)) <= set(map(tuple, x))
        checks.append(
            dict(i=i, has_seed=int(p is not None), factor=factor, margin=margin, **info)
        )
    write(D / "test.csv", checks)
    print("controls", len(checks), sum(int(t["has_seed"]) for t in checks))


def checkcurve(g, b, sc, path, record, folder):
    s = Solid(b, g, gate=2)
    steps = [("unchanged", path)]
    saved = []
    answer = None
    for j in range(4):
        if j:
            prev = steps[-1][1]
            # Reconsider only interior points of the same chain.
            trial = prev if j != 2 else densify(prev, s.radius, S["pitch"])
            y, info = shorten(s, trial, h=min(S["horizon"], len(trial)), cap=S["cap"])
            steps.append((["unchanged", "pruned", "subchords", "final"][j], y))
        label, p = steps[-1]
        assert np.array_equal(p[[0, -1]], sc[1][[0, -1]])
        logs, res = times(g, sc, p)
        saved.extend(
            dict(
                step=label,
                n=len(p),
                length=np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum(),
                **x,
            )
            for x in logs
        )
        if answer is None and res is not None:
            answer = res
            record.update(
                step=label, law=logs[-1]["law"], target_duration=logs[-1]["duration"]
            )
    write(folder / (record["uid"] + ".time.csv"), saved)
    record.update(allowed=sc[2].sum(), best_time=min(s["duration"] for s in saved))
    return answer


def case(row, rotate):
    uid, part = key(row)
    g, b, index = source(row["layout"], row["view"], row["name"])
    sc, t, ep = index[uid]
    q = sc[1][[0, -1]]
    h, a, v = turn(g, b, q) if rotate else (g, b, q)
    f, k = S["level"]
    z = None
    lines = []
    for rev in [0, 1]:
        prefix = D / f"rotate{rotate}_reverse{rev}"
        file = prefix / (uid + ".csv")
        if file.exists():
            (r,) = read(file)
            if int(r["positive"]):
                audit(g, sc, b, ep, r)
            lines.append(r)
            continue
        if z is None:
            start = time.perf_counter()
            z, factor, margin = propose(h, a, f, k)
            elapsed = time.perf_counter() - start
            digest = hashlib.sha256(memoryview(z)).hexdigest()
        trial = dict(
            uid=uid,
            part=part,
            rotate=rotate,
            reverse=rev,
            runs=len(z),
            factor=factor,
            margin=margin,
            graph=digest,
            build=elapsed,
            outcome="undetermined",
            positive=0,
            reason="proposal",
        )
        start = time.perf_counter()
        d = -1 if rev else 1
        p, info = chain(h, a, v[::d], f, k, z)
        trial.update(info)
        if p is not None:
            p = p[::d].copy()
            if rotate:
                p = turn(g, b, p, True)
            if np.max(abs(p[[0, -1]] - q)) > 1.0e-11:
                raise ValueError("corrupt boundary")
            p[[0, -1]] = q
            meta, log, arr = improve(g, b, q, p)
            write(prefix / (uid + ".project.csv"), log)
            if "c" not in arr:
                meta, log, arr = correct(g, b, q, arr["failed"], False)
                write(prefix / (uid + ".cut.csv"), log)
            raw = arr.get("path", arr.get("failed"))
            draft = prefix / (uid + ".draft.npz")
            buf = io.BytesIO()
            np.savez_compressed(buf, proposal=p, path=raw, endpoints=q)
            atomic(draft, buf.getvalue())
            trial.update(
                seed_length=np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum(),
                draft=str(draft.relative_to(OUT)),
                draft_sha=sha(draft),
                spatial=int("c" in arr),
                reason=meta["status"],
            )
            if "c" in arr:
                trial.update(reason="timing")
                res = checkcurve(g, b, sc, raw, trial, prefix)
                if res is not None:
                    trial.update(
                        bundle(g, b, sc, ep, trial, "detour", "centres", prefix, res)
                    )
                    if not trial["agreed"]:
                        raise ValueError(uid)
                    trial.update(reason="pass", positive=1)
        trial.update(seconds=time.perf_counter() - start)
        print(
            uid, rotate, rev, info, trial["reason"], trial.get("best_time"), flush=True
        )
        write(file, [trial])
        lines += read(file)
    return lines


def run():
    if sha(ROOT / "tasks.csv") != S["manifest"]:
        raise ValueError("changed input")
    jobs = [
        r
        for r in read(ROOT / "catalogue.csv")
        if r["status"] == "open" and r["part"] == "window"
    ]
    rows = [x for r in jobs for m in (0, 1) for x in case(r, m)]
    if rows:
        write(D / "all.csv", rows)
    else:
        atomic(D / "all.csv", b"uid,part,positive\n")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            tests()
        elif arg == "run":
            run()
        else:
            raise ValueError(arg)
