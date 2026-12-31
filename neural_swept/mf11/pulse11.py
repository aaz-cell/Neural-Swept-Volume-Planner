"""A bounded rest-to-rest C2 time law for a validated affine pose chord.
Velocities and accelerations are synchronized across translation and yaw.
No steering, drive or jerk bound is inferred. Only for offline witnesses.
"""

from pathlib import Path
from collections import Counter
import os, sys, time, json
import numpy as np
from protocol import OUT, read, write, sha, group, parallel
from repair11 import metrics, joints
from flow11 import limits
from spliceproof11 import minimum, retime, folder
from lift11 import restrict
from closure11 import check
from extension11 import inputs, bundle
from solid11 import Solid
from reduce11 import shorten

S = json.loads(Path(__file__).with_suffix(".json").read_text())
dest = OUT / "pulse"


def edge(a, b, ramp=None):
    v, w, dw, alpha = S["limits"]
    e = S["ramp"] if ramp is None else float(ramp)
    assert 0 < e < 0.5
    p = b - a
    d = np.linalg.norm(p[:2])
    angle = abs(p[2])
    u = max(d / v, angle / w)
    r = max(d / dw, angle / alpha)
    if r <= 1.0e-14:
        # The path builder removes repeated vertices, but not very short
        # positive-length edges. Stop for at least one numerical interval.
        u = max(u, 1.0e-8)
        r = max(r, 1.0e-10)
    amax = 1.0 / r
    peak = min(1.0 / u, np.sqrt(amax * (1 - e)))
    t = peak / ((1 - e) * amax)
    m = e * t
    cruise = 1.0 / peak - t
    pieces = [m, t - 2 * m, m, max(0.0, cruise), m, t - 2 * m, m]
    tail = np.array([1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0]) * amax / m
    t = np.array(pieces)
    use = t > 1.0e-12
    t = t[use]
    tail = tail[use]
    scale = max(float(S["dilation"]), 0.03 / t.sum())
    t = t * scale
    z = np.zeros((len(t), 6))
    z[:, 3] = tail / (6 * scale**3)
    for i, h in enumerate(t):
        r, s, q, j = z[i, :4]
        x = ((j * h + q) * h + s) * h + r
        y = (3 * j * h + 2 * q) * h + s
        angle = 3 * j * h + q
        if i + 1 < len(t):
            z[i + 1, :3] = x, y, angle
    c = z[:, :, None] * p
    c[:, 0] += a
    return c, t


def rest(p, ramp=None):
    items = [edge(a, b, ramp) for a, b in zip(p, p[1:]) if not np.array_equal(a, b)]
    if not items:
        items = [edge(p[0], p[-1], ramp)]
    return tuple(np.concatenate(series) for series in zip(*items))


def stretch(c, t, t0):
    if t.sum() > t0.sum():
        return
    fac = t.sum() / t0.sum()
    return restrict(c * fac ** np.arange(6)[None, :, None], t / fac, t0)


def split(c, t, n):
    if n == 1:
        return c, t
    from lift11 import BINOM

    assert n >= 2
    v = t[:, None] * np.arange(n)[None, :] / n
    shift = v[:, :, None, None] ** np.maximum(
        0, np.arange(6)[None, :] - np.arange(6)[:, None]
    )
    return ((BINOM * shift) @ c[:, None]).reshape(-1, 6, 3), np.repeat(t / n, n)


def test():
    rng = np.random.default_rng(S["seed"])
    rows = []
    for i in range(240):
        a = rng.normal(size=3)
        p = np.array([a, a + rng.normal(size=3) * rng.uniform(0.01, 5.0)])
        if i % 3 == 1:
            p[1, :2] = a[:2]
        if i % 3 == 2:
            p[1, 2] = a[2]
        if i == 0:
            p[1] = a
        c, t = rest(p)
        old = t.sum()
        v = metrics(c, t)
        assert v["dynamic"] <= 1.0 and min(limits(c, t)[0]) == 1
        h = rng.uniform(0.9, 1.7, 5)
        h = h * old * 1.1 / h.sum()
        assert stretch(c, t, h * 0.6) is None
        c, t = stretch(c, t, h)
        a = metrics(c, t)
        u, w = split(c, t, 8)
        b = metrics(u, w)
        j = joints(u, w)
        error = max(
            abs(j[1, 0, 0] - p[0]).max(),
            abs(j[0, -1, 0] - p[-1]).max(),
            abs(j[0, :-1] - j[1, 1:]).max(initial=0),
            abs(j[1, 0, 1:]).max(),
            abs(j[0, -1, 1:]).max(),
        )
        # Exact restriction of the old polynomial at 8 subspan origins.
        assert error < 1.0e-8 and min(limits(u, w)[0]) == 1
        assert abs(a["jerk"] - b["jerk"]) < 1.0e-6 * max(1.0, a["jerk"])
        rows.append(
            dict(
                j=i,
                n=len(u),
                jerk=b["jerk"],
                dynamic=v["dynamic"],
                total=old,
                err=error,
            )
        )
    write(dest / "unit.csv", rows)
    print("pulse tests", len(rows), max(x["err"] for x in rows), flush=True)


def evaluate(g, b, sc, ep, row, j, p, depth):
    out = []
    h = sc[2]
    for law in ["quintic", "cubic"]:
        key = f"{row['uid']}_{j}_{depth}_{law}"
        outfile = dest / (key + ".csv")
        if outfile.exists():
            out += read(outfile)
            continue
        tick = time.perf_counter()
        if law == "quintic":
            duration = minimum(p).sum()
            q = retime(p, h)
        else:
            raw = rest(p)
            duration = raw[1].sum()
            q = stretch(*raw, h)
        r = dict(
            uid=row["uid"],
            map=row["map"],
            name=row["name"],
            part="window",
            level=j,
            scheme=law,
            reduction=depth,
            points=len(p),
            outcome="undetermined",
            allocated=h.sum(),
            minimum=duration,
            reason="duration",
            input=row["failed_sha"],
        )
        if q is not None:
            r.update(reason="verification")
            for n in S["slices"]:
                c, t = split(*q, n)
                valid, data = check(g, sc, c, t)
                for field in [
                    "review",
                    "upper",
                    "lower",
                    "integer",
                    "independent",
                    "legacy_lower",
                    "native",
                    "dynamics",
                    "proof_ms",
                ]:
                    r[field + "_" + str(n)] = data.get(field, "")
                if valid:
                    motion = metrics(c, t)
                    r.update(
                        bundle(
                            g,
                            b,
                            sc,
                            ep,
                            r,
                            "time",
                            law,
                            dest / f"{j}_{depth}_{law}",
                            dict(c=c, t=t, path=p),
                        ),
                        **{
                            i: motion[i]
                            for i in ["acc", "speed", "omega", "length", "jerk"]
                        },
                        reason="ok",
                        subdivision=n,
                    )
                    break
        r.update(seconds=time.perf_counter() - tick)
        write(outfile, [r])
        out += read(outfile)
    return out


def inspect(job):
    k, b, rows, j = job
    g, body, data = inputs(k, b)
    lookup = {m["uid"]: (sc, ep) for m, sc, t, ep in data}
    out = []
    s = Solid(body, g, gate=2)
    for r in rows:
        sc, ep = lookup[r["uid"]]
        file = folder / str(j) / r["failed"]
        assert sha(file) == r["failed_sha"]
        with np.load(file, allow_pickle=False) as z:
            p = z["path"]
        start = len(out)
        for depth in range(S["passes"] + 1):
            out += evaluate(g, body, sc, ep, r, j, p, depth)
            if depth == S["passes"]:
                break
            u, _ = shorten(s, p, cap=S["cap"], h=S["horizon"])
            if len(p) == len(u):
                break
            p = u
        print(
            r["uid"],
            j,
            Counter((x["scheme"], x["reason"]) for x in out[start:]),
            flush=True,
        )
    return out


def run(j):
    v = [
        r
        for r in read(OUT / ("spliceproof_" + str(j) + ".csv"))
        if r["part"] == "window" and r["reason"] in ["verification", "duration"]
    ]
    work = [(k, b, rows, j) for (k, b), rows in group(v, "map", "name").items()]
    rows = [
        x
        for batch in parallel(inspect, work, min(4, int(os.getenv("WORKERS", 1))))
        for x in batch
    ]
    write(OUT / ("pulse_" + str(j) + ".csv"), rows)
    print(
        "seeds", len(v), "solved", len({x["uid"] for x in rows if x["reason"] == "ok"})
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            test()
        else:
            run(int(arg))
