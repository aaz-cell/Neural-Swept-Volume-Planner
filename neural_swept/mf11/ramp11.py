"""Diagnostic time law for straight SE(2) edges. Integral of piecewise linear
acceleration. Same physical end poses, unwrapped angles and original time window.
No derivative or area test is bypassed. Jerk has jumps at the subphase joins.
"""

from within11 import *
from lift11 import restrict
from block import joints


def ramps(p, beta=0.025):
    if not (0 < beta <= 1.0):
        raise ValueError("ramp fraction")
    if len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("bad path")
    parts = []
    timeline = []
    for a, d in zip(p, np.diff(p, axis=0)):
        xy = np.linalg.norm(d[:2])
        yaw = abs(d[2])
        if xy == 0 and yaw == 0:
            continue
        hi = 0.999 / max(xy / 1.25, yaw / 2.1)
        slope = 0.999 / max(xy / 1.55, yaw / 4.5)
        v = min(hi, np.sqrt(slope / (1 + beta)))
        tj = beta * v / slope
        flat = (1 - beta) * v / slope
        tc = max(0.0, 1 / v - 2 * tj - flat)
        x = u = w = 0.0
        jerk = slope / tj
        for e, h in [
            (1, tj),
            (0, flat),
            (-1, tj),
            (0, tc),
            (-1, tj),
            (0, flat),
            (1, tj),
        ]:
            if h < 1e-12:
                continue
            j = jerk * e
            coeff = np.zeros((6, 3))
            coeff[0] = a + x * d
            coeff[1] = u * d
            coeff[2] = w * d / 2.0
            coeff[3] = j * d / 6.0
            x += h * (u + h * (w / 2 + h * j / 6))
            u += h * (w + h * j / 2)
            w += h * j
            assert -2e-10 <= x <= 1 + 2e-10 and u >= -2e-10
            timeline.append(h)
            parts.append(coeff)
        if max(abs(x - 1.0), abs(u), abs(w)) > 1e-8:
            raise ArithmeticError("short segment")
    if not parts:
        raise ValueError("constant trajectory")
    return np.stack(parts), np.asarray(timeline)


def stretch(c, t, t0):
    if t.sum() > t0.sum() + 1.0e-10:
        return None
    ratio = t.sum() / t0.sum()
    return restrict(c * ratio ** np.arange(6)[None, :, None], t / ratio, t0)


def check():
    rng = np.random.default_rng(114401)
    rows = []
    for j in range(180):
        p = np.cumsum(rng.normal(0, 1.6, (1 + int(rng.integers(1, 14)), 3)), axis=0)
        if j % 3 == 1:
            p[:, 2] = p[0, 2]
        elif j % 3 == 2:
            p[:, :2] = p[0, :2]
        if len(p) > 3:
            p[2] = p[1]
        coeff, time_ = ramps(p, [0.025, 0.1, 0.5, 1.0][j % 4])
        extra = rng.random(size=10) + 0.2
        for pair in [
            (coeff, time_),
            stretch(coeff, time_, extra * (time_.sum() * 1.1) / extra.sum()),
        ]:
            c, t = pair
            b = joints(c, t)
            err = max(
                np.max(abs(b[0, -1] - bc0(p)[3:])),
                np.max(abs(b[1, 0] - bc0(p)[:3])),
                np.max(abs(b[0, :-1] - b[1, 1:]), initial=0.0),
            )
            code, limits0 = limits(c, t)
            v = metrics(c, t)
            assert np.all(code == 1) and dynamic_ok(v) and err < 1.0e-7, (j, err, v)
            rows.append(
                dict(
                    test=j,
                    error=err,
                    v=v["dynamic"],
                    length=v["length"],
                    jerk=v["jerk"],
                )
            )
    print("tests", len(rows), "error", max(r["error"] for r in rows), flush=True)
    write(OUT / "ramp_tests.csv", rows)


def evaluate(g, sc, p, beta):
    name, q, t0, o = sc
    tic = now()
    c1, t1 = ramps(p, beta)
    y = stretch(c1, t1, t0)
    r = dict(beta=beta, required_s=t1.sum(), window_s=t0.sum(), profile_ms=ms(tic))
    if y is None:
        return dict(r, status="duration"), None
    c, t = y
    body = partition(name)[0]
    s = Solid(body, g, gate=1)
    status, w, bounds, _ = s.check(c, t)
    if status != 1:
        return dict(r, status="unresolved" if status < 0 else "witness"), None
    z, u = limits(c, t)
    if not (z == 1).all():
        return dict(r, status="limits"), None
    why, lo, *_ = threshold(g, body, c, t)
    if why != "ok":
        return dict(r, status="interval_" + why), None
    elapsed = ms(tic)
    now2 = now()
    why, info = audit(g, (name, q, t, o), c)
    if why != "ok":
        return dict(r, status="independent_" + why), None
    assert (
        min(lo, info["lower"], bounds[0]) >= 0.09 and abs(t.sum() - t0.sum()) < 1.0e-8
    )
    return (
        dict(
            r,
            status="proved",
            audit_ms=ms(now2),
            post_ms=elapsed,
            peak=u[:, 1].max(),
            length=info["length"],
            jerk=info["jerk"],
            lower=info["lower"],
        ),
        y,
    )


def run():
    groups = group([v for v in read(OUT / "span.csv") if int(v["code"]) > 1], "uid")
    rows = []
    for job in old.spec():
        if not any(u.startswith(f"{job[0]}.{job[1]}.") for u, in groups):
            continue
        g, tasks = load(job)
        for m, sc in tasks:
            uid = key(m)
            if (uid,) not in groups:
                continue
            for z in groups[uid,]:
                a = f"{uid}_{z['f']}"
                with np.load(OUT / "span" / (a + ".npz"), allow_pickle=False) as x:
                    p = x["path"]
                assert np.max(abs(p[[0, -1]] - sc[1][[0, -1]])) < 1e-9
                for beta in [0.25, 0.025]:
                    r, y = evaluate(g, sc, p, beta)
                    if y is not None:
                        buf = io.BytesIO()
                        np.savez_compressed(buf, c=y[0], t=y[1])
                        atomic(OUT / "ramp" / f"{a}_{beta}.npz", buf.getvalue())
                        r["archive"] = f"{a}_{beta}.npz"
                    rows.append(
                        dict(uid=uid, name=job[2], search_ms=z["ms"], level=z["f"], **r)
                    )
                    print(
                        uid,
                        z["f"],
                        beta,
                        r["status"],
                        round(r["required_s"], 3),
                        flush=True,
                    )
    write(OUT / "ramp.csv", rows)
    proven = {r["uid"] for r in rows if r["status"] == "proved"}
    assert not proven & {
        r["uid"] for r in read(OUT / "kin_bound_48_256.csv") if r["incompatible"] == "1"
    }
    print("proved within original time", len(proven))


if __name__ == "__main__":
    check()
    if "--study" in sys.argv:
        run()
