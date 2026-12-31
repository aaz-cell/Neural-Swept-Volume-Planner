"""Local interior reseeding experiment. Retain the physical end states, window time
and original timeline, permit extra stop knots. Keep separate from locked MINCO.
"""

from margin11 import *
from flow11 import limits
from front11 import profile
from math import comb
from solid11 import ct, I, P, D, ptr
import io

local = ct.CDLL(str(OUT / "lift11.so")).local_search11
local.argtypes = [P, P, I, I, I, D, I, D, I, P, I, P]
local.restype = I
BINOM = np.array([[comb(i, j) for i in range(6)] for j in range(6)])


def restrict(c, t, t0):
    # Insert old timestamps with the exact shifted polynomial on each side.
    end = t0.sum()
    v = np.r_[0.0, t.cumsum()]
    u = np.r_[0.0, t0.cumsum()]
    assert abs(v[-1] - end) < 1.0e-8
    h = np.unique(np.r_[u, v[1:-1]])
    if np.min(np.diff(h)) < 1.0e-7:
        # Floating-point equality between an original and an inserted cut.
        # Never elide a genuine stop. The representation does not need a new
        # polynomial on an old timestamp if the same polynomial spans it.
        h = v
    ix = np.searchsorted(v[1:], h[:-1], side="right")
    d = h[:-1] - v[ix]
    shift = d[:, None, None] ** np.maximum(
        0, np.arange(6)[None, :] - np.arange(6)[:, None]
    )
    return (BINOM * shift) @ c[ix], np.diff(h)


def lift(p, t0, retime=True):
    c, t = profile(p)
    if t.sum() > t0.sum() + 1.0e-10:
        return None
    beta = t.sum() / t0.sum()
    t = t / beta
    c = c * beta ** np.arange(6)[None, :, None]
    return restrict(c, t, t0) if retime else (c, t)


def attempt(s, q, phase, angles, mixed, cap, maxloops=4000):
    p = np.empty((512, 3))
    info = np.zeros(2)
    q = arr(q)
    code = local(
        s.handle,
        ptr(q),
        len(q),
        phase,
        angles,
        1.35,
        maxloops,
        0.001 * cap,
        int(mixed),
        ptr(p),
        len(p),
        ptr(info),
    )
    r = dict(expanded=int(info[0]), graph_edges=int(info[1]), found=code)
    if code < 2:
        return r, None
    assert np.allclose(p[[0, code - 1]], q[[0, -1]], atol=1.0e-11, rtol=0)
    return r, p[:code].copy()


def rescue(g, sc, variant, cap=35.0, trace=None, record=None):
    start = now()
    out = {}
    config = cfg("fast_bridge", cap=cap)
    name, q, t0, o = sc
    a = collections.Counter()
    policy = variant if callable(variant) else None
    # Optional controlled comparator. It only replaces the first trajectory
    # generator. The corridor, time law, fallback attempts and all vetoes stay.
    fixed = getattr(type(g), "fixed_support_proposal", None)
    if fixed is None:
        correct = getattr(type(g), "reserve_correction", None)
        if correct is None:
            correct = model("walls", a)
        r, c = plan(
            g,
            sc,
            config,
            solution=out,
            correction=correct,
            decide=policy,
            geometry=getattr(type(g), "exchange_geometry", Solid),
        )
    else:
        if policy is not None:
            raise ValueError("no scheduling in the fixed-support comparison")
        r, c = fixed(g, sc, config)
        if c is not None:
            out.update(coefficients=c, durations=t0)
    first = r["reason"]
    r.update(
        initial=first,
        repair_front=0,
        front_ms=0.0,
        found=0,
        expanded=0,
        graph_edges=0,
        stop_count=0,
    )
    if first in ("endpoint", "timeout") or c is not None:
        if record is not None:
            record.update(out)
        return r, c
    if policy is not None:
        variant = policy(r, g, sc)
        r.update(policy.record)
        if variant == "walls":
            elapsed = ms(start)
            r.update(
                ms=elapsed,
                over=max(0.0, elapsed - cap),
                reason="timeout" if elapsed > cap else "no_retry",
                audit_ms=0.0,
            )
            return r, None
    elif variant == "walls":
        return r, None
    # Include any previous unsuccessful audit and every failed branch.
    if ms(start) >= cap:
        r.update(reason="timeout", ms=ms(start), over=ms(start) - cap)
        return r, None
    r.update(repair_front=1)
    body = partition(name)[0]
    s = Solid(body, g, gate=1)
    phase, angles, mixed = {
        "axis": (1, 4, False),
        "eight": (1, 8, False),
        "together": (1, 8, True),
        "phase": (2, 8, False),
        "scaled": (2 if g.discs else 1, 4 if not g.discs else 8, False),
    }[variant]
    begin = now()
    handler = getattr(type(g), "local_arcs", None)
    if handler is not None and variant == "phase" and not g.discs and g.r < 0.10:
        part, p = handler(s, q, max(0.001, cap - ms(start)))
    else:
        part, p = attempt(s, q, phase, angles, mixed, max(0.001, cap - ms(start)))
    r.update(front_ms=ms(begin), **part)
    s0 = part["found"]
    why = {-1: "timeout", -2: "limit", -3: "front_limit", 0: "front"}.get(s0, "ok")
    if p is not None:
        r["stop_count"] = len(p) - 2
        ans = lift(p, t0)
        if ans is None:
            why = "duration"
        elif ms(start) > cap:
            why = "timeout"
        else:
            c, t = ans
            r["new_knots"] = len(t) - len(t0)
            assert abs(t.sum() - t0.sum()) < 1.0e-8
            state, w, bnd, _ = s.check(c, t)
            r["area_checks"] += 1
            if trace is not None:
                trace.append(dict(c=c, t=t, w=w, code=state))
            if state != 1:
                why = "witness" if state == 0 else "unresolved"
            elif not valid_dynamics(c, t) or not (limits(c, t)[0] == 1).all():
                why = "bounds"
            else:
                r.update(area_lower=bnd[0], area_upper=bnd[1])
    for k, v in s.counts().items():
        r[k] = r[k] + v if k != "depth" else max(r[k], v)
    r["queries"] += s.counts()["pairs"]
    elapsed = ms(start)
    if elapsed > cap:
        why = "timeout"
    if why == "ok":
        at = now()
        check, extra = audit(g, (name, q, t, o), c)
        r.update(extra, audit_ms=ms(at))
        if check != "ok":
            why = "audit_" + check
            r["wrong"] = int(check in ("witness", "independent"))
    elif r["audit_ms"]:
        r["audit_ms"] = 0.0
    r.update(
        ms=elapsed, reason=why, success=int(why == "ok"), over=max(0.0, elapsed - cap)
    )
    if why == "ok" and record is not None:
        record.update(coefficients=c, durations=t)
    return r, c if why == "ok" else None


def run(tag, split, modes, cap=35.0, engine=rescue):
    check_lock()
    cpu = pin()
    root = OUT / tag
    spec = root / "settings.json"
    opts = dict(cpu=cpu, cap=cap, split=split, methods=modes)
    if spec.exists():
        assert json.loads(spec.read_text()) == opts
    dump(spec, opts)
    rows = []
    warm = False
    for i, g, cases in inputs(split):
        path = root / f"{i}.csv"
        if not path.exists():
            extra = root / f"rescued_{i}.npz"
            part = []
            sol = {}
            for m, sc in cases:
                if sc is None:
                    continue
                if not warm:
                    for k in modes:
                        engine(g, sc, k, cap)
                    warm = True
                for v in np.random.default_rng(
                    113500 + i * 100 + int(m["id"])
                ).permutation(modes):
                    z = {}
                    mth = str(v)
                    r, c = engine(g, sc, mth, cap, record=z)
                    assert r["success"] == bool(z) == (c is not None)
                    if z:
                        assert (
                            r["lower"] >= SAFE
                            and r["area_lower"] >= SAFE
                            and r["ms"] <= cap
                        )
                        if r["repair_front"]:
                            assert r["initial"] != "ok"
                            keyname = f"{mth}_{m['id']}"
                            sol[keyname + "_c"] = z["coefficients"]
                            sol[keyname + "_t"] = z["durations"]
                            r.update(
                                record=keyname,
                                archive=extra.name,
                                coef_sha=hashlib.sha256(
                                    c.tobytes() + z["durations"].tobytes()
                                ).hexdigest(),
                            )
                    part.append(
                        dict(
                            uid=m["uid"],
                            method=mth,
                            name=m["name"],
                            dataset=m["dataset"],
                            map=m["map"],
                            **r,
                        )
                    )
            if sol:
                blob = io.BytesIO()
                np.savez_compressed(blob, **sol)
                atomic(extra, blob.getvalue())
            write(path, part)
        rows.extend(read(path))
        if i % 20 == 0 or i >= 300:
            print(i, len(rows), flush=True)
    assert (
        len(rows) == len(modes) * {"original": 3050, "dev": 327, "unseen": 833}[split]
    )
    write(OUT / (tag + ".csv"), rows)
    summary(rows)
    for (m,), p in group(rows, "method").items():
        b = [r for r in p if int(r["repair_front"])]
        print(
            m,
            len(p),
            sum(int(x["success"]) for x in p),
            round(np.mean([float(x["ms"]) for x in p]), 3),
            len(b),
            collections.Counter(r["reason"] for r in b),
            flush=True,
        )


def test():
    pin()
    rng = np.random.default_rng(1135001)
    worst = 0.0
    ans = []
    pending = []
    for j in range(80):
        n = 10
        p = rng.normal(size=(n + 1, 3)).cumsum(0)
        c, t = profile(p)
        t0 = np.full(7, t.sum() * 1.4 / 7)
        c0, a = lift(p, t0)
        assert np.all(limits(c0, a)[0] == 1)
        for k in range(3):

            def at(C, T):
                y = x * T.sum()
                u = np.r_[0, T.cumsum()]
                i = np.searchsorted(u[1:], y).clip(0, len(T) - 1)
                d = y - u[i]
                factor = np.prod(
                    [np.maximum(np.arange(6) - s, 0) for s in range(k)], axis=0
                )
                w = d[:, None] ** np.maximum(np.arange(6) - k, 0) * factor
                return (w[:, None, :] @ C[i])[:, 0] * T.sum() ** k

            x = np.linspace(0.0, 1.0, 180)
            e = np.max(np.abs(at(c0, a) - at(c, t)))
            assert e < 1.0e-7, e
            worst = max(worst, float(e))
        occ = rng.random((13, 15)) < 0.16
        occ[:4, :4] = occ[-4:, -4:] = False
        g = Grid(occ, 1.0, [-1.0, 1.0, rng.uniform(-3.0, 3.0)]).setup()
        name = ["rect", "U", "L", "jackal"][j % 4]
        s = Solid(partition(name)[0], g, gate=1)
        begin = g.world(np.array([[1, 2], [11, 13]])) + rng.random((2, 2)) * 0.4 - 0.2
        q = np.c_[begin, rng.uniform(-5.0, 5.0, 2)]
        info, path = attempt(s, q, 1, 8, j % 2, 500.0)
        if path is None:
            continue
        c, t = lift(path, np.full(12, 6.0))
        assert valid_dynamics(c, t) and (limits(c, t)[0] == 1).all()
        status, w, _, _ = s.check(c, t)
        if status == -1:
            # A stopping boundary can yield a less tight proof after reparameterization.
            # The timed method rejects it. Deeper subdivision is diagnostic only.
            deep = s.check(c, t, depth=20)[0]
            assert deep != 0
            pending.append(
                dict(trial=j, body=name, code=status, deep=deep, midpoint=w[0])
            )
            continue
        assert status == 1, (status, w)
        why, res = audit(g, (name, q, t, None), c)
        if why == "unresolved":
            pending.append(dict(trial=j, body=name, code="audit_unresolved"))
            continue
        assert why == "ok", why
        ans.append(dict(name=name, **info, **res))
    print("pending", pending)
    if pending:
        write(OUT / "lift_pending.csv", pending)
    print(len(ans), "audited motions, max normalized PVA restriction error", worst)
    assert len(ans) > 40
    write(OUT / "lift_tests.csv", ans)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3:])
