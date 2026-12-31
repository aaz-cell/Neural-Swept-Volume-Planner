"""11.80. One clock from repair through all vetoes. No additional candidate."""

from common11 import common
from integer11 import *
from predicate11 import check as geos
from fused11 import problems


def validate(g, sc, name, c, t, method):
    tic = now()
    r = {}
    ep = joints(c, t)
    bc = bc0(sc[1])
    if (
        abs(t.sum() - np.sum(sc[2])) > 1.0e-7
        or abs(ep[0, -1] - bc[3:]).max() > 1.0e-7
        or abs(ep[1, 0] - bc[:3]).max() > 1.0e-7
    ):
        return "endpoint", r
    quality = metrics(c, t)
    if not dynamic_ok(quality):
        return "dynamic", r
    r["veto_dynamic_ms"] = ms(tic)
    b = partition(name)[0]
    tic = now()
    if method == "joint":
        from jointcover11 import combined

        state, checks = combined(g, b, c, t)
        r.update(veto_joint_ms=ms(tic), **{"veto_" + k: v for k, v in checks.items()})
        return state, r
    if method == "shared":
        from nest11 import shared

        state, checks = shared(g, b, c, t)
    elif method in ("boxes", "chords"):
        from sweepbox11 import boxes

        state, checks = boxes(g, b, c, t)
    else:
        state, checks = geos(g, b, c, t, method)
    r.update(veto_near_ms=ms(tic), **{"veto_" + k: v for k, v in checks.items()})
    if state != "ok":
        return state, r
    tic = now()
    why, lo, _, calls, _ = (
        threshold(g, b, c, t, chords=True)
        if method == "chords"
        else threshold(g, b, c, t)
    )
    r.update(veto_hull_ms=ms(tic), veto_hull_calls=calls)
    if why != "ok" or lo < SAFE:
        return "threshold_" + why, r
    return "ok", r


def finish(g, sc, name, r, p, method):
    if p is None:
        raise ValueError("positive trajectory needed")
    if (
        not r["success"]
        or r.get("wrong")
        or r.get("integer_code") != 1
        or not np.isfinite(r["lower"])
        or r["lower"] < SAFE
    ):
        raise ValueError("uncertified input")
    tic = now()
    status, info = validate(g, sc, name, p.coefficients, p.durations, method)
    r.update(info, veto_ms=ms(tic), veto_code=status)
    if status != "ok":
        r.update(success=0, reason="veto_" + status)
        return None
    return p


def measure(g, sc, name, method, cap):
    start = now()
    r, p = common(g, sc, name, "gate", cap)
    r.update(provisional_ms=r["ms"], provisional=int(p is not None))
    if p is not None:
        if method == "nearest":
            audit_window(g, sc, name, "axial", r, p)
            r["veto_ms"] = r["audit_ms"]
            r["audit_ms"] = 0.0
            if not r["success"]:
                p = None
        else:
            p = finish(g, sc, name, r, p, method)
    dt = ms(start)
    r.update(ms=dt, over=max(0.0, dt - cap), before_deadline=r["reason"])
    if dt > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def control(g, sc, name, k, r, p):
    # This is independent research playback, never used as an extra attempt.
    return audit_window(g, sc, name, "axial", r, p)


def compare_all():
    from frozen_base import legacy

    rows = []
    pin()
    accepted = group(
        [r for r in read(OUT / "dual_full.csv") if int(r["success"])], "archive"
    )
    for i, job in enumerate(old.spec()):
        tmp = OUT / "veto_regression" / f"{i}.csv"
        if not tmp.is_file():
            g, tasks = problems(job)
            batch = {key(m): sc for m, sc in tasks if sc is not None}
            name = job[2]
            b = partition(name)[0]
            sam = [
                (u, "initial", coeff(sc[1], sc[2]), sc[2]) for u, sc in batch.items()
            ]
            z = f"accepted_{i}.npz"
            with np.load(OUT / "dual_full" / z, allow_pickle=False) as data:
                for r in accepted[z,]:
                    k = r["record"]
                    c, t = data[k + "_c"], data[k + "_t"]
                    assert (
                        hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        == r["coef_sha"]
                    )
                    sam.append((r["uid"], r["method"], c, t))
            out = []
            for u, m, c, t in sam:
                start = now()
                status, meta = geos(g, b, c, t, "checked")
                rec = dict(
                    uid=u, method=m, mode="checked", code=status, ms=ms(start), **meta
                )
                if m != "initial" and status != "ok":
                    print("additional refusal", u, m, status, flush=True)
                if m == "initial" and status == "ok":
                    assert certify(g, b, c, t)[0] == "ok"
                    old.audit_grid(g, b, c, t)
                out.append(rec)
            if out:
                write(tmp, out)
        if tmp.exists():
            rows += read(tmp)
    assert len(rows) == 3050 + sum(map(len, accepted.values()))
    print("geos", collections.Counter((r["method"], r["code"]) for r in rows))
    write(OUT / "veto_regression.csv", rows)


def study(split):
    names = ["nearest", "checked"]
    paired11.compare(
        "veto_" + split,
        split,
        False,
        names,
        35.0,
        118001,
        measure,
        control,
        stamp=dict(
            inside=["gate", "endpoint", "dynamics", "adaptive", "dense", "hull"],
            legacy_replayed=True,
        ),
        **({"population": 451} if split == "city" else {}),
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "regression":
            compare_all()
        else:
            study(job)
