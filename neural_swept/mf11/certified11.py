"""Jointly timed closed-solid release, independent threshold proof and dynamics.
One budget. The original MF10 replay is retained as an additional offline veto.
The two jobs are counted irrespective of actual invocation order.
"""

from quick11 import *
from hull11 import audit_hulls
from threshold11 import threshold
from ledger11 import replay
from block import joints


def protect(grid, sc, method="dual_memo", cap=35.0, record=None):
    start = now()
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("need a positive budget")
    mode, proposal = method.split("_", 1)
    if mode not in ("dual", "hull", "triple"):
        raise ValueError("unknown safety check")
    if proposal not in ("base", "bridge", "screen", "memo", "walls"):
        raise ValueError(proposal)
    name, q, t, obs = sc
    x = {}
    if proposal in ("base", "bridge"):
        r, c = plan(grid, sc, cfg("fast_" + proposal, cap=cap), solution=x)
    elif proposal in ("screen", "memo"):
        r, c = stacked(grid, sc, proposal, cap, record=x)
    else:
        r, c = pipeline(grid, sc, proposal, cap, record=x)
    extra = r["audit_ms"]
    r["raw_reason"] = r["reason"]
    r["inner_ms"] = r["ms"]
    if mode == "triple":
        r["third_inside"] = extra
        extra = 0.0
        r["audit_ms"] = 0.0
    if c is not None:
        tic = now()
        body = partition(name)[0]
        t1 = x["durations"]
        ep = joints(c, t1)
        status = "ok"
        if (
            abs(t1.sum() - t.sum()) > 1.0e-7
            or np.max(abs(ep[0, -1] - bc0(q)[3:])) > 1.0e-7
            or np.max(abs(ep[1, 0] - bc0(q)[:3])) > 1.0e-7
            or np.max(abs(ep[0, :-1] - ep[1, 1:]), initial=0.0) > 1.0e-7
        ):
            status = "pva"
        else:
            code, info = limits(c, t1)
            if not (code == 1).all():
                status = "continuous_limits"
            else:
                r["derivative_upper"] = info[:, 1].max()
                if mode == "hull":
                    status, lo, _, calls, peak = audit_hulls(grid, body, c, t1)
                else:
                    status, lo, _, calls, peak = threshold(grid, body, c, t1)
                if status == "ok" and (not np.isfinite(lo) or lo < SAFE):
                    status = "unresolved"
                r.update(dual_queries=calls, dual_refined=peak)
                if status == "witness":
                    r["wrong"] = 1
        r["dual_ms"] = ms(tic)
        if status != "ok":
            r.update(success=0, reason="second_" + status)
    elapsed = ms(start) - extra
    if elapsed > cap:
        r.update(success=0, reason="timeout")
    r.update(ms=elapsed, over=max(elapsed - cap, 0.0))
    if r["success"]:
        if record is not None:
            record.update(x)
        return r, c
    return r, None


def experiments(tag, split, methods, cap=35.0):
    from run11 import summary

    check_lock()
    cpu = pin()
    root = OUT / tag
    config = dict(
        cpu=cpu,
        methods=list(methods),
        split=split,
        cap=cap,
        release="full coverage and derivative limits",
        seed=114102,
    )
    p = root / "config.json"
    if p.exists():
        assert json.loads(p.read_text()) == config
    else:
        dump(p, config)
    if split == "ros2":
        from slam11 import real_jobs, real_map, prepare_real

        jobs_ = [(i, job) for i, job in enumerate(real_jobs())]
        data = ((i, real_map(job[1])[0], prepare_real(job)) for i, job in jobs_)
    else:
        data = inputs(split)
    out = []
    warmed = False
    for i, g, tasks in data:
        path = root / f"job_{i}.csv"
        arrays = root / f"accepted_{i}.npz"
        if not path.exists() or not arrays.exists():
            rows = []
            values = {}
            for m, sc in tasks:
                if sc is None:
                    continue
                if not warmed:
                    for k in methods:
                        protect(g, sc, k, cap)
                    warmed = True
                for k in np.random.default_rng(
                    config["seed"] + i * 1000 + int(m["id"])
                ).permutation(methods):
                    rec = {}
                    tic = now()
                    r, c = protect(g, sc, str(k), cap, rec)
                    elapsed = ms(tic)
                    r.update(
                        uid=m["uid"],
                        method=k,
                        dataset=m["dataset"],
                        name=m["name"],
                        map=m["map"],
                        wall_total_ms=elapsed,
                    )
                    assert bool(rec) == bool(r["success"]) == (c is not None)
                    if r["success"]:
                        assert (
                            r["lower"] >= SAFE
                            and r["area_lower"] >= SAFE
                            and r["ms"] <= cap
                            and r["dual_queries"] > 0
                        )
                        label = f"{k}_{m['id']}"
                        assert label + "_c" not in values
                        values[label + "_c"] = c
                        values[label + "_t"] = rec["durations"]
                        r.update(
                            archive=arrays.name,
                            record=label,
                            coef_sha=hashlib.sha256(
                                c.tobytes() + rec["durations"].tobytes()
                            ).hexdigest(),
                        )
                    rows.append(r)
            buf = io.BytesIO()
            np.savez_compressed(buf, **values)
            atomic(arrays, buf.getvalue())
            write(path, rows)
        out += read(path)
        if i % 25 == 0 or i >= 300:
            print(i, len(out), flush=True)
    assert len(out) == len({(x["uid"], x["method"]) for x in out})
    write(OUT / f"{tag}.csv", out)
    summary(out)
    replay(tag)


if __name__ == "__main__":
    experiments(sys.argv[1], sys.argv[2], sys.argv[3:])
