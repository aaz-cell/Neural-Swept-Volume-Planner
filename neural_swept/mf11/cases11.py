"""Case census and deterministic counterfactual replays. No image selection by eye."""

from residual11 import *
from decision11 import execute
from margin11 import run_one
from cross11 import cross
from trial11 import check_lock
from local11 import pipeline
import shapely as sh


def cohort(tag, method):
    return {r["uid"]: r for r in read(OUT / (tag + ".csv")) if r["method"] == method}


def select():
    ref = cohort("baseline", "B2")
    neural = cohort("baseline", "C6")
    base = cohort("regression", "fast_base")
    point = cohort("regression", "paired")
    bridge = cohort("extra_original", "fast_bridge")
    r = cohort("risk_original", "net1101")
    ids = list(ref)
    assert all(set(d) == set(ids) for d in [neural, base, point, bridge, r])
    full = cohort("risk_original", "full")
    labels = []

    def add(kind, condition):
        pool = [u for u in ids if condition(u)]
        labels.extend(
            dict(kind=kind, uid=u, count=len(pool), ordinal=j)
            for j, u in enumerate(sorted(pool))
        )

    add(
        "point_region",
        lambda u: neural[u].get("grid_reason") == "witness"
        and int(base[u]["success"])
        and u.startswith("barn."),
    )
    add(
        "feedback",
        lambda u: int(float(point[u]["point_leak"])) > 0 and int(point[u]["success"]),
    )
    add(
        "row_only",
        lambda u: int(ref[u]["success"])
        and not int(base[u]["success"])
        and base[u]["reason"] != "timeout",
    )
    add(
        "solid_only",
        lambda u: not int(ref[u]["success"])
        and int(base[u]["success"])
        and u.startswith("maze."),
    )
    add(
        "insert_win",
        lambda u: not int(base[u]["success"])
        and int(bridge[u]["success"])
        and u.startswith("random."),
    )
    add(
        "insert_loss",
        lambda u: int(base[u]["success"])
        and not int(bridge[u]["success"])
        and bridge[u]["reason"] != "timeout",
    )
    add(
        "stopped",
        lambda u: r[u]["reason"] == "request_window" and int(full[u]["success"]),
    )
    add("portal", lambda u: u.startswith("nav.") and not int(base[u]["success"]))
    add("fixed", lambda u: base[u]["reason"] == "endpoint" and u.startswith("street."))
    add(
        "narrow",
        lambda u: bridge[u]["name"] == "U"
        and u.startswith("room.")
        and bridge[u]["reason"] == "witness",
    )
    if (OUT / "local_original.csv").exists():
        lift = cohort("local_original", "screen")
        add("lift", lambda u: int(lift[u]["success"]) and int(lift[u]["repair_front"]))
    if (OUT / "cross_original.csv").exists():
        p = cohort("cross_original", "proxy")
        f = cohort("cross_original", "proxy_cut")
        add(
            "exchange",
            lambda u: p[u]["reason"] == "witness"
            and int(f[u]["success"])
            and int(f[u]["new_witness"]) > 0,
        )
    write(OUT / "cases/census.csv", labels)
    return [a for a in labels if a["ordinal"] == 0]


def lookup(uid):
    j = next(job for job in old.spec() if uid.startswith(f"{job[0]}.{job[1]}."))
    grid, entries = load(j)
    m, sc = next((m, sc) for m, sc in entries if key(m) == uid)
    return grid, m, sc


def diagnostic(s, g, body, c, t):
    p = sample(c, t, 96)
    h = s.query(p, 0.5)
    # Signed clearance reports a separating translation in penetration.
    # Also measure exact unsigned set distance with independent GEOS.
    d = g.distances(body, p)
    if np.max(np.abs(np.clip(h[:, 0], 0, 0.5) - np.clip(d, 0, 0.5))) > 2.0e-7:
        raise RuntimeError("case playback did not match independent geometry")
    k = int(np.argmin(h[:, 0]))
    return dict(
        sample_index=k,
        clearance=h[k, 0],
        unsigned=max(0.0, float(d.min())),
        normal=h[k, 2:4].tolist(),
        body_point=h[k, 4:6].tolist(),
        obstacle_point=h[k, 6:8].tolist(),
    )


def replay(entry):
    uid = entry["uid"]
    case = entry["kind"]
    g, m, sc = lookup(uid)
    name, q, t, o = sc
    b = partition(name)[0]
    s = Solid(b, g, gate=1)
    records = []
    curves = {}
    traj = {}
    events = []
    initial = coeff(q, t)

    def state(tag, items, why):
        for ii, it in enumerate(items):
            c = it["c"]
            dt = it["t"]
            code, w, bounds, _ = s.check(c, dt)
            label = f"{tag}_{ii}"
            curves[label + "_c"] = c
            curves[label + "_t"] = dt
            diagnostic_row = diagnostic(s, g, b, c, dt)
            records.append(
                dict(
                    kind=case,
                    uid=uid,
                    name=name,
                    method=tag,
                    iteration=it.get("step", ii),
                    frame=label,
                    n=len(dt),
                    code=code,
                    accepted=int(ii == len(items) - 1 and why == "ok"),
                    result=why,
                    lb=bounds[0] if code == 1 else None,
                    **diagnostic_row,
                )
            )
            if code in (-1, 0) and w[ENTITY] != -10:
                offset = dt[: int(w[SEG])].sum()
                events.append(
                    dict(
                        frame=label,
                        id=int(w[ENTITY]),
                        seg=int(w[SEG]),
                        lo=w[L] + offset,
                        hi=w[H] + offset,
                        time=w[TIME] + offset,
                        d=w[0],
                        bx=w[BX],
                        by=w[BY],
                        ox=w[OX],
                        oy=w[OY],
                        nx=w[NX],
                        ny=w[NY],
                        yaw=w[YAW],
                        type="violation" if code == 0 else "pending",
                    )
                )
            if "h" in it:
                h = it["h"]
                jac = adjoint(h, control(dt), s.radius)
                curves[label + "_jac"] = jac
                curves[label + "_events"] = h
            traj[label] = sample(c, dt, 60)

    state("initial", [dict(c=initial, t=t)], "input")
    methods = dict(
        point_region=["C6", "base"],
        feedback=["base", "paired"],
        row_only=["B2", "base"],
        solid_only=["base"],
        insert_win=["base", "bridge"],
        insert_loss=["base", "bridge"],
        stopped=["net1101", "bridge"],
        portal=["base"],
        fixed=["base"],
        narrow=["bridge", "walls"],
        lift=["walls", "screen"],
        exchange=["proxy", "proxy_cut"],
    )
    for k in methods[case]:
        path = []
        if k in ("C6", "B2"):
            seq = []
            r, c = legacy.repair(sc, k, np.inf, 8, trace=seq)
            if c is not None:
                why, lo, hi, count = certify(g, b, c, t)
                if why == "ok":
                    why, _ = audit(g, sc, c)
                path = (
                    [dict(c=initial, t=t)] + [dict(c=e[1].c, t=t) for e in seq]
                    if seq
                    else [dict(c=c, t=t, step=r["steps"])]
                )
                r["reason"] = why if why == "ok" else "area_" + why
        elif k == "net1101":
            r, c = execute(g, sc, k, cap=np.inf, trace=path)
        elif k == "walls":
            r, c = run_one(g, sc, k, cap=np.inf, trace=path)
        elif k == "screen":
            z = {}
            r, c = pipeline(g, sc, k, cap=1000.0, trace=path, record=z)
            if not path and z:
                path = [dict(c=c, t=z["durations"])]
            if path:
                path[-1]["step"] = r["steps"] + int(r["repair_front"])
        elif k in ("proxy", "proxy_cut"):
            r, c = cross(g, sc, k, cap=np.inf, trace=path)
        elif k == "paired":
            r, c = repair(g, sc, cfg(k, cap=np.inf), trace=path)
        else:
            r, c = plan(g, sc, cfg("fast_" + k, cap=np.inf), trace=path)
        if not path:
            path = [dict(c=initial, t=t)]
        for e in path:
            e.setdefault("t", t)
        assert c is not None or r["reason"] != "ok"
        state(k, path, r["reason"])
    dest = OUT / "cases" / case
    write(dest / "trace.csv", records)
    if events:
        write(dest / "cuts.csv", events)
    dump(
        dest / "case.json",
        dict(
            uid=uid,
            name=name,
            case=case,
            source="frozen.csv",
            method="uncapped numerical replay, not a timed success",
            count=entry["count"],
            initial_sha=hashlib.sha256(
                name.encode() + q.tobytes() + t.tobytes() + o.tobytes()
            ).hexdigest(),
        ),
    )
    # Do not redistribute full public maps. Read the referenced input for plots.
    dest.mkdir(exist_ok=True, parents=True)
    output = io.BytesIO()
    np.savez_compressed(output, **curves)
    atomic(dest / "trace.npz", output.getvalue())
    print(
        case,
        uid,
        entry["count"],
        [(e["frame"], e["result"]) for e in records if e["accepted"]],
        flush=True,
    )
    return records


if __name__ == "__main__":
    pin()
    check_lock()
    legacy.warm()
    r = select()
    if len(sys.argv) > 1:
        r = [e for e in r if e["kind"] in sys.argv[1:]]
    write(
        OUT / "cases" / ("selection.csv" if len(sys.argv) == 1 else "single.csv"),
        [row for e in r for row in replay(e)],
    )
