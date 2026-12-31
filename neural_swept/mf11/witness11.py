"""Certificate of a *subset* of violating times. This API has no authority to release a curve.

The recursive verifier returns a time and the cell in which the witness
was found. In general most of that cell is NOT known to be in violation.
This routine additionally returns a smaller, guaranteed violating interval.
The gradient is with respect to normalized internal MINCO knot increments.
"""

from solid11 import *


def certified_violation(s, c, t, depth=11, guard=1.0e-7):
    if not np.isfinite(guard) or guard < 1e-8:
        raise ValueError("need a positive numeric margin")
    status, h, bounds, _ = s.check(c, t, depth)
    if status == 1:
        return dict(status="clear", lower=float(bounds[0]))
    if status != 0:
        return dict(status="unresolved", code=int(status))
    i = int(h[SEG])
    D = float(t[i])
    offset = t[:i].sum()
    d = max(0.0, float(h[DIST]))
    b = bern(c[i : i + 1], t[i : i + 1])[0]
    dv = 5 * np.diff(b, axis=0) / D
    M = np.max(np.linalg.norm(dv[:, :2], axis=1) + s.radius * abs(dv[:, 2]))
    assert np.isfinite(M) and d < SAFE and h[ENTITY] != -10
    if d + guard >= SAFE:
        w = 0.0
    elif M < 1.0e-15:
        w = D if d + D * M + guard < SAFE else 0.0
    else:
        w = 0.995 * (SAFE - d - guard) / M
    l = max(0.0, h[TIME] - w)
    u = min(D, h[TIME] + w)
    upper = d + M * max(h[TIME] - l, u - h[TIME])
    jac = adjoint(h[None], control(t), s.radius)[0] if len(t) > 1 else np.empty(0)
    return dict(
        status="interval" if u > l else "instant",
        segment=i,
        entity=int(h[ENTITY]),
        bracket_left=h[L] + offset,
        bracket_right=h[H] + offset,
        time=h[TIME] + offset,
        local_left=l,
        local_right=u,
        left=l + offset,
        right=u + offset,
        speed_bound=M,
        exact_unsigned=d,
        optimizer_response=h[DIST],
        upper=upper,
        width=u - l,
        normal=h[NX : NY + 1],
        robot=h[BX : BY + 1],
        obstacle=h[OX : OY + 1],
        yaw=h[YAW],
        G=jac,
        support=np.where(np.linalg.norm(jac.reshape(-1, 3), axis=1) > 1e-12)[0] + 1,
    )


def test():
    from cases11 import lookup

    rows = []
    arrays = {}
    for p in sorted((OUT / "cases").glob("*/case.json")):
        uid = json.loads(p.read_text())["uid"]
        g, m, sc = lookup(uid)
        name = sc[0]
        b = partition(name)[0]
        s = Solid(b, g, gate=1)
        with np.load(p.parent / "trace.npz", allow_pickle=False) as z:
            for meta in read(p.parent / "trace.csv"):
                f = meta["frame"]
                c = z[f + "_c"]
                t = z[f + "_t"]
                a = certified_violation(s, c, t)
                row = dict(uid=uid, case=p.parent.name, frame=f)
                if a["status"] in ("interval", "instant"):
                    i = a["segment"]
                    ts = np.linspace(a["local_left"], a["local_right"], 17)
                    q = basis(ts) @ c[i]
                    d = np.maximum(0.0, g.distances(b, q))
                    assert d.max() < SAFE + 1e-9 and d.max() <= a["upper"] + 1e-8
                    assert (
                        abs(d[8] - a["exact_unsigned"]) < 1e-8
                        or a["local_left"] == 0
                        or a["local_right"] == t[i]
                    )
                    if a["status"] == "interval":
                        assert a["upper"] < SAFE
                    key = f"{p.parent.name}_{f}"
                    arrays[key] = a.pop("G")
                    row.update(max_check=d.max(), jacobian=key)
                    for k in ("normal", "obstacle", "robot", "support"):
                        row[k] = json.dumps(a.pop(k).tolist())
                rows.append(dict(row, **a))
    assert rows
    write(OUT / "cases" / "violation_intervals.csv", rows)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    atomic(OUT / "cases" / "witness_G.npz", buf.getvalue())
    print(
        "Saved diagnostic rows",
        len(rows),
        collections.Counter(x["status"] for x in rows),
    )
    intervals = [x for x in rows if x["status"] == "interval"]
    print(
        "Widths min/median/max in seconds",
        np.percentile([x["width"] for x in intervals], [0, 50, 100]),
    )


if __name__ == "__main__":
    test()
