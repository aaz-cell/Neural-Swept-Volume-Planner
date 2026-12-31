"""Third checker for the rest-to-rest alternate front end. No calls to the
native planner, its Taylor certificate, or MF10's temporal sampler. Uses the
chord error of each swept edge on a monotone progress interval.
"""

from protocol import *
import shapely as sh


def clearance(grid, geom):
    lo = sh.bounds(geom)
    d = np.minimum(lo[:, :2], grid.size - lo[:, 2:]).min(1)
    if len(grid.ij):
        x, v = grid.tree.query_nearest(geom, return_distance=True, all_matches=False)
        assert len(x[0]) == len(geom) and len(np.unique(x[0])) == len(geom)
        d[x[0]] = np.minimum(d[x[0]], v - (grid.r / 2 if grid.discs else 0.0))
    if not np.isfinite(d).all():
        raise ValueError("invalid geometry")
    return d


def vertices(g, body, p):
    a = p[:, 2] - g.origin[2]
    co = np.cos(a)
    si = np.sin(a)
    B = np.stack((co, -si, si, co), axis=1).reshape(-1, 2, 2)
    return body @ B.transpose(0, 2, 1) + g.local(p[:, :2])[:, None, :]


def check(g, body, c, t, ep, depth=17):
    if not np.isfinite(c).all() or len(t) < 1 or not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError("invalid plan")
    assert c.shape == (len(t), 6, 3)
    power = c * t[:, None, None] ** np.arange(6)[None, :, None]
    # Reconstruct the exact nominal curve from the start and cubic term.
    # Sum of power-coefficient norms bounds discrepancy everywhere on [0,1].
    p = power[:, 0]
    v = 0.1 * power[:, 3]
    R = np.max(np.linalg.norm(body, axis=1))
    resid = power[:, 1:].copy()
    resid[:, 2:] -= np.array([10.0, -15.0, 6.0])[None, :, None] * v[:, None, :]
    bound = (np.linalg.norm(resid[:, :, :2], axis=2) + R * abs(resid[:, :, 2])).sum(
        1
    ) + 3.0e-8
    assert np.max(bound) < 1e-6
    ends = np.vstack((p[0], power[-1].sum(0)))
    assert (
        np.max(abs(ends[:, :2] - ep[:, :2])) < 1.0e-7
        and np.max(abs(np.exp(1j * (ends[:, 2] - ep[:, 2])) - 1)) < 1.0e-7
    )
    mismatch = 0.0
    for a in range(3):
        factor = np.ones(6)
        for j in range(a):
            factor *= np.arange(6) - j
        b = power * factor[None, :, None] / t[:, None, None] ** a
        e = b.sum(1)
        u = b[:, a]
        mismatch = max(mismatch, np.max(abs(e[:-1] - u[1:]), initial=0.0))
        if a:
            mismatch = max(mismatch, max(abs(u[0])), max(abs(e[-1])))
    assert mismatch < 1.0e-7
    # Check continuous dynamic extrema of the rest profile; include residuals.
    ratios = []
    for j, T in [(1, 1.875), (2, 10 / np.sqrt(3.0))]:
        k = np.arange(1, 6)
        h = k if j == 1 else k * (k - 1)
        for r, D in enumerate([(1.25, 1.55), (2.1, 4.5)]):
            main = np.linalg.norm(v[:, :2], axis=-1) if not r else abs(v[:, 2])
            err = (
                np.linalg.norm(resid[:, :, :2], axis=-1)
                if not r
                else abs(resid[:, :, 2])
            )
            ratios.append(max(((T * main + err @ h) / t**j + 1.0e-9) / D[j - 1]))
    assert max(ratios) < 1.0
    lo = np.inf
    calls = 0
    arcs = 0
    left = p
    right = p + v
    for d in range(depth + 1):
        x = vertices(g, body, left)
        y = vertices(g, body, right)
        pts = np.concatenate([x, y], axis=1)
        pad = bound + R * np.square(left[:, 2] - right[:, 2]) / 8
        val = clearance(g, sh.convex_hull(sh.multipoints(pts))) - pad
        calls += len(left)
        near = val < SAFE
        if near.any():
            # Initial interiors plus the swept boundary suffice to rule out
            # containment at a later time. Enclose the ruled chord of EACH edge.
            a = x[near]
            b = y[near]
            box = np.stack((a, b, np.roll(a, 1, axis=1), np.roll(b, 1, axis=1)), axis=2)
            solids = sh.convex_hull(sh.multipoints(box.reshape(-1, 4, 2)))
            edges = clearance(g, solids).reshape(len(a), len(body)).min(1)
            start = clearance(g, sh.polygons(a))
            val[near] = np.minimum(edges, start) - pad[near]
            calls += len(a) + len(solids)
            arcs += len(a)
        ok = val >= SAFE
        lo = min(lo, val[ok].min(initial=np.inf))
        if ok.all():
            return dict(
                code="proved",
                lower=lo,
                checked=calls,
                levels=d,
                n=len(t),
                arcs=arcs,
                join=mismatch,
                upper_dynamic=max(ratios),
            )
        mid = (left[~ok] + right[~ok]) * 0.5
        witness = clearance(g, sh.polygons(vertices(g, body, mid)))
        calls += len(mid)
        if np.any(witness + bound[~ok] < SAFE):
            return dict(code="witness", checked=calls)
        if len(mid) > 50000:
            break
        left, right = np.vstack((left[~ok], mid)), np.vstack((mid, right[~ok]))
        bound = np.tile(bound[~ok], 2)
    return dict(code="unresolved", checked=calls)


def test():
    from front11 import profile

    # Rectangle with identical valid start/end orientation separated by pi.
    # A small cell touched exclusively by the middle of the turn.
    a = np.zeros((60, 60), bool)
    a[40, 30] = 1
    g = Grid(a, 0.05).setup()
    b = partition("long")[0]
    p = np.array([[1.5, 1.5, 0.0], [1.5, 1.5, np.pi]])
    c, t = profile(p)
    assert min(g.distances(b, p)) > SAFE
    assert check(g, b, c, t, p)["code"] == "witness"
    assert check(g, b, c, t, p, depth=0)["code"] == "witness"
    a[:] = False
    a[43, 30] = 1
    g = Grid(a, 0.05).setup()
    d = check(g, b, c, t, p)
    assert d["code"] == "witness"
    a[:] = False
    a[46, 30] = 1
    g = Grid(a, 0.05).setup()
    assert check(g, b, c, t, p, depth=0)["code"] == "unresolved"
    assert check(g, b, c, t, p)["code"] == "proved"
    # A small rectangle in the notch, inside the convex hull, must not
    # become an obstacle through convexification during the final replay.
    g = Grid(np.zeros((150, 150), bool), 0.02)
    g.a[75, 75] = True
    g.setup()
    p = np.array([[1.50, 1.40, 0.0], [1.48, 1.41, 0.0]])
    c, t = profile(p)
    d = check(g, partition("U")[0], c, t, p)
    assert d["code"] == "proved" and d["arcs"] > 0, d
    print(
        "rest profile independent sweep: hidden rotation, undecided and concave clearance checks OK"
    )


def rerun(split):
    from bracket11 import scenes

    tag = "joint_" + split
    root = OUT / tag
    table = OUT / "replay" / tag
    v = read(OUT / (tag + ".csv"))
    expected = {r["uid"]: [] for r in v}
    for row in v:
        expected[row["uid"]].append(row)
    out = []
    for idx, g, parts in scenes(split):
        file = table / f"{idx}.csv"
        if not file.exists():
            rows = []
            with np.load(root / f"accepted_{idx}.npz", allow_pickle=False) as store:
                for m, task in parts:
                    ep = np.c_[
                        g.world(np.array(task[1:3])),
                        np.full(2, np.pi / 2 if g.discs else g.origin[2]),
                    ]
                    body = partition(m["name"])[0]
                    bound = clearance(g, sh.polygons(vertices(g, body, ep))).min()
                    assert (bound < SAFE) == (m["front"] == "endpoint"), m["uid"]
                    for r in expected[m["uid"]]:
                        if r["success"] != "1":
                            continue
                        c = store[r["record"] + "_c"]
                        t = store[r["record"] + "_t"]
                        assert (
                            r["coef_sha"]
                            == hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        )
                        st = time.perf_counter()
                        diag = check(g, body, c, t, ep)
                        rows.append(
                            dict(
                                uid=m["uid"],
                                method=r["method"],
                                dataset=m["dataset"],
                                name=m["name"],
                                map=m["map"],
                                sha=r["coef_sha"],
                                ms=1000 * (time.perf_counter() - st),
                                **diag,
                            )
                        )
            write(file, rows)
        out.extend(read(file))
        if idx % 40 == 0:
            print(idx, len(out), flush=True)
    target = {(r["uid"], r["method"], r["coef_sha"]) for r in v if r["success"] == "1"}
    assert target == {(r["uid"], r["method"], r["sha"]) for r in out} and len(
        target
    ) == len(out)
    write(OUT / f"interval_{split}.csv", out)
    print(split, len(out), collections.Counter(r["code"] for r in out))
    assert all(x["code"] == "proved" for x in out)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    for x in sys.argv[1:]:
        rerun(x)
