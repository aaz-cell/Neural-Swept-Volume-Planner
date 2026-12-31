"""MF10 fixed route first. Two ways of partitioning true unsafe support intervals."""

from repair11 import *
from hull11 import audit_hulls
from scipy.ndimage import distance_transform_edt


def prepare(job):
    d, f, name = job
    grid, tasks = old.dataset(d, f)
    grid.setup()
    grid.front = np.ascontiguousarray(
        distance_transform_edt(~grid.a) * grid.r < (0.30 if d == "barn" else 0.21),
        np.uint8,
    )
    return grid, tasks


def path10(grid, task):
    idx, a, b, _ = task
    yaw = np.pi / 2 if grid.discs else grid.origin[2]
    endpoints = np.c_[grid.world(np.array([a, b])), [yaw, yaw]]
    arr = grid.front
    path = np.empty(arr.size, np.int32)
    m = old.search(
        arr.ctypes.data,
        *arr.shape,
        *[int(np.ravel_multi_index(x, arr.shape)) for x in [a, b]],
        path.ctypes.data
    )
    if m < 2:
        return None, None
    ij = np.array(np.unravel_index(path[:m][::-1], arr.shape)).T
    points = grid.world(ij)
    points[[0, -1]] = endpoints[:, :2]
    return points, endpoints


def fit10(grid, points, endpoints):
    u = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    knots = np.linspace(
        0, u[-1], max(7, int(np.ceil(u[-1] / max(0.48, 1.65 * grid.r))) + 1)
    )
    pos = np.stack([np.interp(knots, u, v) for v in points.T], 1)
    v = np.gradient(pos, axis=0)
    angle = np.unwrap(
        np.r_[endpoints[0, 2], np.arctan2(v[1:-1, 1], v[1:-1, 0]), endpoints[1, 2]]
    )
    q = np.c_[pos, angle]
    n = len(q) - 1
    chunks = np.array_split(np.arange(n), int(np.ceil(n / 12)))
    t = np.full(n, 3.8 if grid.r > 0.5 else 2.6)
    c = np.concatenate([coeff(q[r[0] : r[-1] + 2], t[r]) for r in chunks])
    return q, t, c, chunks


def classify(s, c, t):
    # Check each temporal segment independently. Avoid a long tail of unresolved
    # cells when another segment exhausts a per-block node count.
    out = []
    for j in range(0, len(t), 12):
        out.append(s.check(c[j : j + 12], t[j : j + 12], all_segments=True)[3])
    return np.concatenate(out)


def spans11(valid, anchor, max_segments=28):
    # The same contact may straddle an internal knot. Merge overlapping supports
    # before splitting long chains, and only partition at safe anchor poses.
    n = len(valid)
    ids = np.flatnonzero(~valid)
    if not len(ids):
        return []
    parts = []
    for idx in ids:
        l = max(0, idx - 1)
        r = min(n, idx + 2)
        while l > 0 and not anchor[l]:
            l -= 1
        while r < n and not anchor[r]:
            r += 1
        if parts and parts[-1][1] >= l:
            parts[-1][1] = r
        else:
            parts.append([l, r])
    out = []
    for l, r in parts:
        while r - l > max_segments:
            cuts = np.flatnonzero(anchor[l + 3 : l + max_segments + 1]) + l + 3
            if not len(cuts):
                break
            mid = cuts[-1]
            if r - mid < 2:
                if len(cuts) == 1:
                    break
                mid = cuts[-2]
            out.append((l, int(mid)))
            l = int(mid)
        out.append((l, r))
    return out


def block(s, c, t, conf, end, start, stat, trace=None):
    # clamped increments on top of the current piecewise quintics. Base PVA
    # may be nonzero. Rejected trials are never written to the caller.
    J = control(t)
    z = c
    for j in range(conf.steps + 1):
        if ms(start) > end:
            return None, "timeout"
        if j > 0:
            tic = now()
            state, w, _, _ = s.check(z, t)
            stat["area_ms"] += ms(tic)
            stat["area_checks"] += 1
            if state == 1:
                if dynamic_ok(metrics(z, t)):
                    return z, "ok"
                return None, "dynamics"
            if state == -2:
                return None, "invalid"
            if j == conf.steps:
                return None, "unresolved" if state < 0 else "witness"
        tic = now()
        h = contacts(
            s, z, t, conf.band, conf.bins, conf.neighbors, conf.refine, conf.merge
        )
        stat["events_ms"] += ms(tic)
        if j and state != 1 and w[ENTITY] != -10:
            h = np.vstack((h, w))
        elif not len(h):
            state, w, _, _ = s.check(z, t)
            if state == 1:
                return z, "ok"
            if w[ENTITY] == -10:
                return None, "unresolved"
            h = w[None]
        tic = now()
        z, m = step(z, t, J, s, h, conf, j=j)
        stat["qp_ms"] += ms(tic)
        stat["steps"] += 1
        stat["active"] += m["active"]
        stat["constraints"] += len(h)
        if trace is not None:
            trace.append(z.copy())
    return None, "witness"


class AxialMap:
    # Explicit opt-in. Historical plain Grid jobs keep their original GEOS path.
    def __init__(self, grid):
        self.grid = grid

    def __getattr__(self, k):
        return getattr(self.grid, k)


def full_audit(g, body, c, t, ep):
    # A Shapely/GEOS complete replay on each union of a few piecewise domains.
    # A per-segment certificate is sufficient for the entire finite union.
    j = joints(c, t)
    if np.max(abs(j[0, :-1] - j[1, 1:]), initial=0.0) >= 1e-7:
        return "join", None
    for pv, pt in zip([j[1, 0], j[0, -1]], ep):
        if (
            np.max(abs(pv[1:])) >= 1e-7
            or np.max(abs(pv[0, :2] - pt[:2])) >= 1e-7
            or abs(np.exp(1j * (pv[0, 2] - pt[2])) - 1) >= 1e-7
        ):
            return "endpoint", None
    metric = metrics(c, t)
    if not dynamic_ok(metric):
        return "dynamics", None
    if isinstance(g, AxialMap):
        from dyadic11 import verify, tube

        if tube != "axial":
            raise RuntimeError("axial library required")
        proof = verify(g.grid, body, c, t)
        if proof["code"] != 1:
            return proof["status"], None
        metric.update(lower=SAFE, **{"integer_" + k: v for k, v in proof.items()})
        return "ok", metric
    if os.getenv("FULL_AUDIT", "hull") == "hull":
        why, lo, hi, calls, extra = audit_hulls(g, body, c, t)
        if why != "ok":
            return why, None
        metric.update(clearance=hi, lower=lo, geos_calls=calls, repeat_segments=extra)
        return "ok", metric
    lo = hi = 1e20
    calls = 0
    for j in range(0, len(t), 96):
        why, l, u, cnt = certify(g, body, c[j : j + 96], t[j : j + 96])
        if why == "unresolved":
            for k in range(j, min(len(t), j + 96), 12):
                why, l2, u2, c2 = certify(g, body, c[k : k + 12], t[k : k + 12])
                if why != "ok":
                    return why, None
                lo = min(lo, l2)
                hi = min(hi, u2)
                calls += c2
            continue
        if why != "ok":
            return why, None
        lo = min(lo, l)
        hi = min(hi, u)
        calls += cnt
    metric.update(clearance=hi, lower=lo, geos_calls=calls)
    return "ok", metric


def finish(s, g, c, t, ep, stat, reason, start, cap, record=None):
    if reason == "ok":
        tic = now()
        if not dynamic_ok(metrics(c, t)):
            reason = "dynamics"
        elif not np.all(classify(s, c, t) == 1):
            reason = "final_gate"
        stat["verify_ms"] += ms(tic)
    counts = s.counts()
    elapsed = ms(start)
    if elapsed > cap:
        reason = "timeout"
    stat = dict(stat)
    stat.update(
        dict(
            reason=reason,
            success=int(reason == "ok"),
            ms=elapsed,
            queries=counts["pairs"],
            audit_ms=0.0,
            wrong=0,
            **counts
        )
    )
    if reason == "ok":
        tic = now()
        w, v = full_audit(g, s.body, c, t, ep)
        stat["audit_ms"] = ms(tic)
        if w != "ok":
            stat["reason"] = "audit_" + w
            stat["wrong"] = int(w == "witness")
            stat["success"] = 0
        else:
            for k, x in v.items():
                stat[k] = x
            if record is not None:
                record.update(c=c, t=t)
    return dict(stat)


def multiroute(g, task, name, method="patch", cap=500, record=None):
    start = now()
    s = Solid(partition(name)[0], g)
    stat = collections.Counter()
    stat["attempts"] = 0
    pts, ep = path10(g, task)
    if pts is None:
        return dict(reason="front", success=0, ms=ms(start), audit_ms=0, wrong=0)
    stat["front_ms"] = ms(start)
    q, t, c, chunks = fit10(g, pts, ep)
    stat["fit_ms"] = ms(start) - stat["front_ms"]
    stat["n"] = len(t)
    if record is not None:
        record.update(q=q, initial=c.copy(), chunks=chunks)
    tic = now()
    mask = classify(s, c, t) == 1
    stat["locate_ms"] = ms(tic)
    stat["bad_segments"] = int((~mask).sum())
    stat["bad_chunks"] = sum(not mask[r].all() for r in chunks)
    stat["direct"] = int(mask.all())
    if method == "locked":
        ranges = [(int(r[0]), int(r[-1] + 1)) for r in chunks if not mask[r].all()]
    else:
        anchor = s.query(q, 0.10)[:, DIST] >= SAFE
        ranges = spans11(mask, anchor)
    stat["windows"] = len(ranges)
    stat["solved"] = 0
    stat["steps"] = 0
    conf = cfg("pending")
    why = "ok"
    for l, r in ranges:
        if ms(start) > cap:
            why = "timeout"
            break
        if r - l > 100:
            why = "support_limit"
            break
        if s.query(q[[l, r]], 0.10)[:, DIST].min() < SAFE:
            why = "fixed_join"
            break
        stat["attempts"] += 1
        z, why = block(s, c[l:r], t[l:r], conf, cap, start, stat)
        if z is None and method == "expand" and why != "timeout":
            stat["expansions"] += 1
            l = max(0, l - 4)
            r = min(len(t), r + 4)
            while l and s.query(c[l, 0], 0.10)[0, 0] < SAFE:
                l -= 1
            while r < len(t) and s.query(c[r, 0], 0.10)[0, 0] < SAFE:
                r += 1
            if r - l > 100:
                why = "support_limit"
                break
            z, why = block(s, c[l:r], t[l:r], replace(conf, steps=12), cap, start, stat)
        if z is None:
            break
        c[l:r] = z
        stat["solved"] += 1
    return finish(s, g, c, t, ep, stat, why, start, cap, record)
