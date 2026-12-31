"""Three exact finite visibility optimizers; each is covered by the same final gate."""

from solid11 import *

native = define("reduce11", I, P, P, I, I, I, D, P, P)


def shorten(s, p, mode="shortcut", cap=500.0, h=8):
    p = arr(p)
    assert p.shape[1:] == (3,)
    method = {"densepath": 0, "prefixpath": 1, "shortcut": 2}[mode]
    ix = np.empty(len(p), np.int32)
    info = np.zeros(4)
    count = native(
        s.handle, ptr(p), len(p), h, method, 0.001 * max(cap, 0.0), ptr(ix), ptr(info)
    )
    if count == -2:
        raise ValueError("invalid shortcut input")
    if count < 0:
        return p, dict(fallback=1, priced=info[0], blocked=info[1])
    ids = ix[:count][::-1]
    assert ids[0] == 0 and ids[-1] == len(p) - 1 and np.min(np.diff(ids)) >= 1
    return p[ids], dict(
        priced=info[0],
        blocked=info[1],
        passes=info[2],
        predicted_duration=info[3],
        edges_saved=len(p) - len(ids),
    )


def check():
    from front11 import profile, compact, search_front
    from route11 import full_audit
    from solid_data11 import collection, arena

    results = []
    for m, _ in collection("pilot", 300, False):
        if m["front"] == "endpoint":
            continue
        g, task, n, f = arena("pilot", m["map"])
        s = Solid(partition(n)[0], g, gate=2)
        yaw = np.pi / 2 if g.discs else g.origin[2]
        code, p, _ = search_front(s, task, yaw, 1, 8, 500.0)
        if code <= 0:
            continue
        p = compact(p)
        ep = p[[0, -1]]
        prev = None
        for mode in ["densepath", "prefixpath", "shortcut"]:
            s.clear()
            a, r = shorten(s, p, mode)
            if prev is not None:
                assert np.array_equal(prev, a)
            prev = a
            c, t = profile(a)
            assert abs(r["predicted_duration"] - t.sum()) < 1e-7
            assert full_audit(g, s.body, c, t, ep)[0] == "ok"
            results.append(
                dict(uid=m["uid"], n=len(p), mode=mode, pairs=s.counts()["pairs"], **r)
            )
    write(OUT / "edge_checks.csv", results)
    for mode, a in group(results, "mode").items():
        print(
            mode, len(a), sum(v["priced"] for v in a), sum(v["edges_saved"] for v in a)
        )


if __name__ == "__main__":
    check()
