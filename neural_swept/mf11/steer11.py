"""Diagnostic coupled-motion recovery. Do not add isolated successes to a timed protocol."""

from front11 import *
from flow11 import limits

steer = ct.CDLL(str(OUT / "steer11.so")).steer11
steer.argtypes = [P] + [I] * 7 + [D, D, P, I, P]
steer.restype = I


def attempt(g, task, name, f=4, k=16, together=True, cap=500.0, record=None):
    start = now()
    ep = np.c_[g.world(np.array(task[1:3])), np.full(2, g.origin[2])]
    s = Solid(partition(name)[0], g, gate=2)
    r = collections.Counter()
    if s.query(ep, 0.1)[:, 0].min() < SAFE:
        return finish(s, g, None, None, ep, r, "endpoint", start, cap)
    z = np.empty((65536, 3))
    info = np.zeros(3)
    code = steer(
        s.handle,
        *task[1],
        *task[2],
        f,
        k,
        int(together),
        max(0.0, cap - ms(start)) * 0.001,
        1.7,
        ptr(z),
        len(z),
        ptr(info),
    )
    r.update(
        expanded=int(info[0]),
        tested=int(info[1]),
        templates=int(info[2]),
        found=code,
        front_ms=ms(start),
    )
    if code <= 0:
        return finish(
            s,
            g,
            None,
            None,
            ep,
            r,
            {-1: "timeout", -2: "limit", 0: "front"}[code],
            start,
            cap,
        )
    p = z[:code].copy()
    p[:, 2] = np.unwrap(p[:, 2])
    assert np.allclose(p[[0, -1], :2], ep[:, :2], atol=1.0e-9)
    d = np.abs(np.diff(p, axis=0))
    r["mixed_edges"] = np.sum(
        (d[:, 2] > 1.0e-9) & ((d[:, 0] + d[:, 1]) > 1.0e-9)
    ).item()
    if not together:
        assert r["mixed_edges"] == 0
    p = compact(p)
    c, t = profile(p)
    r.update(n=len(t), fit_ms=ms(start) - r["front_ms"])
    if np.any(limits(c, t)[0] != 1):
        return finish(s, g, None, None, ep, r, "bounds", start, cap)
    return finish(s, g, c, t, ep, r, "ok", start, cap, record)


def test():
    rng = np.random.default_rng(113014)
    rows = []
    for i in range(48):
        a = rng.uniform(size=(14, 18)) < rng.uniform(0.13, 0.38)
        a[2:5, 2:5] = False
        a[-5:-2, -5:-2] = False
        task = (i, [3, 3], [10, 14], 0.0)
        name = ["L", "U", "long", "rect"][i % 4]
        g = Grid(a, 1.0, [-1.3, 1.8, 2 * np.pi * rng.random()]).setup()
        for together in [False, True]:
            record = {}
            r = attempt(
                g, task, name, 2 + i % 3, 8 if i % 2 else 16, together, 2000.0, record
            )
            if r["success"]:
                assert (
                    r["reason"] == "ok"
                    and r["audit_ms"]
                    and r["lower"] >= SAFE
                    and "t" in record
                )
            assert r["reason"] in ("ok", "front"), r
            rows.append(dict(name=name, map=i, together=int(together), **r))
    print(
        "test",
        len(rows),
        sum(r["success"] for r in rows),
        "mixed",
        sum(r.get("mixed_edges", 0) for r in rows),
    )
    write(OUT / "steer_random.csv", rows)


def difficult(f, k, cap):
    pin()
    # A failure census only. No adaptation of any policy on these examples.
    neg = {
        r["uid"]
        for tag in ("route_topology", "atlas_24_128", "atlas_48_256", "atlas_96_512")
        for r in read(OUT / (tag + ".csv"))
        if r["blocked"] == "1"
    }
    todo = {
        r["uid"]
        for r in read(OUT / "route_front.csv")
        if r["method"] == "turn" and r["reason"] == "front" and r["uid"] not in neg
    }
    print("unresolved", len(todo), flush=True)
    rows = []
    for j in old.spec():
        if not any(uid.startswith(f"{j[0]}.{j[1]}.") for uid in todo):
            continue
        g, tasks = prepare(j)
        for (m, _), task in zip(original(j), tasks):
            if key(m) not in todo:
                continue
            for together in np.random.default_rng(11 + int(m["id"])).permutation(
                [True, False]
            ):
                rec = {}
                r = attempt(g, task, m["name"], f, k, together, float(cap), rec)
                rows.append(
                    dict(
                        uid=key(m),
                        name=m["name"],
                        dataset=j[0],
                        map=j[1],
                        method="mixed" if together else "separate",
                        phase=f,
                        angles=k,
                        cap=cap,
                        **r,
                    )
                )
                print(
                    m["id"],
                    together,
                    r["reason"],
                    round(r["ms"], 2),
                    r["expanded"],
                    flush=True,
                )
                if r["success"]:
                    out = io.BytesIO()
                    np.savez_compressed(out, **rec)
                    atomic(
                        OUT
                        / "positive_routes"
                        / f"{key(m)}_{f}_{k}_{int(together)}.npz",
                        out.getvalue(),
                    )
    assert len(rows) == len(todo) * 2
    write(OUT / f"steer_{f}_{k}_{cap}.csv", rows)
    print(collections.Counter((x["method"], x["reason"]) for x in rows))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        difficult(*map(int, sys.argv[1:]))
