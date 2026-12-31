"""Fine-grid front end. Benchmark against the original turn on unchanged tasks."""

from front11 import *
from flow11 import limits
from portal11 import screen
from portfolio11 import iterator
from trial11 import check_lock
import io

raster = ct.CDLL(str(OUT / "raster11.so"))
search = raster.raster11
search.argtypes = [P] + [I] * 5 + [D, I, P, I, D, P]
search.restype = I
compare = raster.raster_test11
compare.argtypes = [P, P, I, I, D, P]
compare.restype = I


def check():
    from confirm11 import shapes

    shapes()
    pin()
    rng = np.random.default_rng(113800)
    rows = []
    winner = 0
    for j in range(32):
        shape = ["rect", "chisel11", "recess11", "long", "U", "L", "hook", "circle"][
            j % 8
        ]
        body = partition(shape)[0]
        occ = rng.random((48, 135)) < rng.uniform(0.001, 0.035)
        g = Grid(
            occ, [0.045, 0.11, 0.05, 0.16][j // 8 % 4], [-0.4, 0.27, j * 0.53]
        ).setup()
        f = Solid(body, g, gate=2)
        k = 8
        a = np.ascontiguousarray(
            rng.integers((0, 0, 0, 0), (48, 135, 8, 10), size=(480, 4)), np.int32
        )
        result = np.empty((len(a), 2), np.int32)
        rc = compare(f.handle, ptr(a), len(a), k, g.origin[2], ptr(result))
        assert rc == 0, rc
        y, x, theta, n = a.T
        pos = np.c_[g.world(a[:, :2]), g.origin[2] + theta * 2 * np.pi / k]
        off = np.array(
            [
                [0, 1],
                [0, -1],
                [1, 0],
                [-1, 0],
                [1, 1],
                [1, -1],
                [-1, 1],
                [-1, -1],
                [0, 0],
                [0, 0],
            ]
        )
        end = np.c_[
            g.world(a[:, :2] + off[n]),
            pos[:, 2] + ((n == 8).astype(int) - (n == 9).astype(int)) * 2 * np.pi / k,
        ]
        for i in np.flatnonzero((result[:, 0] == 1) & (result[:, 1] != 1)):
            bad = g.distances(body, np.linspace(pos[i], end[i], 129)).min()
            assert bad >= SAFE
        # All candidates are independently checked, including word and map boundaries.
        ix = result[:, 0] == 1
        if ix.any():
            c, t = profile(np.array([pos[ix][0], end[ix][0]]))
            d = end[ix] - pos[ix]
            curve = np.zeros((len(d), 6, 3))
            curve[:, 0] = pos[ix]
            curve[:, 3:] = np.array([10.0, -15.0, 6.0])[None, :, None] * d[:, None, :]
            why, lo, hi, count, _ = audit_hulls(g, body, curve, np.ones(len(d)))
            assert why == "ok", (j, why, lo, hi)
        rows.append(
            dict(
                test=j,
                shape=shape,
                n=len(a),
                open=int(ix.sum()),
                different=int(np.sum(result[:, 0] != result[:, 1])),
            )
        )
    print(
        "edges",
        sum(r["n"] for r in rows),
        "open",
        sum(r["open"] for r in rows),
        "different",
        sum(r["different"] for r in rows),
    )
    write(OUT / "raster_tests.csv", rows)


def plan(g, task, name, kind, cap=500.0, record=None, *, searcher=search, reducer=None):
    if kind == "turn":
        return replan(g, task, name, kind, cap, record)
    start = now()
    s = Solid(partition(name)[0], g, gate=2)
    r = collections.Counter()
    ep = np.c_[g.world(np.array(task[1:3])), np.full(2, g.origin[2])]
    if s.query(ep, 0.1)[:, DIST].min() < SAFE:
        return finish(s, g, None, None, ep, r, "endpoint", start, cap)
    if kind in ("port", "adaptive", "fine16", "fine24"):
        at = now()
        ok, stats = screen(s, ep)
        r.update(stats)
        r["portal_ms"] = ms(at)
        if ok == 0:
            return finish(s, g, None, None, ep, r, "disconnected", start, cap)
    z = np.empty((65536, 3))
    for k in (1, 16 if kind == "fine16" else 24 if kind == "fine24" else 8):
        if k > 1:
            r["turn_search"] = 1
        info = np.zeros(5)
        skip = 0 if kind in ("raster", "port", "fine16", "fine24") else 32
        left = cap - ms(start)
        if left <= 0:
            return finish(s, g, None, None, ep, r, "timeout", start, cap)
        code = searcher(
            s.handle,
            *task[1],
            *task[2],
            k,
            ep[0, 2],
            skip,
            ptr(z),
            len(z),
            left / 1000.0,
            ptr(info),
        )
        r.update(
            dict(
                zip(
                    ("expanded", "graph_edges", "stencils", "cells_tested", "words"),
                    map(int, info),
                )
            )
        )
        if code != 0:
            break
    if code < 2:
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
    r["front_ms"] = ms(start)
    p = z[:code][::-1].copy()
    p[:, 2] = np.unwrap(p[:, 2])
    p = compact(p)
    if reducer is not None:
        p, charges = reducer(s, p, max(0.0, cap - ms(start)))
        # Counter.update adds values, but a verifier can return textual statuses.
        for key, value in charges.items():
            r[key] = value
        if p is None:
            return finish(s, g, None, None, ep, r, "guard_refusal", start, cap)
    c, t = profile(p)
    if not (limits(c, t)[0] == 1).all():
        return finish(s, g, None, None, ep, r, "bounds", start, cap)
    r["fit_ms"] = ms(start) - r["front_ms"]
    return finish(s, g, c, t, ep, r, "ok", start, cap, record)


def run(tag, cap, methods):
    from run11 import summary

    check_lock()
    cpu = pin()
    root = OUT / tag
    f = root / "settings.json"
    config = dict(cpu=cpu, cap=cap, methods=methods)
    if f.exists():
        assert json.loads(f.read_text()) == config
    dump(f, config)
    data = []
    for j, g, values in iterator("ros2"):
        path = root / f"batch_{j}.csv"
        coll = root / f"accepted_{j}.npz"
        if not path.exists() or not coll.exists():
            out = []
            mem = {}
            for i, (m, task) in enumerate(values):
                for k in np.random.default_rng(1138001 + i + 71 * j).permutation(
                    methods
                ):
                    a = dict(
                        uid=m["uid"],
                        name=m["name"],
                        map=m["map"],
                        dataset=m["dataset"],
                        front=m["front"],
                        method=str(k),
                    )
                    if m["front"] == "endpoint":
                        a.update(success=0, reason="endpoint")
                    else:
                        sol = {}
                        a.update(plan(g, task, m["name"], str(k), cap, sol))
                        if a["success"]:
                            c, t = sol["c"], sol["t"]
                            lbl = f"{k}_{i}"
                            assert (
                                a["ms"] <= cap
                                and a["lower"] >= SAFE
                                and a["audit_ms"] > 0.0
                            )
                            mem[lbl + "_c"] = c
                            mem[lbl + "_t"] = t
                            a.update(
                                archive=coll.name,
                                record=lbl,
                                coef_sha=hashlib.sha256(
                                    c.tobytes() + t.tobytes()
                                ).hexdigest(),
                            )
                    out.append(a)
            blob = io.BytesIO()
            np.savez_compressed(blob, **mem)
            atomic(coll, blob.getvalue())
            write(path, out)
        data += read(path)
        print(j, len(data), flush=True)
    write(OUT / (tag + ".csv"), data)
    summary([v for v in data if v["front"] != "endpoint"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        run(sys.argv[1], float(sys.argv[2]), sys.argv[3:])
