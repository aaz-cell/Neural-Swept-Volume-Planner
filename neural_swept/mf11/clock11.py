"""One wall-clock reading from call to return for the full verified repair.

All online gates run inside the clock. Additional comparisons against archival
GEOS and any data written to disk happen only after this measurement. Return
no coefficients from the online API after a refusal or an overrun.
"""

from certified11 import protect, inputs, replay, check_lock
from review11 import Review
from verified11 import Plan
from repair11 import *
import shapely as sh


def dispatch(grid, sc, method, cap, *, accelerated=True):
    if (
        grid is None
        or not hasattr(grid, "tree")
        or grid.a.dtype != np.bool_
        or type(grid.discs) not in [bool, np.bool_]
    ):
        raise ValueError("Grid.setup() with static occupied cells is required")
    name, q, t, unused = sc
    t = arr(t)
    q = arr(q)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or t.min() <= 0
        or q.shape != (len(t) + 1, 3)
        or not np.isfinite(q).all()
    ):
        raise ValueError("finite support and positive times are required")
    if method not in ("base", "walls", "screen", "memo"):
        raise ValueError("unsupported candidate generator")
    b = partition(name)[0]
    if not sh.Polygon(b).is_valid:
        raise ValueError("invalid footprint")
    problem = (name, q, t, unused)
    gate = Review(grid) if accelerated else grid
    sol = {}
    r, c = protect(gate, problem, "triple_" + method, cap, record=sol)
    if accelerated:
        r.update(review_poses=gate.n, review_pairs=gate.pairs, review_cells=gate.cells)
    if c is None:
        return r, None
    if (
        r.get("wrong")
        or not r["success"]
        or min(r["lower"], r["area_lower"]) < SAFE
        or not r.get("dual_queries")
    ):
        raise AssertionError("candidate left the verification chain")
    return r, Plan(c, sol["durations"])


def timed(grid, sc, method="memo", cap=35.0, *, accelerated=True):
    start = now()
    r, plan = dispatch(grid, sc, method, cap, accelerated=accelerated)
    elapsed = ms(start)
    r.update(clock_inside=r["ms"], ms=elapsed, over=max(0.0, elapsed - cap))
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        return r, None
    return r, plan


def replay_candidate(grid, sc, r, plan):
    if plan is None:
        assert not r["success"]
        return
    # Unaccelerated MF10 additionally vetoes the logged result. Its answer
    # never changes any optimizer state nor initiates a candidate.
    name, q, _, o = sc
    tick = now()
    status, info = audit(grid, (name, q, plan.durations, o), plan.coefficients)
    r.update(audit_ms=ms(tick), replay_code=status)
    if status != "ok":
        r.update(
            success=0,
            reason="replay_" + status,
            wrong=int(status in ("witness", "independent")),
        )
        return
    r.update(
        replay_error=abs(info["clearance"] - r["clearance"]),
        replay_bound_error=abs(info["lower"] - r["lower"]),
    )
    assert info["lower"] >= SAFE


def dataset(split):
    if split == "stress":
        from ordering11 import stress

        yield from stress()
        return
    if split == "bins":
        from bins11 import stream

        yield from stream()
        return
    if split == "ipa":
        from ipa11 import stream

        yield from stream()
        return
    if split == "laserhold":
        from laserhold11 import stream

        yield from stream()
        return
    if split == "bonn":
        from bonn11 import stream

        yield from stream()
        return
    if split == "even5":
        from even5 import stream

        yield from stream()
        return
    if split == "even4":
        from even4 import stream

        yield from stream()
        return
    if split == "junction3":
        from transferturn11 import stream

        yield from stream()
        return
    if split == "junction":
        from junction11 import stream

        yield from stream()
        return
    if split == "maps2":
        from maps2 import stream

        yield from stream()
        return
    if split == "rosplus":
        from transfer11 import source

        yield from source()
        return
    if split == "fine":
        from cell11 import fine

        yield from fine()
        return
    if split == "city":
        from city11 import stream

        yield from stream()
    elif split == "ros2":
        from slam11 import real_jobs, real_map, prepare_real

        for i, job in enumerate(real_jobs()):
            yield i, real_map(job[1])[0], prepare_real(job)
    elif split == "sealed":
        from sealed11 import stream

        for i, g, cases in stream():
            yield i, g, [a for a, task in cases]
    elif split in ("original", "dev", "unseen"):
        yield from inputs(split)
    else:
        raise ValueError(split)


def experiment(split, methods, cap=35.0):
    cpu = pin()
    check_lock()
    tag = "clock_" + split
    folder = OUT / tag
    config = dict(
        cpu=cpu,
        cap=cap,
        split=split,
        methods=methods,
        seed=114903,
        includes=[
            "input checks",
            "adaptation",
            "area",
            "continuous limits",
            "historical interval",
            "historical dense",
            "GEOS independent",
        ],
    )
    path = folder / "config.json"
    if path.exists():
        assert json.loads(path.read_text()) == config
    else:
        dump(path, config)
    warmed = False
    rows = []
    for i, g, items in dataset(split):
        f = folder / f"job_{i}.csv"
        z = folder / f"accepted_{i}.npz"
        if not f.exists() or not z.exists():
            part = []
            out = {}
            for m, sc in items:
                if sc is None:
                    continue
                if not warmed:
                    for method in methods:
                        timed(
                            g,
                            sc,
                            method.replace("slow_", ""),
                            cap,
                            accelerated=not method.startswith("slow_"),
                        )
                    warmed = True
                for method in np.random.default_rng(
                    config["seed"] + i * 100000 + int(m["id"])
                ).permutation(methods):
                    method = str(method)
                    r, p = timed(
                        g,
                        sc,
                        method.replace("slow_", ""),
                        cap,
                        accelerated=not method.startswith("slow_"),
                    )
                    assert not r["audit_ms"]
                    replay_candidate(g, sc, r, p)
                    if r["success"]:
                        assert (
                            r["ms"] <= cap
                            and r["lower"] >= SAFE
                            and r["area_lower"] >= SAFE
                        )
                        key0 = f"{method}_{m['id']}"
                        c = p.coefficients
                        t = p.durations
                        assert not key0 + "_c" in out
                        out[key0 + "_c"] = c
                        out[key0 + "_t"] = t
                        r.update(
                            record=key0,
                            archive=z.name,
                            coef_sha=hashlib.sha256(
                                c.tobytes() + t.tobytes()
                            ).hexdigest(),
                        )
                    r.update(
                        method=method,
                        **{k: m[k] for k in ("uid", "dataset", "map", "name")},
                    )
                    part.append(r)
            stream = io.BytesIO()
            np.savez_compressed(stream, **out)
            atomic(z, stream.getvalue())
            write(f, part)
        if f.stat().st_size > 2:
            rows += read(f)
        if i % 10 == 0 or i >= 300:
            print(split, i, len(rows), flush=True)
    assert len(rows) == len({(r["uid"], r["method"]) for r in rows})
    assert (
        len(rows)
        == len(methods)
        * {"original": 3050, "dev": 327, "ros2": 169, "unseen": 833, "sealed": 2098}[
            split
        ]
    )
    write(OUT / (tag + ".csv"), rows)
    for (m,), a in group(rows, "method").items():
        print(
            m,
            len(a),
            sum(int(r["success"]) for r in a),
            np.mean([float(r["ms"]) for r in a]),
            np.percentile([float(r["ms"]) for r in a], 95),
            collections.Counter(r["reason"] for r in a),
            flush=True,
        )
    replay(tag)


if __name__ == "__main__":
    opts = json.loads(Path(__file__).with_name("timebox11.json").read_text())
    split = sys.argv[1]
    if sys.argv[2:]:
        assert sys.argv[2:] == opts[split]
    assert opts["shuffled_seed"] == 114903
    experiment(split, opts[split], opts["budget_ms"])
