"""Stronger-engine counterfactual: give the new area distance backend to each incumbent.

All solver implementations are unchanged. The additional archival GEOS
replication is a veto only. Every timed check is done inside a single clock.
"""

from clock11 import dataset, timed, replay_candidate, Plan, Review
from certified11 import threshold, limits, replay, check_lock
from frozen_base import baseline
from trial11 import startup
from repair11 import *

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def one(g, sc, k, cap):
    if k not in BASES:
        return timed(g, sc, k, cap)
    start = now()
    gate = Review(g)
    r, c = baseline(gate, sc, k, cap=cap)
    r.update(
        legacy_inside=r["audit_ms"],
        audit_ms=0.0,
        legacy_ms=r["ms"],
        legacy_ok=r["success"],
        review_poses=gate.n,
        review_pairs=gate.pairs,
        review_cells=gate.cells,
    )
    t = sc[2]
    plan = None
    if c is not None:
        tick = now()
        code, info = limits(c, t)
        why = "continuous_limits"
        if (code == 1).all():
            why, lo, _, calls, peak = threshold(g, partition(sc[0])[0], c, t)
            r.update(dual_queries=calls, dual_refined=peak, dual_lower=lo)
            if why == "ok" and (not np.isfinite(lo) or lo < SAFE):
                why = "unresolved"
        r.update(dual_ms=ms(tick))
        if why == "ok":
            assert r["grid_lower"] >= SAFE and r["legacy_ok"]
            # Point results stay separately identified. 'lower' is used for paired solid quality.
            r.update(
                point_lower=r.get("lower"),
                point_clearance=r.get("clearance"),
                lower=r["grid_lower"],
                clearance=r["grid_upper"],
            )
            plan = Plan(c, t)
        else:
            r.update(reason="second_" + why, success=0, wrong=int(why == "witness"))
    total = ms(start)
    r.update(ms=total, over=max(total - cap, 0.0))
    if total > cap:
        r.update(reason="timeout", success=0)
        plan = None
    return r, plan


def run(split):
    tag = "parity_" + split
    cap = SPEC["cap"]
    methods = SPEC["methods"]
    cpu = startup(methods)
    check_lock()
    root = OUT / tag
    path = root / "config.json"
    cfg = dict(cpu=cpu, split=split, **SPEC)
    if path.exists():
        assert json.loads(path.read_text()) == cfg
    else:
        dump(path, cfg)
    rows = []
    warm = False
    for i, g, tasks in dataset(split):
        f = root / f"job_{i}.csv"
        z = root / f"accepted_{i}.npz"
        if not f.exists() or not z.exists():
            a = []
            b = {}
            for m, sc in tasks:
                if sc is None:
                    continue
                if not warm:
                    for k in methods:
                        one(g, sc, k, cap)
                    warm = True
                rng = np.random.default_rng(SPEC["seed"] + 100000 * i + int(m["id"]))
                for k in rng.permutation(methods):
                    k = str(k)
                    r, p = one(g, sc, k, cap)
                    assert bool(r["success"]) == (p is not None)
                    replay_candidate(g, sc, r, p)
                    if r["success"]:
                        c, t = p.coefficients, p.durations
                        assert r["ms"] <= cap and r["lower"] >= SAFE and not r["wrong"]
                        name = f"{k}_{m['id']}"
                        assert name + "_c" not in b
                        b[name + "_c"] = c
                        b[name + "_t"] = t
                        r.update(
                            record=name,
                            archive=z.name,
                            coef_sha=hashlib.sha256(
                                c.tobytes() + t.tobytes()
                            ).hexdigest(),
                        )
                    r.update(
                        method=k,
                        **{key: m[key] for key in ("uid", "dataset", "map", "name")},
                    )
                    a.append(r)
            st = io.BytesIO()
            np.savez_compressed(st, **b)
            atomic(z, st.getvalue())
            write(f, a)
        if f.stat().st_size > 2:
            rows += read(f)
        if i % 10 == 0 or i >= 300:
            print(tag, i, len(rows), flush=True)
    assert (
        len(rows)
        == len({(r["method"], r["uid"]) for r in rows})
        == len(methods) * {"dev": 327, "original": 3050, "sealed": 2098}[split]
    )
    write(OUT / (tag + ".csv"), rows)
    replay(tag)
    for k in methods:
        a = [r for r in rows if r["method"] == k]
        print(
            k,
            len(a),
            sum(int(r["success"]) for r in a),
            sum(int(r.get("legacy_ok") or 0) for r in a),
            np.mean([float(r["ms"]) for r in a]),
            collections.Counter(r["reason"] for r in a),
        )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
