"""Cost of complete planning and independent audit on the same wall clock."""

import sealed11
import bracket11 as front
from verified11 import Plan
from threshold11 import threshold
from route11 import *
from flow11 import limits
from ledger11 import replay

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def solve(g, task, name, method="bracket", cap=500.0):
    start = now()
    sol = {}
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("invalid budget")
    if method in ("turn", "bracket"):
        r = front.execute(g, task, name, method, cap, sol)
    elif method in ("locked", "expand"):
        r = multiroute(g, task, name, method, cap, sol)
    else:
        raise ValueError(method)
    plan = None
    r.update(
        raw_ms=r["ms"],
        independent_inside=r["audit_ms"],
        audit_ms=0.0,
        raw_reason=r["reason"],
    )
    if r["success"]:
        c, t = sol["c"], sol["t"]
        assert (
            np.isfinite(r["lower"])
            and r["lower"] >= SAFE
            and not r["wrong"]
            and r["independent_inside"] > 0
        )
        if method in ("locked", "expand"):
            code, info = limits(c, t)
            r["derivative_upper"] = float(info[:, 1].max())
            if not (code == 1).all():
                r.update(reason="continuous_limits", success=0)
        if r["success"]:
            plan = Plan(c, t)
    elapsed = ms(start)
    r.update(ms=elapsed, over=max(0.0, elapsed - cap))
    if elapsed > cap:
        r.update(reason="timeout", success=0)
        plan = None
    return r, plan


def cases(split):
    if split == "sealed":
        for i, g, cases in sealed11.stream():
            yield i, g, [(m, t) for (m, s), t in cases]
    else:
        yield from front.scenes(split)


def supplement(g, name, r, p):
    if p is None:
        return
    c, t = p.coefficients, p.durations
    a = now()
    # Independent threshold envelopes on finite adjacent domains to bound peak memory.
    count = 0
    for start in range(0, len(t), 48):
        idx = slice(start, start + 48)
        reason, lo, _, n, d = threshold(g, partition(name)[0], c[idx], t[idx])
        count += n
        if reason != "ok":
            r.update(
                success=0, reason="extra_" + reason, wrong=int(reason == "witness")
            )
            break
        assert lo >= SAFE
    r.update(audit_ms=ms(a), extra_calls=count)


def run(split):
    cpu = pin()
    front.check_lock()
    target = "allroute_" + split
    root = OUT / target
    config = dict(split=split, cpu=cpu, **SPEC)
    file = root / "settings.json"
    if file.exists():
        assert json.loads(file.read_text()) == config
    else:
        dump(file, config)
    cap = config["deadline_ms"]
    methods = SPEC[split]
    rows = []
    warm = False
    for i, g, pairs in cases(split):
        path = root / f"batch_{i}.csv"
        archive = root / f"accepted_{i}.npz"
        if not path.exists() or not archive.exists():
            part = []
            buf = {}
            for m, t in pairs:
                if not warm and m["front"] != "endpoint":
                    for k in methods:
                        solve(g, t, m["name"], k, cap)
                    warm = True
                for k in np.random.default_rng(
                    SPEC["seed"] + i * 100000 + int(m["id"])
                ).permutation(methods):
                    k = str(k)
                    if m["front"] == "endpoint":
                        r = dict(success=0, reason="endpoint")
                        p = None
                    else:
                        r, p = solve(g, t, m["name"], k, cap)
                    assert bool(r["success"]) == (p is not None)
                    supplement(g, m["name"], r, p)
                    if r["success"]:
                        c = p.coefficients
                        tt = p.durations
                        assert (
                            r["ms"] <= cap
                            and r["lower"] >= SAFE
                            and r["audit_ms"] > 0
                            and not r["wrong"]
                        )
                        nm = f"{k}_{m['id']}"
                        assert nm + "_c" not in buf
                        buf[nm + "_c"] = c
                        buf[nm + "_t"] = tt
                        r.update(
                            archive=archive.name,
                            record=nm,
                            coef_sha=hashlib.sha256(
                                c.tobytes() + tt.tobytes()
                            ).hexdigest(),
                        )
                    r.update(
                        method=k,
                        **{
                            key: m[key]
                            for key in ("uid", "dataset", "name", "map", "front")
                        },
                    )
                    part.append(r)
            b = io.BytesIO()
            np.savez_compressed(b, **buf)
            atomic(archive, b.getvalue())
            write(path, part)
        rows += read(path)
        if i % 10 == 0 or i >= 300:
            print(split, i, len(rows), flush=True)
    eligible = [r for r in rows if r["front"] != "endpoint"]
    assert (
        len(eligible)
        == len({(r["uid"], r["method"]) for r in eligible})
        == len(methods) * dict(dev=361, original=3295, sealed=2129)[split]
    )
    for (k,), a in group(eligible, "method").items():
        cost = [float(r["ms"]) for r in a]
        print(
            target,
            k,
            sum(int(r["success"]) for r in a),
            np.mean(cost),
            np.percentile(cost, 95),
            collections.Counter(r["reason"] for r in a),
            flush=True,
        )
    write(OUT / (target + ".csv"), rows)
    replay(target)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
