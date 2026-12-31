"""Single-process counterbalanced tests. Keep all failures; archive all verified plans."""

from clock11 import dataset, check_lock
from ledger11 import replay
from protocol import *
from route_clock11 import cases


def compare(
    tag,
    split,
    route,
    methods,
    cap,
    seed,
    measure,
    audit,
    *,
    stamp=None,
    source=None,
    population=None,
):
    cpu = pin()
    check_lock()
    root = OUT / tag
    settings = dict(
        split=split,
        route=route,
        methods=list(methods),
        cap=cap,
        seed=seed,
        cpu=cpu,
        spec=stamp,
    )
    config = root / "paired.json"
    if config.exists():
        assert json.loads(config.read_text()) == settings
    else:
        dump(config, settings)
    warmed = False
    out = []
    inputs = (
        source() if source is not None else (cases(split) if route else dataset(split))
    )
    for i, g, items in inputs:
        f = root / f"trial_{i}.csv"
        z = root / f"accepted_{i}.npz"
        if not f.is_file() or not z.is_file():
            part = []
            data = {}
            for m, task in items:
                if task is None:
                    continue
                reject = route and m["front"] == "endpoint"
                if not reject and not warmed:
                    for k in methods:
                        measure(g, task, m["name"], k, cap)
                    warmed = True
                for k in np.random.default_rng(
                    seed + i * 100000 + int(m["id"])
                ).permutation(methods):
                    k = str(k)
                    if reject:
                        r, p = dict(reason="endpoint", success=0), None
                    else:
                        r, p = measure(g, task, m["name"], k, cap)
                    assert bool(r["success"]) == (p is not None)
                    if p is not None:
                        assert (
                            r["ms"] <= cap
                            and r["lower"] >= SAFE
                            and r.get("wrong", 0) == 0
                        )
                        audit(g, task, m["name"], k, r, p)
                        if r["success"]:
                            c, t = p.coefficients, p.durations
                            assert r["audit_ms"] > 0 and r["lower"] >= SAFE
                            label = f"{k}_{m['id']}"
                            # Street reuses each official scenario ID for two bodies on the same bitmap.
                            if split == "city":
                                label += "_" + m["name"]
                            assert label + "_c" not in data
                            data[label + "_c"] = c
                            data[label + "_t"] = t
                            r.update(
                                record=label,
                                archive=z.name,
                                coef_sha=hashlib.sha256(
                                    c.tobytes() + t.tobytes()
                                ).hexdigest(),
                            )
                    r.update(
                        method=k,
                        **{
                            key: m[key]
                            for key in ("uid", "map", "name", "dataset", "front")
                        },
                    )
                    part.append(r)
            buf = io.BytesIO()
            np.savez_compressed(buf, **data)
            atomic(z, buf.getvalue())
            write(f, part)
        out += read(f)
        if i % 20 == 0 or i >= 300:
            print(tag, i, len(out), flush=True)
    use = [r for r in out if not route or r["front"] != "endpoint"]
    totals = (
        dict(dev=361, original=3295, unseen=975, sealed=2129)
        if route
        else dict(dev=327, original=3050, unseen=833, sealed=2098, ros2=169)
    )
    if population is None:
        population = totals[split]
    assert (
        len(use)
        == len(methods) * population
        == len({(r["method"], r["uid"]) for r in use})
    )
    write(OUT / (tag + ".csv"), out)
    for (k,), rows in group(use, "method").items():
        x = [float(r["ms"]) for r in rows]
        print(
            tag,
            k,
            len(x),
            sum(int(r["success"]) for r in rows),
            np.mean(x),
            np.percentile(x, 95),
            collections.Counter(r["reason"] for r in rows),
            flush=True,
        )
    replay(tag)
