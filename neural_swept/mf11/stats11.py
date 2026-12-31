"""Pair by task; bootstrap complete map clusters, retaining differing cluster sizes."""

from pathlib import Path
import os, sys, json, csv, hashlib, collections, io
import numpy as np
from scipy.stats import binomtest
from protocol import OUT, read, group, write, atomic, dump

TABLES = OUT / "tables"
Q = [
    "length",
    "jerk",
    "duration",
    "speed",
    "omega",
    "acc",
    "alpha",
    "lateral",
    "dynamic",
    "join",
]
K = [
    "queries",
    "steps",
    "area_checks",
    "constraints",
    "active",
    "splits",
    "poses",
    "inserted",
    "inner",
    "expanded",
    "refit_ms",
    "ribbon_ms",
    "features",
    "feature_ms",
    "inference",
    "decoder_ms",
    "qp_ms",
    "model_ms",
    "events",
    "events_ms",
    "area_ms",
    "point_ms",
    "dyn_ms",
    "front_ms",
    "fit_ms",
    "verify_ms",
    "windows",
    "solved",
    "attempts",
    "turns",
]
K += [
    "patterns",
    "tested",
    "templates",
    "links",
    "tile4_ms",
    "tile8_ms",
    "turn_ms",
    "derivative_upper",
    "mixed_edges",
    "second_try",
    "dual_ms",
    "dual_queries",
    "dual_refined",
    "decision",
    "decision_ms",
    "nn_ms",
    "handoff",
    "network_calls",
    "events_ms_per_step",
    "flow_ms",
    "flow_knots",
    "refined",
    "repeat_segments",
    "graph_edges",
    "edges_saved",
    "shortcut_ms",
    "over",
    "geos_calls",
    "point_calls",
    "locate_ms",
    "turn_search",
    "stops",
    "speed_fails",
    "rollback",
    "collision_fails",
    "bad_segments",
    "bad_chunks",
    "expansions",
    "extended",
]
K += ["adapted", "dual_warning", "proxy_queries", "new_witness", "escalations"]
K += [
    "repair_front",
    "portal_ms",
    "portal_cells",
    "portal_edges",
    "portal_pairs",
    "stop_count",
    "new_knots",
]
K += [
    "clock_inside",
    "review_poses",
    "review_pairs",
    "review_cells",
    "third_inside",
    "wall_total_ms",
    "replay_error",
    "replay_bound_error",
]


def value(r, k, empty=np.nan):
    x = r.get(k)
    return float(x) if x is not None and x != "" else empty


def arr(r, k, empty=np.nan):
    return np.array([value(v, k, empty) for v in r])


def measure(y, k, func=np.mean):
    x = arr(y, k)
    x = x[np.isfinite(x)]
    if x.size:
        return func(x)
    return None


def metrics11(a):
    m = arr(a, "ms")
    n = len(a)
    succ = arr(a, "success").astype(bool)
    good = [x for x in a if int(x["success"])]
    failed = [x for x in a if not int(x["success"])]
    wrong = [x for x in a if int(x.get("wrong") or 0)]
    assert not any(int(x["success"]) for x in wrong)
    audit = arr(a, "audit_ms", 0.0)
    t = m + audit
    result = dict(
        n=n,
        ok=int(succ.sum()),
        rate=succ.mean(),
        ms=m.mean(),
        p50=np.percentile(m, 50),
        p90=np.percentile(m, 90),
        p95=np.percentile(m, 95),
        p99=np.percentile(m, 99),
        maximum=m.max(),
        audit=audit.mean(),
        with_audit=t.mean(),
        audit_p95=np.percentile(t, 95),
        strict_releases=int(succ.sum()),
        success_ms=measure(good, "ms"),
        failure_ms=measure(failed, "ms"),
        audit_flags=len(wrong),
        unresolved=sum("unresolved" in x["reason"] for x in a),
        timeout=sum(x["reason"] == "timeout" for x in a),
        endpoint=sum(x["reason"] in ("endpoint", "fixed_join") for x in a),
        result_witness=sum(
            "witness" in x["reason"] or x["reason"] == "overlap" for x in a
        ),
        dynamics=sum(x["reason"] in ("dynamics", "dynamic") for x in a),
        map_macro=np.mean(
            [arr(g, "success").mean() for g in group(a, "dataset", "map").values()]
        ),
        dataset_macro=np.mean(
            [arr(g, "success").mean() for g in group(a, "dataset").values()]
        ),
    )
    for r in ["timeout", "unresolved", "result_witness"]:
        result[r + "_rate"] = result[r] / n
    for k in K:
        if any(r.get(k, "") != "" for r in a):
            result[k] = sum(value(r, k, 0) for r in a) / n
    for k in Q:
        result[k] = measure(good, k)
    for k in ["lower", "clearance", "upper"]:
        # MF10 baseline fields 'lower' and 'clearance' describe sampled points.
        # Final area bounds in those rows are grid_lower and grid_upper.
        if k == "upper":
            continue
        field = "grid_lower" if k == "lower" else "grid_upper"
        v = np.array([value(x, field, value(x, k)) for x in good])
        if np.isfinite(v).any():
            result[k] = np.nanmean(v)
            result["min_" + k] = np.nanmin(v)
    if any("point_ok" in x and x["point_ok"] != "" for x in a):
        g = [x for x in a if value(x, "point_ok", 0) > 0]
        result["passed_points"] = len(g)
        result["first_leak"] = sum(
            value(x, "first_leak", int(x.get("grid_reason") == "witness")) for x in g
        )
        result["first_leak_ratio"] = result["first_leak"] / max(1, len(g))
        result["unique_leak"] = sum(
            value(x, "point_leak", int(x.get("grid_reason") == "witness")) > 0
            for x in g
        )
        result["unique_leak_ratio"] = result["unique_leak"] / max(1, len(g))
        result["point_pass_events"] = sum(value(x, "point_ok") for x in g)
        result["leak_events"] = sum(
            value(x, "point_leak", int(x.get("grid_reason") == "witness")) for x in g
        )
    return result


def cluster(a, b, reps=10000, seed=112027):
    assert len(a) == len(b) > 0
    assert all(
        (r["uid"], r["dataset"], r["map"]) == (s["uid"], s["dataset"], s["map"])
        for r, s in zip(a, b)
    )
    code = {}
    ix = np.array([code.setdefault((v["dataset"], v["map"]), len(code)) for v in a])

    def sums(x):
        return np.bincount(ix, x, minlength=len(code))

    n = len(code)
    rng = np.random.default_rng(seed)
    y = arr(a, "success")
    x = arr(b, "success")
    v = np.column_stack(
        [
            sums(np.ones(len(x))),
            sums(y - x),
            sums(arr(a, "ms")),
            sums(arr(b, "ms")),
            sums(arr(a, "queries", 0)),
            sums(arr(b, "queries", 0)),
        ]
    )

    def score(t):
        return np.column_stack(
            (
                t[:, 1] / t[:, 0],
                (t[:, 2] - t[:, 3]) / t[:, 0],
                1 - t[:, 2] / t[:, 3].clip(1.0e-15),
                1 - t[:, 4] / t[:, 5].clip(1.0e-15),
            )
        )

    result = dict(clusters=n, reps=reps, seed=seed)
    ans = score(v.sum(0, keepdims=True))[0]
    if n > 1:
        buff = []
        for j in range(0, reps, 200):
            w = rng.integers(n, size=(min(200, reps - j), n))
            buff.append(score(v[w].sum(1)))
        lo, hi = np.percentile(np.vstack(buff), [2.5, 97.5], axis=0)
    else:
        lo = hi = [None] * 4
    for j, k in enumerate(["gain", "delta_ms", "time_reduction", "query_reduction"]):
        result[k] = ans[j]
        result[k + "_lo"] = lo[j]
        result[k + "_hi"] = hi[j]
    return result


def paired(a, b, **kw):
    ref = {x["uid"]: x for x in b}
    assert len(a) == len(b) == len(ref) == len(set(x["uid"] for x in a))
    a = sorted(a, key=lambda x: x["uid"])
    b = [ref[v["uid"]] for v in a]
    y = arr(a, "success")
    x = arr(b, "success")
    win = int((y > x).sum())
    loss = int((y < x).sum())
    rc = cluster(a, b, **kw)
    p = binomtest(win, win + loss).pvalue if win + loss else 1.0
    common = np.flatnonzero((x == 1) & (y == 1))
    labels = dict(
        n=len(a),
        method=a[0]["method"],
        ref=b[0]["method"],
        ok=int(y.sum()),
        ref_ok=int(x.sum()),
        win=win,
        loss=loss,
        tie=len(x) - win - loss,
        common=len(common),
        mcnemar_exact=p,
        **rc
    )
    for k in [
        "ms",
        "queries",
        "length",
        "jerk",
        "duration",
        "acc",
        "speed",
        "lateral",
        "steps",
    ]:
        if len(common):
            aa = arr(a, k)[common]
            bb = arr(b, k)[common]
            if np.isfinite(aa).all() and np.isfinite(bb).all():
                labels["common_" + k] = aa.mean()
                labels["common_ref_" + k] = bb.mean()
    return labels


def holm(rows):
    p = 0
    for j, row in enumerate(sorted(rows, key=lambda r: r["mcnemar_exact"])):
        p = max(p, (len(rows) - j) * row["mcnemar_exact"])
        row["holm"] = min(1, p)
    return rows


def load(tags):
    out = []
    for t in tags:
        v = read(OUT / (t + ".csv"))
        if "name" not in v[0]:
            shapes = {x["uid"]: x["name"] for x in read(OUT / "frozen.csv")}
            for x in v:
                x["name"] = shapes[x["uid"]]
        if "front" in v[0]:
            v = [x for x in v if x["front"] != "endpoint"]
        out.extend(v)
    return out


def summaries(a, tag, detailed=True):
    b = TABLES / tag
    out = []
    for axes in [("method",), ("method", "dataset")]:
        for keys, g in sorted(group(a, *axes).items()):
            r = dict(dataset="all")
            r.update(dict(zip(axes, keys)))
            r.update(metrics11(g))
            out.append(r)
            if len(keys) == 1:
                print(
                    tag,
                    *keys,
                    r["ok"],
                    r["n"],
                    *[
                        round(r[k], 3)
                        for k in ("ms", "p95", "audit", "queries")
                        if k in r
                    ]
                )
    write(b / "summary.csv", out)
    if not detailed:
        return out
    for axes in (
        ("dataset", "name", "method"),
        ("dataset", "map", "method"),
        ("method", "dataset", "reason"),
    ):
        table = []
        for keys, g in sorted(group(a, *axes).items()):
            x = dict(zip(axes, keys))
            x.update(
                n=len(g),
                ok=int(arr(g, "success").sum()),
                rate=arr(g, "success").mean(),
                ms=arr(g, "ms").mean(),
                p95=np.percentile(arr(g, "ms"), 95),
                queries=measure(g, "queries"),
                steps=measure(g, "steps"),
                audit=measure(g, "audit_ms"),
            )
            table.append(x)
        write(b / ("by_" + ("reason" if "reason" in axes else axes[1]) + ".csv"), table)
    return out


def contrasts(a, tag, refs, full=True):
    out = []
    delta = []
    for (ds,), part in [(("all",), a)] + (
        list(group(a, "dataset").items()) if full else []
    ):
        data = {k[0]: x for k, x in group(part, "method").items()}
        block = []
        for m, r in refs:
            if m == r or m not in data or r not in data:
                continue
            block.append(dict(dataset=ds, **paired(data[m], data[r])))
            if ds != "all":
                continue
            ref = {v["uid"]: v for v in data[r]}
            for v in data[m]:
                base = ref[v["uid"]]
                delta.append(
                    dict(
                        uid=v["uid"],
                        method=m,
                        ref=r,
                        dataset=v["dataset"],
                        map=v["map"],
                        delta=int(v["success"]) - int(base["success"]),
                        delta_ms=value(v, "ms") - value(base, "ms"),
                        delta_queries=value(v, "queries") - value(base, "queries"),
                        reason=v["reason"],
                        reason_ref=base["reason"],
                    )
                )
        out += holm(block)
    write(TABLES / tag / "paired.csv", out)
    write(TABLES / tag / "differences.csv", delta)
    return out


def frontier(rows, metrics=("ms", "p95", "audit_flags")):
    # An observed tradeoff on one common population, not a statistical order.
    best = []
    for r in rows:

        def better(q):
            return (
                q["ok"] >= r["ok"]
                and all(q[k] <= r[k] for k in metrics)
                and (q["ok"] > r["ok"] or any(q[k] < r[k] for k in metrics))
            )

        if not any(better(q) for q in rows):
            best.append(r["method"])
    return best


def main(tag, tags=None):
    sets = {
        "original": ["baseline", "regression", "extra_original"],
        "complete": ["route_original", "route_front"],
        "development": ["dev_fast", "dev_insert", "dev_refine"],
    }
    if tags is None:
        tags = sets.get(tag, [tag])
    data = load(tags)
    allg = group(data, "method")
    assert len({len(v) for v in allg.values()}) == 1
    assert len(set((x["uid"], x["method"]) for x in data)) == len(data)
    h = summaries(data, tag)
    rows = [x for x in h if x["dataset"] == "all"]
    dump(
        TABLES / tag / "frontier.json",
        dict(
            rate_mean_p95_audit=frontier(rows),
            rate_mean=frontier(rows, ("ms",)),
            rate_with_audit=frontier(rows, ("with_audit",)),
        ),
    )
    point = tag in ["eval_independent", "eval_test", "eval_shapes"]
    primary = "fast_bandcoarse-2" if point else "fast_base"
    names = [k[0] for k in allg]
    pairs = [(primary, r) for r in ("B2", "B3", "B5", "C0", "C5", "C6")] + [
        ("fast_policy1-" + str(k), "fast_bandcoarse-2") for k in [1101, 1102, 1103]
    ]
    pairs += [
        ("fast_bandcoarse-2", "fast_base"),
        ("fast_face", "fast_base"),
        ("fast_insert", "fast_base"),
        ("fast_bridge", "fast_base"),
        ("fast_bridge", "fast_insert"),
    ]
    pairs += [
        ("expand", "locked"),
        ("turn", "still"),
        ("still", "halt"),
        ("turn", "halt"),
        ("turn", "expand"),
    ]
    contrasts(
        data, tag, pairs, tag not in ["eval_shapes", "eval_independent", "eval_test"]
    )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        main(tag)
