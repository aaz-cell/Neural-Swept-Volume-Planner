"""Summarize every return, with scene-paired resampling."""

from base import *
from collections import defaultdict
from scipy.stats import binomtest


def groups(rows, fields):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in fields.split())].append(r)
    for k, v in sorted(d.items()):
        yield dict(zip(fields.split(), k)), v


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)


def arr(rs, k):
    return np.array([r[k] for r in rs], float)


def pct(v):
    return dict(mean=v.mean(), **{f"p{i}": np.percentile(v, i) for i in (50, 95, 99)})


def summary(rs):
    a = {k: arr(rs, k).mean() for k, v in rs[0].items() if isinstance(v, (int, float))}
    a.update(pct(arr(rs, "total_ms")))
    a.update(
        n=len(rs),
        won=int(sum(arr(rs, "success"))),
        returned_collision=int(arr(rs, "success") @ arr(rs, "collision")),
        nominal90=np.mean(arr(rs, "clearance") >= 0.09),
        verified90=np.mean(arr(rs, "lower_clearance") >= 0.09),
        passed90=np.mean(
            (arr(rs, "lower_clearance") >= 0.09) & (arr(rs, "success") > 0)
        ),
        line_rate=np.mean(arr(rs, "line_failures") > 0),
    )
    if "multi" in a:
        for k in ["pose_cancel", "support_cancel"]:
            a[k] /= max(1e-10, a["multi"])
        a["fallback_rate"] = sum(
            a[k] for k in "hard soft domain artificial grad_ood".split()
        ) / max(1e-10, a["rows"] + a["grid_rows"])
        a["repaired"] = np.mean(
            (arr(rs, "valid") > 0) & (arr(rs, "initial_valid") == 0)
        )
        a["slack_mean"] = a["slack_sum"] / max(1e-10, a["qp_calls"] - a["qp_fail"])
    return a


def main():
    raw = []
    updates = []
    for file in sorted((OUT / "study").glob("*.json")):
        z = json.loads(file.read_text())
        raw += z["rows"]
        for name, t in z["trace"].items():
            for i, item in enumerate(t.get("updates", [])):
                updates.append(dict(id=file.stem, run=name, step=i, **item))
    assert len(set((r["id"], r["method"], r["budget"]) for r in raw)) == len(raw)
    assert len(set(r["id"] for r in raw)) == 474
    save("raw", raw)
    save("updates", updates)
    main = [r for r in raw if r["suite"] == "clear"]
    rows = [k | summary(v) for k, v in groups(raw, "suite budget method")]
    save("summary", rows)
    dump(OUT / "summary.json", rows)
    for key in ("case", "shape"):
        save(key, [k | summary(v) for k, v in groups(main, "budget method " + key)])
    strata = []
    for name, f in [
        ("endpoint_free", lambda r: r["end_clear"] > 0),
        ("endpoint90", lambda r: r["end_clear"] >= 0.09),
        ("reference90", lambda r: r["reference"]),
        ("tight", lambda r: r["case"] in ["S", "narrow", "elbow", "opposite"]),
        ("blocked", lambda r: r["end_clear"] == 0),
    ]:
        strata.extend(
            dict(stratum=name, **k, **summary(v))
            for k, v in groups([r for r in raw if f(r)], "suite budget method")
        )
    save("strata", strata)
    rng = np.random.default_rng(812)
    pairs = []
    for key, v in groups(raw, "suite budget"):
        d = {
            k["method"]: sorted(vv, key=lambda r: r["id"])
            for k, vv in groups(v, "method")
        }
        for (
            pair
        ) in "E8:E0 E2:E0 M1:M2 M2:Local M3:Local M2:Grid M5:Local M5:M4 M6:M5 M7:M5 M8:QGeom M8:E8 M8:E0 QGeom:M7 QNet:QGeom SQP:QGeom Local:Area Seed:M3".split():
            a, b = pair.split(":")
            if not {a, b} <= d.keys():
                continue
            assert [r["id"] for r in d[a]] == [r["id"] for r in d[b]]
            delta = arr(d[a], "success") - arr(d[b], "success")
            w = int(sum(delta > 0))
            l = int(sum(delta < 0))
            rec = dict(
                **key,
                pair=pair,
                wins=w,
                losses=l,
                p=binomtest(w, w + l).pvalue if w + l else 1.0,
            )
            idx = rng.integers(len(delta), size=(3000, len(delta)))
            for metric in ("total_ms", "success", "lower_clearance"):
                x = arr(d[a], metric) - arr(d[b], metric)
                rec[metric] = x.mean()
                rec[metric + "_lo"], rec[metric + "_hi"] = np.percentile(
                    x[idx].mean(1), [2.5, 97.5]
                )
            pairs.append(rec)
    save("paired", pairs)
    timings = []
    for name in ["cpu", "geo", "gpu", "objective"]:
        path = OUT / (name + ".csv")
        if not path.exists():
            continue
        with path.open() as f:
            data = list(csv.DictReader(f))
        keys = {"geo": "batch vertices regions", "objective": "method shape"}.get(
            name, "batch"
        )
        for k, v in groups(data, keys):
            for field in v[0]:
                if field in keys.split() + ["repeat", "rep", "id"]:
                    continue
                timings.append(
                    dict(source=name, **k, metric=field, n=len(v), **pct(arr(v, field)))
                )
    save("timing", timings)
    print(len(raw), len(updates))
    for r in rows:
        if r["suite"] == "clear" and r["budget"] == "long":
            print(
                r["method"],
                r["won"],
                *[
                    round(r[k], 3)
                    for k in [
                        "mean",
                        "p95",
                        "p99",
                        "verified90",
                        "lower_clearance",
                        "line_rate",
                        "rows",
                    ]
                ],
                *[
                    round(r.get(k, 0), 3)
                    for k in [
                        "total_exact",
                        "fallback_rate",
                        "qp_recovered",
                        "support_cancel",
                    ]
                ],
            )


if __name__ == "__main__":
    main()
