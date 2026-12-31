"""Build the paper tables from per-trial CSVs, never from prior rounded rates."""

import stats11 as stats
import paired_report11 as extra
from stats11 import (
    OUT,
    TABLES,
    read,
    write,
    group,
    metrics11,
    load,
    holm,
    paired,
    frontier,
    arr,
    measure,
)
from protocol import dump, np, sys, json, Path
from ceiling11 import original_ceiling, screen
from verdict11 import classify

EXTENDED = """transfer budgets dual_full quality risk_holdout risk_transfer risk_challenge risk_original
route_total route_confirm route_ros2 route_barnshape joint_original joint_unseen cross_original cross_unseen
margin_original margin_unseen margin16 local_original local_unseen late_test late_public
raster_full raster_short memo_original memo_unseen cert_original cert_unseen cert_ros2
sealed_window sealed_route clock_dev clock_original clock_unseen clock_ros2 clock_sealed parity_dev parity_original parity_sealed allroute_dev allroute_original allroute_sealed""".split()


def main():
    for k in [
        "original",
        "complete",
        "eval_independent",
        "eval_shapes",
        "eval_test",
        "development",
    ]:
        stats.main(k)
    for k in ["confirm", "scale", "barnshape", "ros2"]:
        stats.main("x_" + k, ["eval_" + k, "extra_" + k])
    for k in EXTENDED:
        extra.process(k)
    original_ceiling()
    write(
        OUT / "endpoint_geometry.csv",
        [
            r
            for split in ("independent", "shapes", "test", "quality")
            for r in screen(split)
        ],
    )
    classify()
    dashboard()
    ablations()


def dashboard():
    # Each row remains inside one timing protocol and one population.
    source = [
        "original",
        "eval_independent",
        "eval_shapes",
        "eval_test",
        "x_confirm",
        "x_barnshape",
        "x_ros2",
        "x_scale",
    ]
    source.extend(t for t in EXTENDED if t not in ("transfer", "budgets"))
    rows = []
    for tag in source:
        p = TABLES / tag
        groups = json.loads((p / "frontier.json").read_text())
        for r in read(p / "summary.csv"):
            if r["dataset"] != "all":
                continue
            assert int(r["strict_releases"]) == int(r["ok"])
            rows.append(
                dict(
                    protocol=tag,
                    **r,
                    **{a: int(r["method"] in methods) for a, methods in groups.items()},
                )
            )
    write(TABLES / "leaderboard.csv", rows)
    write(TABLES / "pareto.csv", [r for r in rows if r["rate_mean_p95_audit"]])
    reports = []
    for tag in [
        "cert_original",
        "cert_unseen",
        "cert_ros2",
        "clock_dev",
        "clock_original",
        "clock_unseen",
        "clock_ros2",
        "clock_sealed",
        "parity_original",
        "parity_sealed",
        "allroute_dev",
        "allroute_original",
        "allroute_sealed",
        "sealed_window",
        "sealed_route",
        "joint_original",
        "joint_unseen",
    ]:
        raw = read(OUT / f"{tag}.csv")
        for (m,), g in group(raw, "method").items():
            valid = [r for r in g if r.get("front") != "endpoint"]
            ok = [r for r in valid if int(r["success"])]
            assert len(set(x["uid"] for x in g)) == len(g)
            assert all(r.get("coef_sha") and not int(r.get("wrong") or 0) for r in ok)
            t = arr(valid, "ms")
            aux = arr(valid, "audit_ms", 0.0)
            cap = (
                500
                if tag.startswith("allroute_")
                or tag in ["sealed_route", "joint_original", "joint_unseen"]
                else 35
            )
            assert all(float(r["ms"]) <= cap for r in ok)
            extra = [
                r for r in ok if float(r["ms"]) + float(r.get("audit_ms") or 0) <= cap
            ]
            reports.append(
                dict(
                    tag=tag,
                    method=m,
                    raw=len(g),
                    n=len(valid),
                    ok=len(ok),
                    cap=cap,
                    wall_after_all=len(extra),
                    ms=t.mean(),
                    with_supplement_ms=(t + aux).mean(),
                    p95=np.percentile(t, 95),
                    with_supplement_p95=np.percentile(t + aux, 95),
                    online_overruns=int((t > cap).sum()),
                    additional_overruns=int(((t + aux > cap) & (t <= cap)).sum()),
                    vetoed=sum(int(r.get("wrong") or 0) for r in valid),
                    replay_bound_max=measure(ok, "replay_bound_error", np.max),
                )
            )
    write(TABLES / "release_costs.csv", reports)
    uncertainty = []
    for field in ("method", "dataset", "name", "map"):
        for tag in [
            "clock_original",
            "clock_sealed",
            "parity_original",
            "parity_sealed",
            "allroute_dev",
            "allroute_original",
            "allroute_sealed",
            "sealed_window",
            "sealed_route",
            "joint_original",
            "joint_unseen",
        ]:
            v = load([tag])
            keys = ("method", field) if field != "method" else ("method",)
            for key, part in group(v, *keys).items():
                m = key[0]
                value = key[-1]
                # Wilson for descriptive cell counts is unnecessary. Paired
                # inference is in tables/.../paired.csv at map-cluster level.
                ok = [r for r in part if int(r["success"])]
                uncertainty.append(
                    dict(
                        tag=tag,
                        method=m,
                        axis=field,
                        level=value,
                        n=len(part),
                        ok=len(ok),
                        worst_lower=min(
                            [
                                float(r.get("grid_lower") or r.get("lower") or 0.0)
                                for r in ok
                            ],
                            default=None,
                        ),
                        timeout=sum(r["reason"] == "timeout" for r in part),
                        unresolved=sum("unresolved" in r["reason"] for r in part),
                    )
                )
    write(TABLES / "release_groups.csv", uncertainty)
    print("scope-separated rows", len(rows), flush=True)


def ablations():
    # Early pilots are diagnostic. Do not pool them into formal results.
    early = list(json.loads(Path(__file__).with_name("early11.json").read_text()))
    records = []
    differences = []
    for tag in dict.fromkeys(
        early
        + [
            "route_dev",
            "front_dev",
            "cascade_dev",
            "phase_dev",
            "shortcut_dev",
            "flow_dev",
            "guard_dev",
            "portfolio_dev",
            "lab_pilot",
            "lab_routes",
            "lab_collect",
            "lab_oracle",
            "risk_pilot",
            "late_pilot",
            "raster_dev",
            "cert_dev",
            "margin_dev",
            "cross_dev",
            "joint_dev",
            "lift_dev",
            "portal_dev",
            "memo_dev",
            "clock_dev",
        ]
    ):
        src = OUT / (tag + ".csv")
        if not src.exists():
            continue
        data = read(src)
        if not data or not {
            "dataset",
            "uid",
            "method",
            "success",
            "ms",
            "reason",
        } <= set(data[0]):
            continue
        data = [r for r in data if r.get("front") != "endpoint"]
        for r in data:
            r.setdefault("map", r["uid"])
        # No selection by outcome. Use the first recorded method as the
        # diagnostic reference, or the predeclared geometric control.
        ref = {
            "dev_solid": "solid",
            "dev_regular": "pending",
            "cross_dev": "solid",
            "lift_dev": "walls",
            "portal_dev": "phase",
            "margin_dev": "fixed",
            "memo_dev": "screen",
            "clock_dev": "slow_memo",
            "cert_dev": "triple_memo",
            "route_dev": "locked",
            "lab_oracle": "fast_base",
            "dev_insert": "fast_base",
        }.get(tag, data[0]["method"])
        pool = group(data, "method")
        if (ref,) not in pool:
            ref = data[0]["method"]
        refmap = {u["uid"]: u for u in pool[ref,]}
        for (m,), v in pool.items():
            for (ds,), part in list(group(v, "dataset").items()) + [(("all",), v)]:
                if not part:
                    continue
                d = dict(study=tag, dataset=ds, method=m, ref=ref, **metrics11(part))
                if all(r["uid"] in refmap for r in part):
                    y = arr(part, "success") - np.array(
                        [int(refmap[r["uid"]]["success"]) for r in part]
                    )
                    d.update(win=int((y > 0).sum()), loss=int((y < 0).sum()))
                records.append(d)
    write(TABLES / "pilot_progress.csv", records)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            globals()[name]()
    else:
        main()
