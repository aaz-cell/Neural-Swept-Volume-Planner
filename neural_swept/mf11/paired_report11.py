"""Metrics for the added ablations. Paired CIs always resample task or map."""

from stats11 import *
from pathlib import Path


def evidence(tag, tags, pairs, detailed=True):
    v = load(tags)
    sizes = [len(s) for s in group(v, "method").values()]
    assert len(set(sizes)) == 1 and len(v) == len({(a["uid"], a["method"]) for a in v})
    h = summaries(v, tag)
    rows = [x for x in h if x["dataset"] == "all"]
    dump(
        TABLES / tag / "frontier.json",
        dict(
            rate_mean_p95_audit=frontier(rows),
            rate_mean=frontier(rows, ("ms",)),
            rate_with_audit=frontier(rows, ("with_audit",)),
        ),
    )
    contrasts(v, tag, pairs, detailed)


def budgets():
    rows = []
    effects = []
    for k in ["points", "grid"]:
        for knob in ["k4", "k8", "k16", "q300", "q1000", "t5", "t10", "t35"]:
            tag = k + "_" + knob
            v = load([tag])
            a = {key[0]: part for key, part in group(v, "method").items()}
            primary = "fast_base" if k == "grid" else "fast_bandcoarse-2"
            for method, g in a.items():
                x = metrics11(g)
                key = dict(scope=k, knob=knob)
                e = arr(g, "success") == 1
                kq = int(knob[1:])
                if knob[0] == "q":
                    assert np.all(arr(g, "queries")[e] <= kq)
                if knob[0] == "t":
                    assert np.all(arr(g, "ms")[e] <= kq + 1e-8)
                if knob[0] == "k":
                    assert np.all(arr(g, "steps") <= kq)
                rows.append(
                    dict(
                        **key,
                        method=method,
                        quota=sum("query" in r["reason"] for r in g),
                        **x
                    )
                )
                if method == primary:
                    continue
                effects.append(dict(**key, **paired(a[primary], g)))
    write(TABLES / "budgets" / "summary.csv", rows)
    write(TABLES / "budgets" / "paired.csv", holm(effects))


def risk(tag):
    names = ["net1101", "net1102", "net1103", "depth", "rule", "random", "four"]
    pairs = [(m, "full") for m in names] + [
        (m, b) for m in names[:3] for b in ["four", "rule"]
    ]
    if tag == "risk_challenge":
        pairs.extend([("full", m) for m in ["B2", "B5", "C6"]])
    evidence(tag, [tag], pairs)
    v = load([tag])
    ref = {r["uid"]: r for r in v if r["method"] == "full"}
    perf = []
    for (m,), a in group(v, "method").items():
        if m not in names:
            continue
        moving = arr(a, "decision", 0) > 0
        pred = arr(a, "handoff", 0) > 0
        truth = np.array([int(ref[r["uid"]]["success"]) for r in a], bool)
        valid = np.array([ref[r["uid"]]["reason"] != "timeout" for r in a])
        perf.append(
            dict(
                method=m,
                n=len(a),
                engaged=moving.sum(),
                handoff=pred.sum(),
                no_solution_handoff=(~truth & pred & valid).sum(),
                lost_to_prediction=(pred & truth).sum(),
                unknown_timeout=(pred & ~valid).sum(),
                discretionary_saves=((~truth) & moving).sum(),
                predict_ms=measure(
                    [r for r in a if value(r, "decision", 0)], "decision_ms"
                ),
                forward_ms=measure([r for r in a if value(r, "decision", 0)], "nn_ms"),
            )
        )
    write(TABLES / tag / "handoff.csv", perf)


def extra():
    a = load(["eval_scale", "eval_confirm", "extra_scale", "extra_confirm"])
    groupby = {}
    for r in a:
        if r["name"] != "rect":
            continue
        key = (r["dataset"], r["map"], r["uid"].split(".rect.")[0], r["method"])
        groupby.setdefault(key, {})[float(r["resolution"])] = r
    common = [v for v in groupby.values() if len(v) == 3]
    rows = [g[f] for g in common for f in (0.8, 1.0, 1.25)]
    out = []
    for (m, s), b in group(rows, "method", "resolution").items():
        out.append(dict(method=m, resolution=s, **metrics11(b)))
    write(TABLES / "matched_scales.csv", out)
    variants = []
    for d in ("confirm", "scale", "ros2", "barnshape"):
        f = read(OUT / (d + "_manifest.csv"))
        t = load(["eval_" + d, "extra_" + d])
        for (m,), a in group(t, "method").items():
            for axes in (["name", "resolution"], ["dataset", "name", "resolution"]):
                for label, part in group(f, *axes).items():
                    ids = {z["uid"] for z in part if z["front"] == "repair"}
                    w = [z for z in a if z["uid"] in ids]
                    assert len(w) == len(ids)
                    r = dict(
                        split=d,
                        method=m,
                        **dict(zip(axes, label)),
                        raw=len(part),
                        direct=sum(z["front"] == "direct" for z in part),
                        endpoint=sum(z["front"] == "endpoint" for z in part)
                    )
                    if w:
                        r.update(metrics11(w))
                    variants.append(r)
    write(TABLES / "transfers.csv", variants)


def process(tag):
    if tag.startswith("sealed_"):
        scope = tag.split("_")[1]
        cfg = json.loads(Path(__file__).with_name("final_holdout11.json").read_text())[
            scope
        ]
        return evidence(tag, [tag], cfg["primary"] + cfg["secondary"])
    if tag.startswith("parity_"):
        cfg = json.loads(Path(__file__).with_name("parity11.json").read_text())
        evidence(tag, [tag], cfg["primary"])
        v = load([tag])
        rows = []
        for (m,), a in group(v, "method").items():
            if m in ("memo", "base"):
                continue
            rows.append(
                dict(
                    method=m,
                    n=len(a),
                    legacy_clock_passes=int(arr(a, "legacy_ok").sum()),
                    all_checks=int(arr(a, "success").sum()),
                    legacy_ms=measure(a, "legacy_ms"),
                    wall_ms=measure(a, "ms"),
                )
            )
        write(TABLES / tag / "clocks.csv", rows)
        return
    if tag.startswith("allroute_"):
        cfg = json.loads(Path(__file__).with_name("route_clock11.json").read_text())
        return evidence(tag, [tag], cfg["primary"])
    if tag.startswith("clock_"):
        cfg = json.loads(Path(__file__).with_name("timebox11.json").read_text())
        return evidence(tag, [tag], cfg["primary"])
    if tag.startswith("late_"):
        opts = json.loads(
            (Path(os.getenv("MF11_MODEL", "models/mf11")) / "terminal.json").read_text()
        )
        fixed = opts["fixed"]
        cond = ["sel1101", "sel1102", "sel1103"]
        pairs = [(m, b) for m in cond for b in (fixed, "heuristic", "random", "none")]
        pairs.extend(
            [
                (fixed, b)
                for b in ("axis", "phase", "heuristic", "none", "B2", "B5", "C6")
                if b != fixed
            ]
        )
        evidence(tag, [tag], pairs)
        r = load([tag])
        out = []
        for (k,), a in group(r, "method").items():
            if k in ("B2", "B5", "C6"):
                continue
            d = [x for x in a if int(value(x, "decision", 0))]
            tried = [x for x in d if x["choice"] != "none"]
            out.append(
                dict(
                    method=k,
                    n=len(a),
                    eligible=len(d),
                    retries=len(tried),
                    recovered=int(sum(arr(tried, "success"))),
                    action_counts=json.dumps(
                        collections.Counter(x["choice"] for x in d), sort_keys=True
                    ),
                    additional_time=measure(d, "decision_ms"),
                    decision_net=measure(d, "nn_ms"),
                    feature=measure(d, "feature_ms"),
                )
            )
        write(TABLES / tag / "secondary.csv", out)
        return
    if tag.startswith("cert_"):
        return evidence(
            tag,
            [tag],
            [
                ("dual_memo", "dual_base"),
                ("dual_memo", "hull_memo"),
                ("dual_memo", "triple_memo"),
            ],
        )
    if tag.startswith("raster_"):
        return evidence(
            tag,
            [tag],
            [
                ("port", "turn"),
                ("fine16", "turn"),
                ("fine16", "port"),
                ("port", "raster"),
            ],
        )
    if tag.startswith("memo_"):
        return evidence(
            tag, [tag], [("memo", "screen"), ("memo", "eager"), ("eager", "screen")]
        )
    if tag.startswith("local_") or tag == "portal_dev" or tag == "lift_dev":
        return evidence(
            tag,
            [tag],
            [
                ("screen", "phase"),
                ("screen", "walls"),
                ("phase", "walls"),
                ("phase", "axis"),
                ("phase", "eight"),
                ("phase", "together"),
                ("censor", "walls"),
            ],
        )
    if tag.startswith("cross_"):
        return evidence(
            tag,
            [tag],
            [
                ("solid_cut", "proxy"),
                ("solid_cut", "solid"),
                ("solid", "proxy"),
                ("proxy_cut", "proxy"),
                ("solid_cut", "proxy_cut"),
                ("solid_cut", "escalate"),
            ],
        )
    if tag.startswith("margin"):
        return evidence(
            tag,
            [tag],
            [
                ("walls", "fixed"),
                ("fixed94", "fixed"),
                ("pair", "fixed"),
                ("walls", "fixed94"),
            ],
        )
    if tag.startswith("joint_"):
        tags = ["route_front", tag] if tag == "joint_original" else [tag]
        return evidence(tag, tags, [("bracket", "turn")])
    if tag == "budgets":
        return budgets()
    if tag.startswith("risk_"):
        return risk(tag)
    if tag == "transfer":
        return extra()
    if tag == "quality":
        return evidence(
            tag,
            [tag],
            [
                (m, "fast_bandcoarse-2")
                for m in [
                    "fast_elastic",
                    "fast_polish",
                    "fast_full",
                    "fast_bandcoarse-1",
                    "fast_bandzero-1",
                    "fast_bandhand-1",
                    "fast_bandrand-1",
                    "fast_policy1-1101",
                    "fast_policy1-1102",
                    "fast_policy1-1103",
                    "B5",
                ]
            ],
            False,
        )
    if tag == "route_total":
        return evidence(
            tag,
            ["route_original", "route_front", "flow_public", "route_recovery"],
            [
                ("turn", "expand"),
                ("turn", "still"),
                ("adaptive", "expand"),
                ("adaptive", "turn"),
                ("reserveshiftflow", "turn"),
                ("reserveflow", "turn"),
                ("reservecompactflow", "turn"),
                ("expand", "locked"),
            ],
        )
    if tag.startswith("route_"):
        return evidence(
            tag, [tag], [("adaptive", "turn"), ("reserveshiftflow", "turn")]
        )
    if tag == "dual_full":
        return evidence(tag, [tag], [("fast_bridge", "fast_base")])
    raise KeyError(tag)


if __name__ == "__main__":
    for x in sys.argv[1:]:
        process(x)
