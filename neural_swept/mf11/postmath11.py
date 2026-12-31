"""Report the add-on numerical studies separately from the frozen primary tests."""

from paired_report11 import evidence
from stats11 import *

DEFAULT = Path(__file__).resolve().parent
GATES = json.loads((DEFAULT / "integer11.json").read_text())
BACKENDS = json.loads((DEFAULT / "subproblem11.json").read_text())
K.extend(
    k
    for k in (
        "integer_ms",
        "integer_pairs",
        "integer_intervals",
        "integer_dynamic",
        "integer_depth",
        "independent_inside",
        "hulls_ms",
        "status_truncated",
        "invalid_step",
        "review_poses",
        "review_pairs",
    )
    if k not in K
)


def publish(tag):
    if tag.startswith("boundwindow_"):
        pairs = GATES["primary"]["window"]
    elif tag.startswith("boundroute_"):
        pairs = GATES["primary"]["route"]
    elif tag.startswith("qp_"):
        pairs = BACKENDS["primary"]
    else:
        raise KeyError(tag)
    evidence(tag, [tag], pairs)
    v = load([tag])
    labels = []
    for (m,), a in group(v, "method").items():
        ok = [r for r in a if int(r["success"])]
        no = [r for r in a if not int(r["success"])]
        counts = collections.Counter(u["reason"] for u in no)
        wrong = sum(int(r.get("wrong") or 0) for r in a)
        assert not any(int(r.get("wrong") or 0) for r in ok)
        if tag.startswith("boundroute_") and m == "axial":
            assert all(r["integer_status"] == "ok" for r in ok)
        label = dict(
            tag=tag,
            method=m,
            n=len(a),
            ok=len(ok),
            rate=len(ok) / len(a),
            incorrect=wrong,
            clock=measure(a, "ms"),
            audit_extra=measure(a, "audit_ms"),
            p95=measure(a, "ms", lambda v: np.percentile(v, 95)),
            timeout=counts["timeout"],
            unresolved=sum(z for k, z in counts.items() if "unresolved" in k),
        )
        print(label, flush=True)
        labels.append(label)
    return labels


def overview():
    rows = []
    for kind in ("window", "route"):
        for split in GATES[kind]:
            rows += publish("bound" + kind + "_" + split)
    for split in ("dev", "original"):
        for budget in BACKENDS["budgets"]:
            rows += publish("qp_" + split + "_" + budget)
    write(TABLES / "postmath.csv", rows)
    raw = read(OUT / "subproblems.csv")
    check = []
    for (k,), a in group(raw, "method").items():
        for nominal in (True, False):
            values = [r for r in a if r["uid"].startswith("sim") == nominal]
            gap = arr(values, "gap")
            check.append(
                dict(
                    method=k,
                    domain="random" if nominal else "dev",
                    n=len(gap),
                    median=np.median(gap),
                    p95=np.quantile(gap, 0.95),
                    maximum=max(gap),
                    min_gap=min(gap),
                    solver_ms=measure(values, "ms"),
                    truncated=sum(
                        r["state"] in ("finite_limit", "no_step") for r in values
                    ),
                )
            )
    write(TABLES / "qp_accuracy.csv", check)
    for tag in [
        "qp_original_timed",
        "qp_original_diagnostic",
        "boundwindow_original",
        "boundroute_original",
        "boundwindow_sealed",
        "boundroute_sealed",
    ]:
        hist = load([tag])
        refname = {"qp": "cycle24", "boundroute": "bracket", "boundwindow": "memo"}[
            tag.split("_")[0]
        ]
        ref = {i["uid"]: i for i in hist if i["method"] == refname}
        comparison = []
        for (m,), a in group(hist, "method").items():
            matched = [
                r for r in a if int(r["success"]) and int(ref[r["uid"]]["success"])
            ]
            exact = sum(r["coef_sha"] == ref[r["uid"]]["coef_sha"] for r in matched)
            comparison.append(
                dict(
                    method=m,
                    reference=refname,
                    n=len(a),
                    joint=len(matched),
                    identical_polynomials=exact,
                    different_polynomials=len(matched) - exact,
                    from_timeout=sum(
                        ref[q["uid"]]["reason"] == "timeout" and int(q["success"])
                        for q in a
                    ),
                )
            )
        write(TABLES / tag / "identity.csv", comparison)


if __name__ == "__main__":
    if sys.argv[1:]:
        for k in sys.argv[1:]:
            publish(k)
    else:
        overview()
