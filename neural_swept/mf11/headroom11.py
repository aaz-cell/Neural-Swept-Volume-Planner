"""How much could a pure, zero-cost early rejection oracle save?

The computed maxima apply to a *fixed* costed execution trace. An algorithm
that changes directions, the verifier, or execution costs is outside this
comparison. They are not claims about all classifiers.
"""

from stats11 import *


def estimate(cost, ok, slack=0):
    # Allow exactly floor(n/100) failed formerly-successful trials in the
    # permissive diagnostic. A real NI claim would additionally require a CI.
    if not np.isfinite(cost).all() or (cost < 0.0).any():
        raise ValueError("bad work")
    good = cost[ok]
    extra = np.sort(good)[-slack:].sum() if slack else 0
    return (cost[~ok].sum() + extra) / cost.sum() if cost.sum() else 0.0


def bounds(tag, method):
    a = [r for r in load([tag]) if r["method"] == method]
    if not a:
        raise ValueError((tag, method))
    ok = arr(a, "success") == 1
    x = arr(a, "ms")
    units = dict(
        ms=x,
        with_audit=x + arr(a, "audit_ms", 0),
        inner=arr(a, "queries", 0),
        total_pairs=arr(a, "queries", 0)
        + arr(a, "integer_pairs", 0)
        + arr(a, "review_pairs", 0),
    )
    rows = []
    for key, z in units.items():
        row = dict(
            tag=tag,
            method=method,
            metric=key,
            n=len(a),
            ok=ok.sum(),
            baseline=z.mean(),
            expendable_failures=z[~ok].sum() / len(a),
            baseline_failures=(~ok).sum(),
            zero_loss=estimate(z, ok),
            drop_allowed=len(a) // 100,
            extreme=estimate(z, ok, len(a) // 100),
        )
        rows.append(row)
    return rows


def test():
    cost = np.array([4.0, 5.0, 1.0, 0.0])
    ok = np.array([1, 0, 1, 0], bool)
    assert (
        estimate(cost, ok) == 0.5
        and estimate(cost, ok, 1) == 0.9
        and estimate(cost, ok, 2) == 1.0
    )


def run(extra):
    test()
    pairs = [
        ("parity_original", "memo"),
        ("parity_sealed", "memo"),
        ("clock_unseen", "memo"),
        ("clock_ros2", "memo"),
    ]
    pairs.extend(
        ("boundwindow_" + s, "axial") for s in ["original", "sealed", "unseen", "ros2"]
    )
    if extra:
        pairs.extend(
            ("common_" + s, "gate")
            for s in ["original", "sealed", "unseen", "ros2", "city"]
        )
    out = [x for tag, m in pairs for x in bounds(tag, m)]
    write(TABLES / ("stopping_all.csv" if extra else "stopping.csv"), out)
    for r in out:
        if r["metric"] in ("ms", "total_pairs"):
            print(
                r["tag"], r["metric"], round(r["zero_loss"], 4), round(r["extreme"], 4)
            )


if __name__ == "__main__":
    run("full" in sys.argv)
