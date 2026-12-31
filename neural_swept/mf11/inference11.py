"""Extra sensitivity statistics. Do not replace the primary map bootstrap."""

from stats11 import *
import itertools


def exact_sign(delta):
    # Under paired label exchange *by cluster*, condition on the absolute
    # map effects. Dynamic programming over every possible signed sum.
    values = np.rint(delta).astype(int)
    assert np.array_equal(values, delta)
    u = np.abs(values[values != 0])
    if not len(u):
        return 1.0
    dist = np.ones(1)
    for w in u:
        w = int(w)
        other = np.zeros(len(dist) + 2 * w)
        other[: len(dist)] += dist * 0.5
        other[-len(dist) :] += dist * 0.5
        dist = other
    assert np.isclose(dist.sum(), 1.0)
    x = np.arange(len(dist)) - len(dist) // 2
    return min(1.0, float(dist[np.abs(x) >= abs(values.sum())].sum()))


def test():
    rng = np.random.default_rng(118301)
    for i in range(144):
        x = rng.integers(-8, 9, size=1 + i % 12)
        d = abs(x.sum())
        outcomes = np.asarray(list(itertools.product((-1, 1), repeat=len(x)))) @ x
        assert np.mean(np.abs(outcomes) >= d) == exact_sign(x)
    print("144 exact comparisons of cluster sign distributions", flush=True)


PRIMARY = {
    "cross_original": [
        ("solid_cut", "solid"),
        ("solid", "proxy"),
        ("solid_cut", "proxy_cut"),
    ],
    "cross_unseen": [
        ("solid_cut", "solid"),
        ("solid", "proxy"),
        ("solid_cut", "proxy_cut"),
    ],
    "parity_original": [
        ("memo", "B2"),
        ("memo", "B5"),
        ("memo", "C6"),
        ("memo", "base"),
    ],
    "sealed_window": [
        ("dual_memo", "B2"),
        ("dual_memo", "C6"),
        ("dual_memo", "dual_base"),
    ],
    "sealed_route": [("bracket", "turn")],
    "boundroute_original": [("axial", "multi"), ("axial", "bracket")],
    "wave_original": [("bucket", "heap"), ("bucket", "axial")],
    "wave_unseen": [("bucket", "axial")],
    "wave_sealed": [("bucket", "heap"), ("bucket", "axial")],
    "common_original": [
        ("gate", "B2"),
        ("gate", "C6"),
        ("gate", "base"),
        ("gate", "batch"),
    ],
    "common_sealed": [("gate", "B2"), ("gate", "C6"), ("gate", "base")],
    "city_window": [("axial", "B2"), ("memo", "B2"), ("axial", "memo")],
    "city_route": [("bucket", "heap"), ("bucket", "axial")],
    "veto_original": [("checked", "nearest")],
    "together_original": [("shared", "checked")],
    "together_sealed": [("shared", "checked")],
    "oneclock_original": [
        ("gate", b) for b in ("B2", "B3", "B5", "C0", "C5", "C6", "base")
    ],
    "oneclock_sealed": [("gate", b) for b in ("B2", "B5", "C6", "base")],
    "oneclock_city": [("gate", "B2"), ("gate", "C6")],
}
for topic in ["original", "challenge", "transfer", "holdout"]:
    PRIMARY["risk_" + topic] = [
        ("net" + str(k), b) for k in range(1101, 1104) for b in ["full", "four"]
    ]
for topic in ["test", "public"]:
    PRIMARY["late_" + topic] = [
        ("sel" + str(k), b) for k in range(1101, 1104) for b in ["eight", "phase"]
    ]
for part in ("window", "route"):
    specs = json.loads(Path(__file__).with_name("maps2.json").read_text())
    PRIMARY["maps2_" + part + "_fresh"] = specs[part]["primary"]


def compute(tag, comparisons):
    src = TABLES / tag / "paired.csv"
    if not src.exists():
        raise FileNotFoundError(src)
    if tag in ("maps2_window_fresh", "maps2_route_fresh"):
        fresh = {
            r["file"] for r in read(OUT / "maps2" / "maps.csv") if not r["repeated"]
        }
        rows = [r for r in load([tag.removesuffix("_fresh")]) if r["map"] in fresh]
    else:
        rows = load([tag])
    by_method = {k[0]: v for k, v in group(rows, "method").items()}
    out = []
    records = {(x["method"], x["ref"]): x for x in read(src) if x["dataset"] == "all"}
    for k, j in comparisons:
        x = by_method[k]
        y = {r["uid"]: r for r in by_method[j]}
        sum_by_map = collections.Counter()
        for a in x:
            b = y[a["uid"]]
            sum_by_map[a["dataset"], a["map"]] += int(a["success"]) - int(b["success"])
            assert (a["dataset"], a["map"]) == (b["dataset"], b["map"])
        v = np.asarray(list(sum_by_map.values()), dtype=int)
        stat = records.get((k, j))
        if stat is None:
            stat = paired(x, list(y.values()))
        assert int(stat["win"]) - int(stat["loss"]) == v.sum() and int(
            stat["clusters"]
        ) == len(v)
        k_win = int((v > 0).sum())
        k_loss = int((v < 0).sum())
        lower = lambda metric: (
            float(stat[metric + "_lo"])
            if stat.get(metric + "_lo") not in (None, "")
            else np.nan
        )
        ni = lower("gain") > -0.01
        out.append(
            dict(
                tag=tag,
                cluster_wins=k_win,
                cluster_losses=k_loss,
                cluster_ties=len(v) - k_win - k_loss,
                cluster_p=exact_sign(v),
                ni_1pp=int(ni),
                gain_3pp_lower=int(lower("gain") >= 0.03),
                time_15_lower=int(ni and lower("time_reduction") >= 0.15),
                query_25_lower=int(
                    ni
                    and lower("query_reduction") >= 0.25
                    and lower("time_reduction") >= 0
                ),
                **stat
            )
        )
    return out


def run():
    rows = [r for name, p in PRIMARY.items() for r in compute(name, p)]
    best = 0.0
    for k, row in enumerate(sorted(rows, key=lambda r: r["cluster_p"])):
        best = max(best, (len(rows) - k) * row["cluster_p"])
        row["cluster_holm"] = min(best, 1.0)
    write(TABLES / "cluster_sensitivity.csv", rows)
    print("cluster checks", len(rows))


if __name__ == "__main__":
    test()
    if "test" not in sys.argv:
        run()
