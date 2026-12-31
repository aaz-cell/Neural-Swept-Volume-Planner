"""Finite counterfactual coverage. Include end failures in every denominator."""

from protocol import *


def calc(tag):
    data = read(OUT / (tag + ".csv"))
    out = []
    cases = []
    for (ds,), a in [(("all",), data)] + list(group(data, "dataset").items()):
        rows = group(a, "uid")
        kinds = sorted(set(v["method"] for v in a))
        assert len(a) == len(rows) * len(kinds)
        score = np.array(
            [
                [int(x["success"]) for x in sorted(v, key=lambda x: x["method"])]
                for v in rows.values()
            ]
        )
        cost = np.array(
            [
                [float(x["ms"]) for x in sorted(v, key=lambda x: x["method"])]
                for v in rows.values()
            ]
        )
        queries = np.array(
            [
                [float(x["queries"]) for x in sorted(v, key=lambda x: x["method"])]
                for v in rows.values()
            ]
        )
        best = score.sum(0).argmax()
        valid = score.max(1)
        optimal = lambda x: np.where(
            np.logical_or(score, valid[:, None] == 0), x, np.inf
        ).argmin(1)
        # Time-based oracle is descriptive only; not training labels.
        j = optimal(cost)
        i = np.arange(len(score))
        u = optimal(queries)
        row = dict(
            dataset=ds,
            n=len(score),
            best=kinds[best],
            fixed=score[:, best].sum(),
            joint=valid.sum(),
            exclusive=sum(score.sum(1) == 1),
            endpoints=sum(
                all(x["reason"] == "endpoint" for x in v) for v in rows.values()
            ),
            attainable_gain=valid.mean() - score[:, best].mean(),
            enumerated_ms=cost.sum(1).mean(),
            fixed_ms=cost[:, best].mean(),
            known_min_ms=cost[i, j].mean(),
            known_min_queries=queries[i, u].mean(),
            fixed_queries=queries[:, best].mean(),
        )
        out.append(row)
        if ds == "all":
            print(tag, row)
            for k, (key_, g) in enumerate(rows.items()):
                cases.append(
                    dict(
                        uid=key_[0],
                        dataset=g[0]["dataset"],
                        map=g[0]["map"],
                        success=int(valid[k]),
                        covered=int(score[k].sum()),
                        offline_ms=cost[k].sum(),
                        best_if_success=kinds[j[k]] if valid[k] else "none",
                    )
                )
    write(OUT / "progress" / (tag + "_oracle.csv"), out)
    write(OUT / "progress" / (tag + "_oracle_cases.csv"), cases)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        calc(tag)
