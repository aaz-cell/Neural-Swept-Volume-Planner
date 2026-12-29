"""Off-clock labels at the visited states, never used for fitting or triggers."""

from solve6 import *
from train6 import loadall


def work(job):
    _, i = job
    sc, meta, _ = make6("test", i)
    result = []
    for k in ("M4", "M8"):
        rec, c, tr = run6(sc, k, predict=predict, record=True, teach=True)
        for x in tr:
            y = x["teacher"]["ys"]
            z = x["teacher"]["zs"]
            pred = x["pred"]

            def mae(w, v):
                return np.mean(abs(w - v))

            result.append(
                dict(
                    seed=meta["seed"],
                    method=k,
                    step=x["k"],
                    accepted=x["accepted"],
                    n=len(y),
                    predicted=int(pred is not None),
                    lambda_raw=mae(y, pred) if pred is not None else "",
                    lambda_final=mae(y, x["y"]),
                    z_raw=(
                        mae(z, recover(x["G"], pred, x["r"]))
                        if pred is not None
                        else ""
                    ),
                    z_final=mae(z, x["z"]),
                    actual=x["clearance"],
                    lower=x["lower"],
                    improvement=x["before"] - x["after"],
                    success=rec["success"],
                )
            )
    return result


if __name__ == "__main__":
    predict = loadall()
    rows = [
        r
        for g in batch6("replay", [("replay", i) for i in range(500)], work)
        for r in g
    ]
    save6("replay", rows)
    for k in ["M4", "M8"]:
        u = [r for r in rows if r["method"] == k and r["predicted"]]
        print(
            k,
            len(u),
            [
                np.mean([r[f] for r in u])
                for f in "lambda_raw lambda_final z_raw z_final".split()
            ],
        )
