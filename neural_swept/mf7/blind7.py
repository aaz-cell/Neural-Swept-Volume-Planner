"""Preselected 300 new known feasible scenes, four cooperative deadlines."""

import fast7, online7
from fast7 import *


def trial(arg):
    sp, i = arg
    sc, m, ref = scene7(sp, i)
    pairs = [
        (k, b)
        for k in ["M0", "M1", "M3", "M10", "M12", "Top3", "Rule2", "Rule3"]
        for b in [20, 35, 50, 100]
    ]
    np.random.default_rng(m["seed"]).shuffle(pairs)
    rows = []
    for k, b in pairs:
        r, c = run(sc, k, cap=b)
        audit(sc, r, c)
        rows.append(dict(**m, **r))
    return rows


if __name__ == "__main__":
    setup7([701])
    fast7.w = weights(online7.models[701][0]["N4"])
    online7.rank = fast_rank
    save(
        "blind",
        [
            x
            for g in batch("blind", [("blind", i) for i in range(300)], trial)
            for x in g
        ],
    )
