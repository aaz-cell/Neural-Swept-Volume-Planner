"""Short offline round trip with full geometry, rejection and one route."""

from certified11 import *
from bracket11 import execute
from replay11 import check
from route11 import prepare


def exercise():
    j = ("barn", 0, "jackal")
    g, tasks = prepare(j)
    z = {}
    r = execute(g, tasks[0], j[2], cap=500.0, record=z)
    assert r["success"] and len(z["c"]) == len(z["t"])
    ends = np.c_[g.world(np.array(tasks[0][1:3])), np.full(2, np.pi * 0.5)]
    assert check(g, partition(j[2])[0], z["c"], z["t"], ends)["code"] == "proved"
    local = []
    for j in list(old.spec())[:12]:
        g, p = load(j)
        for m, sc in p:
            if sc is None:
                continue
            for method in ("dual_base", "dual_memo"):
                r, c = protect(g, sc, method)
                assert (c is not None) == bool(r["success"])
                if c is not None:
                    assert (
                        r["lower"] >= SAFE and r["dual_queries"] > 0 and r["ms"] <= 35
                    )
                local.append(dict(uid=key(m), method=method, **r))
            assert protect(g, sc, cap=0.0001)[1] is None
    assert len(local) > 0 and any(r["success"] for r in local)
    print(
        "route triple replay, strict local releases / attempts",
        sum(r["success"] for r in local),
        len(local),
    )
    write(OUT / "smoke_certified.csv", local)


if __name__ == "__main__":
    exercise()
