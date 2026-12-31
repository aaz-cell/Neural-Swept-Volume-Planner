"""Audit the finite benchmark bracket using independent implementations.
Never called in a planner. Swapping an unresolved for a negative is forbidden.
"""

from bracket11 import *
from residual11 import negative
from portal11 import screen
from feasibility11 import optimistic
from atlas11 import Atlas
import outer11 as outer


def nav():
    j = ("nav", 0, "circle")
    g, tasks = prepare(j)
    b = partition("circle")[0]
    s = Solid(b, g)
    comp, r, n, _ = optimistic(g, b, 16)
    rows = []
    for (m, sc), task in zip(original(j), tasks):
        ep = np.c_[g.world(np.array(task[1:3])), np.full(2, g.origin[2])]
        code, v = screen(s, ep)
        start, end = comp(ep)
        rows.append(dict(uid=key(m), reach_a=start, reach_b=end, components=n, **v))
        assert start != end and code == 0 and abs(v["ball"] - r) < 1.0e-8
    write(OUT / "portal_nav_route.csv", rows)
    return {x["uid"] for x in rows}


def verify():
    rows = read(OUT / "joint_original.csv")
    neg = negative(False)
    alt = nav()
    open_set = {
        r["uid"] for r in read(OUT / "outer_independent.csv") if r["route"] == "1"
    }
    for tag in ["wall", "refine"]:
        base = read(OUT / f"outer_{tag}.csv")
        assert alt | {r["uid"] for r in base if r["route"] == "1"} == neg
        other = {
            r["uid"] for r in read(OUT / "portal_nav.csv") if r["portal_code"] == "0"
        }
        bad = {r["uid"] for r in read(OUT / "frozen.csv") if r["endpoint_bad"] == "1"}
        assert other | bad | {r["uid"] for r in base if r["local"] == "1"} == negative(
            True
        )
    expected = {r["uid"] for r in read(OUT / "frozen.csv") if r["front"] != "endpoint"}
    results = {r["uid"]: r for r in rows if r["front"] != "endpoint"}
    assert (
        set(results) == expected and len(rows) == len({x["uid"] for x in rows}) == 3850
    )
    replay = {r["uid"]: r for r in read(OUT / "interval_original.csv")}
    assert not set(replay) & neg
    out = []
    for uid, r in results.items():
        label = "unknown"
        item = {
            k: r[k]
            for k in [
                "dataset",
                "map",
                "name",
                "ms",
                "uid",
                "selected",
                "reason",
                "front",
                "coef_sha",
                "success",
                "lower",
                "audit_ms",
                "jerk",
                "duration",
                "length",
            ]
        }
        if uid in replay:
            q = replay[uid]
            assert (
                q["sha"] == r["coef_sha"]
                and q["code"] == "proved"
                and float(q["lower"]) >= SAFE
            )
            assert (
                r["success"] == "1"
                and float(r["ms"]) <= 500
                and float(r["lower"]) >= SAFE
                and not int(r["wrong"])
            )
            label = "verified"
            item.update(
                third_ms=q["ms"],
                third_lower=q["lower"],
                dynamic_upper=q["upper_dynamic"],
            )
        if uid in neg:
            assert r["success"] == "0"
            label = "nav_ball" if uid in alt else "cspace"
            if uid not in alt:
                item["also_open"] = int(uid in open_set)
        item["certificate"] = label
        out.append(item)
    assert len(out) == 3295
    write(OUT / "bracket_audit.csv", out)
    print("certificate evidence", collections.Counter(x["certificate"] for x in out))
    print(
        "timings including both replays",
        np.percentile(
            [
                float(r["ms"]) + float(r["audit_ms"]) + float(r.get("third_ms", 0))
                for r in out
            ],
            [50, 90, 95, 99],
        ),
    )
    print(
        "mean",
        np.mean(
            [
                float(r["ms"]) + float(r["audit_ms"]) + float(r.get("third_ms", 0))
                for r in out
            ]
        ),
    )


def replicate():
    outer.MODE = "wall"
    unknown = {
        x["uid"]
        for x in read(OUT / "joint_unseen.csv")
        if x["method"] == "bracket"
        and x["front"] != "endpoint"
        and x["reason"] == "front"
    }
    keep = [
        j
        for j in heldout()
        if any(
            u.startswith(j[0] + "." + j[1] + ".") and u.endswith("." + j[2])
            for u in unknown
        )
    ]
    rows = []
    for n in sorted({j[2] for j in keep}):
        f, k = 48, 256
        A = Atlas(n, f, k)
        code, mark, guard = outer.voxel_codes(n, f, k)
        for j in keep:
            if j[2] != n:
                continue
            g, t = load_new(j)
            group = {}
            for (m, _), task in zip(cache(j), t):
                if m["uid"] not in unknown:
                    continue
                for i, p in enumerate(g.world(np.array(task[1:3]))):
                    group[m["uid"], i] = np.r_[p, g.origin[2]]
            classify, meta = A.solve(g)
            gr, cost = outer.graph(g, code, mark, group)
            for uid in sorted({a for a, b in group}):
                x, y = classify(np.stack([group[uid, 0], group[uid, 1]]))
                u, v = gr[uid, 0], gr[uid, 1]
                rows.append(
                    dict(
                        uid=uid,
                        name=n,
                        map=j[1],
                        a=x,
                        b=y,
                        geos_a=u,
                        geos_b=v,
                        guard=guard,
                        margin=A.pad,
                        disconnected=int(x != y and u != v),
                        **cost,
                    )
                )
            print(j, len(rows), sum(z["disconnected"] for z in rows), flush=True)
    assert {x["uid"] for x in rows} == unknown
    write(OUT / "unseen_audit.csv", rows)


if __name__ == "__main__":
    for which in sys.argv[1:] or ["verify", "replicate"]:
        globals()[which]()
