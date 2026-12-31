"""A posteriori necessary conditions on the locked public sets.

This module is not imported by planning or inference. It constructs two
optimistic covers before joining any simulation output, including on tasks
where the planner returned a valid route. Negative labels never change the
score, the budget, or the sample population.
"""

from protocol import *
import sealed11
import bracket11
from atlas11 import Atlas
import outer11


def inputs(split):
    if split == "sealed":
        for i, g, cases in sealed11.stream():
            yield i, g, cases
    elif split == "unseen":
        reference = list(bracket11.heldout())
        for i, g, rows in bracket11.scenes(split):
            items = bracket11.cache(reference[i])
            assert all(m["uid"] == n["uid"] for (m, t), (n, s) in zip(rows, items))
            yield i, g, list(zip(items, [t for m, t in rows]))
    else:
        raise ValueError(split)


def conditions(g, cases, A):
    name = cases[0][0][0]["name"]
    cls, stat = A.solve(g)
    labels = {}
    anchors = {}
    body = partition(name)[0]
    for (m, s), t in cases:
        if m["front"] == "endpoint":
            continue
        uid = m["uid"]
        assert name == m["name"]
        row = dict(
            uid=uid,
            dataset=m["dataset"],
            map=m["map"],
            name=name,
            front=m["front"],
            components=stat[0],
            nodes=stat[1],
            edges=stat[2],
            f=A.f,
            k=A.k,
            pad=A.pad,
        )
        labels[uid] = row
        qs = {"route": np.c_[g.world(t[1:3]), np.zeros(2)]}
        if s is not None:
            qs["local"] = s[1][[0, -1]]
        for tag, q in qs.items():
            d = float(g.distances(body, q).min())
            row[tag + "_d"] = d
            if d < SAFE:
                assert tag == "local"
                row[tag] = "fixed"
                continue
            vals = cls(q)
            row[tag] = "blocked" if vals[0] != vals[1] else "possible"
            for j in (0, 1):
                anchors[uid, tag, j] = q[j]
    return labels, anchors


def cover(split, f=48, k=256):
    out = OUT / "outer_transfer" / split
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    As = {}
    geos = {}
    for i, g, cases in inputs(split):
        file = out / f"{i}_{f}_{k}.csv"
        if not file.exists():
            name = cases[0][0][0]["name"]
            if name not in As:
                As[name] = Atlas(name, f, k)
            a, anchors = conditions(g, cases, As[name])
            # Independent implementation used as a veto for every new exclusion,
            # plus a control map even for shapes with no negative prediction.
            cross = (
                any(
                    r.get(t) == "blocked"
                    for r in a.values()
                    for t in ("local", "route")
                )
                or name not in geos
            )
            if cross:
                if name not in geos:
                    geos[name] = outer11.voxel_codes(name, f, k)
                codes, mark, guard = geos[name]
                outer11.MODE = "refine"
                b, stat = outer11.graph(g, codes, mark, anchors)
                for u, t, j in anchors:
                    if j:
                        continue
                    a[u]["cross_" + t] = (
                        "blocked" if b[u, t, 0] != b[u, t, 1] else "possible"
                    )
                    a[u]["cross_pad"] = guard
                    a[u]["cross_nodes"] = stat["nodes"]
            # A single cover is sufficient mathematically, but certify a
            # disconnection in the report only if both computations agree.
            for r in a.values():
                for t in ["route", "local"]:
                    if t not in r:
                        continue
                    r["negative_" + t] = int(
                        r[t] == "fixed"
                        or (r[t] == "blocked" and r.get("cross_" + t) == "blocked")
                    )
            write(file, a.values())
        rows += read(file)
        if i % 8 == 0:
            print(split, i, len(rows), flush=True)
    assert (
        len({r["uid"] for r in rows})
        == len(rows)
        == {"sealed": 2129, "unseen": 975}[split]
    )
    write(OUT / f"reach_{split}_{f}_{k}.csv", rows)
    for t in ["route", "local"]:
        print(
            t,
            collections.Counter(
                (r[t], r.get("cross_" + t)) for r in rows if t in r and r[t]
            ),
            flush=True,
        )


def report(split, f=48, k=256):
    src = read(OUT / f"reach_{split}_{f}_{k}.csv")
    rows = []
    for scope, table in [
        (
            "route",
            (
                ["sealed_route", "allroute_sealed"]
                if split == "sealed"
                else ["joint_unseen"]
            ),
        ),
        (
            "local",
            (
                ["clock_sealed", "sealed_window", "parity_sealed"]
                if split == "sealed"
                else ["clock_unseen", "cert_unseen"]
            ),
        ),
    ]:
        base = {r["uid"]: r for r in src if r.get(scope)}
        for tag in table:
            a = read(OUT / (tag + ".csv"))
            for (m,), part in group(
                [x for x in a if x.get("front") != "endpoint"], "method"
            ).items():
                assert len(part) == len(base) and set(base) == {r["uid"] for r in part}
                for r in part:
                    v = base[r["uid"]]
                    if int(r["success"]):
                        assert (
                            v[scope] == "possible"
                            and v.get("cross_" + scope) != "blocked"
                        ), (r["uid"], m, v)
                for axis in ("name", "dataset", "all"):
                    for (lab,), b in (
                        group(part, axis).items()
                        if axis != "all"
                        else [(("all",), part)]
                    ):
                        blocked = sum(
                            int(base[r["uid"]]["negative_" + scope]) for r in b
                        )
                        fixed = sum(base[r["uid"]][scope] == "fixed" for r in b)
                        ok = sum(int(r["success"]) for r in b)
                        rows.append(
                            dict(
                                tag=tag,
                                scope=scope,
                                method=m,
                                axis=axis,
                                level=lab,
                                n=len(b),
                                success=ok,
                                upper=len(b) - blocked,
                                gap=len(b) - blocked - ok,
                                fixed=fixed,
                                disconnected=blocked - fixed,
                            )
                        )
    write(OUT / "tables" / f"reach_{split}.csv", rows)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "report":
            for d in ("unseen", "sealed"):
                report(d)
        else:
            cover(a)
