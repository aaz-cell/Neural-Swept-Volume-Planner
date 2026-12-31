"""Separate endpoint savings from repair on the same raster and contact sets."""

from collections import Counter
import sys
import numpy as np
from protocol import OUT, write, read, group
from stats11 import paired, metrics11
from inference11 import exact_sign

ORIG = ["order2_" + name for name in ("ros2", "bonn", "laserhold", "ipa")]


def contrast(a, b):
    stats = paired(a, b)
    x = {r["uid"]: r for r in b}
    totals = Counter()
    stats.update(same=0, non_time=0)
    for r in a:
        s = x[r["uid"]]
        delta = int(r["success"]) - int(s["success"])
        totals[r["dataset"], r["map"]] += delta
        if int(r["success"]) and int(s["success"]):
            stats["same"] += r["coef_sha"] == s["coef_sha"]
        stats["non_time"] += bool(delta) and "timeout" not in (r["reason"], s["reason"])
    stats["map_p"] = exact_sign(np.asarray(list(totals.values())))
    stats["saved_ms"] = sum(float(r["ms"]) for r in b) - sum(float(r["ms"]) for r in a)
    return stats


def grouping(tag):
    rows = read(OUT / (tag + ".csv"))
    byid = {
        u: {r["method"]: r for r in part} for (u,), part in group(rows, "uid").items()
    }
    arms = list(next(iter(byid.values())))
    assert len(rows) == len(arms) * len(byid)
    conditions = {"pooled": list(byid)}
    out = OUT / "tables" / tag
    if tag == "bins_window":
        meta = read(OUT / "bins" / "tasks.csv")
        assert len(meta) == 2560 and {
            m["uid"] for m in meta if m["front"] == "repair"
        } == set(byid)
        changes = [r for r in read(OUT / "bins" / "grids.csv") if r["view"] == "bins"]
        additive = {
            r["layout"]
            for r in changes
            if int(r["removed"]) == 0 and int(r["added"]) > 0
        }
        assert len(changes) == 20
        front = []
        for (view,), part in sorted(group(meta, "view").items()):
            assert len(part) == 1280
            front.append(
                dict(view=view, n=len(part), **Counter(m["front"] for m in part))
            )
            conditions[view] = [r["uid"] for r in part if r["front"] == "repair"]
            conditions[view + "_additive"] = [
                r["uid"]
                for r in part
                if r["front"] == "repair" and r["layout"] in additive
            ]
            for (body,), subset in group(part, "name").items():
                conditions[view + "_" + body] = [
                    r["uid"] for r in subset if r["front"] == "repair"
                ]
        write(out / "views_front.csv", front)
        # Matching by both query and body avoids duplicating newly invalid endpoints.
        matches = []
        for key, part in group(meta, "layout", "id", "name").items():
            layers = {r["view"]: r for r in part}
            assert len(part) == 2 and len(group(part, "src", "dst")) == 1
            a, b = layers["plain"], layers["bins"]
            record = dict(
                layout=a["layout"],
                name=a["name"],
                index=a["id"],
                additive=int(a["layout"] in additive),
                plain=a["front"],
                bins=b["front"],
                uid_plain=a["uid"],
                uid_bins=b["uid"],
            )
            if a["front"] == b["front"] == "repair":
                record.update(same_input=int(a["sha256"] == b["sha256"]))
                for method in arms:
                    x, y = [byid[m["uid"]][method] for m in (a, b)]
                    record[method] = int(y["success"]) - int(x["success"])
            matches.append(record)
        write(out / "views_match.csv", matches)
    stats = []
    contrasts = []
    for name, pop in conditions.items():
        early = []
        for uid in pop:
            x = byid[uid]
            flags = [int(x[m].get("at_end") or 0) for m in ("crop_joint", "pin_joint")]
            assert flags[0] == flags[1] or "timeout" in (
                x["crop_joint"]["reason"],
                x["pin_joint"]["reason"],
            )
            if flags[0]:
                assert not any(int(r["success"]) for r in x.values())
                early.append(uid)
        avoid = set(early)
        for scope, subset in [
            ("all", pop),
            ("immediate", early),
            ("remaining", [u for u in pop if u not in avoid]),
        ]:
            if not subset:
                continue
            items = {k: [byid[u][k] for u in subset] for k in arms}
            for k, b in items.items():
                stats.append(dict(group=name, scope=scope, method=k, **metrics11(b)))
                if k == "crop_joint":
                    continue
                result = contrast(items["crop_joint"], b)
                contrasts.append(dict(group=name, scope=scope, **result))
    # Family includes all secondary strata, even overlapping ones.
    running = 0
    for j, r in enumerate(sorted(contrasts, key=lambda r: r["map_p"])):
        running = max(running, r["map_p"] * (len(contrasts) - j))
        r["map_holm"] = min(1.0, running)
    write(out / "screen_summary.csv", stats)
    write(out / "screen_pairs.csv", contrasts)
    for r in contrasts:
        if r["ref"] == "detour_joint" and r["group"] in ("pooled", "bins"):
            print(
                tag,
                r["group"],
                r["scope"],
                r["n"],
                r["ok"],
                r["ref_ok"],
                *(
                    round(r[k], 4) if r[k] is not None else "NA"
                    for k in (
                        "time_reduction",
                        "time_reduction_lo",
                        "time_reduction_hi",
                        "saved_ms",
                    )
                ),
                flush=True
            )
    return stats, contrasts


def tests():
    def row(uid, m, t, success=0, reason="endpoint"):
        return dict(
            uid=str(uid),
            method=m,
            map=str(uid),
            dataset="dev",
            ms=t,
            queries=10.0,
            success=success,
            reason="ok" if success else reason,
            coef_sha="test" if success else "",
        )

    a = [row(0, "crop", 1), row(1, "crop", 2, 1), row(2, "crop", 2, 1)]
    b = [row(2, "ref", 3, 0, "timeout"), row(0, "ref", 4), row(1, "ref", 3, 1)]
    r = contrast(a, b)
    assert (
        r["win"] == r["common"] == r["same"] == 1
        and not r["loss"]
        and not r["non_time"]
    )
    assert r["saved_ms"] == 5.0 and r["time_reduction"] == 0.5
    b[0]["reason"] = "endpoint"
    assert contrast(a, b)["non_time"] == 1
    print("paired cost, coefficient, strict disagreement and projection checks passed")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            tests()
        elif arg == "historical":
            for tag in ORIG:
                grouping(tag)
        elif arg == "bins":
            grouping("bins_window")
        else:
            raise ValueError(arg)
