"""Join negative evidence to raw tasks, never remove tasks from a denominator."""

from protocol import *
import shapely as sh
from synthetic11 import synth
from confirm11 import shapes


def screen(split):
    rows = []
    tag = "quality" if split == "quality" else "eval_" + split
    res = read(OUT / (tag + ".csv"))
    data = [r for r in res if r["method"] == "fast_bandcoarse-2"]
    assert len(data) == len(set(r["uid"] for r in data))
    for j, r in enumerate(data):
        i = int(r["uid"].split(".")[1])
        (n, q, t, o), m = synth(split, i)
        assert int(m["seed"]) == int(r["seed"]) and n == r["name"]
        a = q[[0, -1]]
        poly = sh.polygons(
            partition(n)[0] @ old.rot(a[:, 2]).transpose(0, 2, 1) + a[:, None, :2]
        )
        d = sh.distance(poly[:, None], sh.points(o)[None, :]).min(1)
        j0 = int(np.argmin(d))
        rows.append(
            dict(
                uid=r["uid"],
                name=n,
                dataset=r["dataset"],
                seed=r["seed"],
                split=split,
                reason=r["reason"],
                success=int(r["success"]),
                direct=int(r["success"] == "1" and r["steps"] == "0"),
                start=d[0],
                goal=d[1],
                endpoint=int(min(d) < SAFE),
                nearest_endpoint=j0,
            )
        )
    blocked = {r["uid"] for r in rows if r["endpoint"]}
    assert not any(v["uid"] in blocked and int(v["success"]) for v in res)
    print(
        split,
        len(rows),
        "endpoint",
        len(blocked),
        "direct",
        sum(e["direct"] for e in rows),
        "failures",
        sum(1 - e["success"] for e in rows),
    )
    return rows


def original_ceiling():
    shapes()
    topo = read(OUT / "route_topology.csv")
    for f, k in [(24, 128), (48, 256), (96, 512)]:
        topo.extend(read(OUT / f"atlas_{f}_{k}.csv"))
    blocked = {r["uid"] for r in topo if r["blocked"] == "1"}
    local = {r["uid"] for r in topo if r["local_blocked"] == "1"}
    bad = {r["uid"] for r in read(OUT / "frozen.csv") if r["endpoint_bad"] == "1"}
    nav = read(OUT / "nav_topology.csv")
    assert all(r["disconnected"] == "1" for r in nav if int(r["f"]) >= 8)
    assert not local & bad
    records = []
    for fam in ["original", "barnshape"]:
        if fam == "original":
            manifest = read(OUT / "frozen.csv")
            locals_ = [
                "baseline",
                "regression",
                "extra_original",
                "dual_full",
                "risk_original",
                "cross_original",
                "margin_original",
                "margin16",
                "local_original",
                "memo_original",
                "cert_original",
                "clock_original",
                "parity_original",
            ]
            routes_ = [
                "route_original",
                "route_front",
                "flow_public",
                "route_recovery",
                "joint_original",
                "allroute_original",
            ]
        else:
            for name in ("chisel11", "recess11", "jackal"):
                assert sh.Polygon(partition(name)[0]).convex_hull.contains(
                    sh.Point(0.0, 0.0)
                )
            manifest = read(OUT / "barnshape_manifest.csv")
            covers = [
                read(OUT / f"cylinder_cover_shape_{h}_{k}.csv")
                for h, k in ((8, 64), (16, 128), (32, 256))
            ]
            assert all(len(x) == 124 for x in covers)
            blocked = {r["uid"] for x in covers for r in x if r["blocked"] == "1"}
            local = {r["uid"] for x in covers for r in x if r["local_blocked"] == "1"}
            bad = {r["uid"] for r in covers[-1] if r["fixed"] == "1"}
            assert not local & bad
            locals_ = ["eval_barnshape", "extra_barnshape"]
            routes_ = ["route_barnshape"]
        for mode, tags, keys in [
            ("local", locals_, bad | local),
            ("route", routes_, blocked),
        ]:
            valid = [
                r
                for r in manifest
                if r["front"] == "repair"
                or (mode == "route" and r["front"] == "direct")
            ]
            admissible = {r["uid"] for r in valid}
            assert keys <= admissible
            for tag in tags:
                f = OUT / (tag + ".csv")
                if not f.exists():
                    continue
                entries = read(f)
                for (m,), cases in group(entries, "method").items():
                    assert {
                        r["uid"] for r in cases if r["uid"] in admissible
                    } == admissible
                    ok = {r["uid"] for r in cases if r["success"] == "1"}
                    assert not keys & ok, (fam, mode, tag, m, keys & ok)
                    for scope, part in [("all", valid)] + [
                        (k[0], x) for k, x in group(valid, "dataset").items()
                    ]:
                        u = {r["uid"] for r in part}
                        records.append(
                            dict(
                                family=fam,
                                protocol=mode,
                                tag=tag,
                                method=m,
                                dataset=scope,
                                n=len(u),
                                ok=len(ok & u),
                                fixed=len(bad & u) if mode == "local" else 0,
                                negative=len(keys & u),
                                upper_bound=len(u - keys),
                                unexplained=len(u - keys - ok),
                            )
                        )
            print(fam, mode, len(valid), len(keys), len(valid) - len(keys))
    write(OUT / "tables/ceilings.csv", records)


if __name__ == "__main__":
    original_ceiling()
    if "--all" in sys.argv:
        examples = [
            r
            for split in ("independent", "shapes", "test", "quality")
            for r in screen(split)
        ]
        write(OUT / "endpoint_geometry.csv", examples)
