"""Reconcile two sets of *different* trajectories by immutable task.

Never join a C6 polynomial to MF11 as a warm start. These counts measure
which frozen launches could be solved again from the unchanged initial Q.
"""

from pathlib import Path
from collections import Counter
import base64, gzip, hashlib, json, zlib
import numpy as np
from protocol import (
    OUT,
    group,
    read,
    write,
    dump,
    sha,
    old,
    partition,
    basis,
    parallel,
    HIST,
    key,
)
from linkbook11 import interval

TARGET = OUT / "tables" / "after"
SETTINGS = dict(
    version="11.172",
    seed=121720,
    levels=16,
    bootstrap=10000,
    filter="C6 point passes, all 1659 archived area witnesses. Counterfactual comparison from the same *initial* curves. No historical wall time comparison.",
)


def independent(batch):
    d, f, rows = batch
    g = old.dataset(d, int(f) if d in ("barn", "nav") else f)[0].setup()
    out = []
    for uid, body, record, m in rows:
        b = zlib.decompress(base64.b64decode(record, validate=True))
        assert hashlib.sha256(b).hexdigest() == m["sha"]
        v = np.frombuffer(b, "<f8")
        n = len(v) // 19
        c, t = v[: 18 * n].reshape(n, 6, 3), v[18 * n :]
        k = int(m["segment"])
        u = int(m["numerator"]) / int(m["denominator"])
        sample = np.vstack(
            [
                (
                    basis(
                        t[:, None] * np.linspace(0, 1, SETTINGS["levels"] + 1)[None, :]
                    )
                    @ c
                ).reshape(-1, 3),
                basis(np.array([u * t[k]])) @ c[k],
            ]
        )
        vals = g.distances(partition(body)[0], sample)
        assert np.isfinite(vals).all() and vals[-1] < int(m["upper_um"]) * 1e-6 + 1e-10
        if m["lower_um"]:
            assert vals.min() >= int(m["lower_um"]) * 1e-6 - 1e-10
        out.append([uid, float(vals[-1]), float(vals[:-1].min())])
    return out


def main():
    folder = OUT / "portable"
    original = {
        key(r): r
        for r in read(HIST / "public.csv")
        if r["method"] == "C6" and r["front"] == "repair"
    }
    points = {r["uid"]: r for r in read(OUT / "tables/before/timecloud.csv")}
    post = {r["uid"]: r for r in read(folder / "after/checks.csv")}
    severe = {r["uid"]: r for r in read(folder / "components/checks.csv")}
    assert (
        len(severe) == 1659 and len(post) == 2502 and original.keys() == points.keys()
    )
    assert all(
        r["point_resolved"] == "1" and not r["changed"] and not int(r["knot_unknown"])
        for r in post.values()
    )
    assert severe.keys() == {k for k, u in post.items() if u["legacy"] == "witness"}
    single = read(folder / "severity/checks.csv")
    assert len(single) == len(severe) and all(
        all(severe[r["uid"]][f] == v for f, v in r.items()) for r in single
    )
    evidence = {r["uid"]: r for r in read(folder / "evidence/checks.csv")}
    campaign = json.loads(
        gzip.decompress((folder / "capsule_after.json.gz").read_bytes())
    )["cases"]
    batches = [
        (
            d,
            f,
            [
                (r["uid"], post[r["uid"]]["body"], campaign[r["uid"]]["trajectory"], r)
                for r in a
            ],
        )
        for (d, f), a in group(severe.values(), "dataset", "map").items()
    ]
    checks = {u: (a, b) for v in parallel(independent, batches) for u, a, b in v}
    assert checks.keys() == severe.keys()
    rows = []
    for uid, m in original.items():
        grid = m["dataset"] + "/" + m["map"]
        pre = points[uid]
        ev = evidence[uid]
        p = post.get(uid, {})
        s = severe.get(uid, {})
        assert ev["grid"] == grid and (uid in post) == (m["point_ok"] == "1")
        assert p.get("legacy", "") == m["grid_reason"]
        v = dict(
            uid=uid,
            dataset=m["dataset"],
            map=m["map"],
            cluster=grid,
            body=m["name"],
            point=int(m["point_ok"]),
            initial=pre["origin"],
            pass_before=int(pre["g5"]),
            window=ev["window"],
            route=ev["route"],
            legacy=m["reason"],
            upper_first=m["grid_upper"],
            after=p.get("status", ""),
            status=m["grid_reason"] or "no_point_pass",
            historical_success=int(m["success"]),
            possible=int(ev["window"] == "plan"),
            witness=int(uid in severe),
            hidden=int(p.get("status") == "interior"),
            overlap=int(s.get("state") == "overlap"),
        )
        if s:
            assert s["state"] in ("overlap", "clearance") and p["sha"] == s["sha"]
            v.update(
                segment=s["segment"],
                sha=s["sha"],
                area=s["cells_state"],
                wall=s["boundary_state"],
                lo=s["lower_um"],
                hi=s["upper_um"],
                witness_m=checks[uid][0],
                grid_m=checks[uid][1],
            )
        rows.append(v)
    # Two independent protocols with non-overlapping timing scopes.
    for file in ["cross_original", "jointcover_original"]:
        for (a,), ls in group(read(OUT / (file + ".csv")), "method").items():
            col = ("cross_" if file == "cross_original" else "joint_") + a
            lookup = {r["uid"]: int(r["success"]) for r in ls}
            assert len(ls) == len(rows) == len(lookup)
            for r in rows:
                r[col] = lookup[r["uid"]]
                assert not r[col] or r["possible"]
    write(TARGET / "launch.csv", rows)
    w = [r for r in rows if r["witness"]]
    segments = [
        ("all", "all", rows),
        ("C6_point", "all", [r for r in rows if r["point"]]),
        ("C6_witness", "all", w),
    ]
    for k in [
        "dataset",
        "area",
        "wall",
        "body",
        "initial",
        "after",
        "hi",
        "pass_before",
        "window",
        "route",
    ]:
        segments += [
            ("C6_witness_" + k, z[0], items) for z, items in group(w, k).items()
        ]
    for k in ["status", "legacy", "window"]:
        segments += [("C6_" + k, z[0], items) for z, items in group(rows, k).items()]
    summary = []
    for measure, cat, ls in segments:
        line = dict(
            measure=measure, group=cat, n=len(ls), maps=len(group(ls, "cluster"))
        )
        for k in [k for k in rows[0] if k.startswith(("joint_", "cross_"))] + [
            "possible",
            "historical_success",
            "point",
            "witness",
            "hidden",
            "overlap",
        ]:
            line[k] = sum(r[k] for r in ls)
        if line["maps"] > 1:
            for k in ("joint_gate_joint", "hidden", "witness"):
                line.update(interval(ls, k, SETTINGS["seed"]))
        summary.append(line)
    write(TARGET / "summary.csv", summary)
    cases = Counter((r["initial"], r["after"]) for r in rows if r["point"])
    write(
        TARGET / "transitions.csv",
        [dict(start=a, end=b, n=n) for (a, b), n in cases.items()],
    )
    dump(
        TARGET / "settings.json",
        dict(
            **SETTINGS,
            source=sha(HIST / "public.csv"),
            after=sha(folder / "after/checks.csv"),
            result=sha(folder / "components/checks.csv"),
            sample_count=sum(
                (int(post[r["uid"]]["segments"]) * (SETTINGS["levels"] + 1) + 1)
                for r in w
            )
        ),
    )
    print(
        "checked",
        len(rows),
        "historical",
        len(post),
        "confirmed",
        len(w),
        "transitions",
        cases,
        flush=True,
    )
    for line in summary:
        if line["measure"] == "C6_witness":
            print(line, flush=True)


if __name__ == "__main__":
    main()
