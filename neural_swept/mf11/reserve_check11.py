"""Independent motion envelopes on the newly paired reserve comparison.

Read exact NPZ bytes and recompute the original map/outline links using the
same raw source identifiers. No extra work here can authorize a submission.
"""

import json, sys
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from clock11 import dataset
from protocol import OUT, read, write, dump, group, parallel, sha, partition
import reserve11 as R

here = Path(__file__).parent
require = R.require


def job(args):
    uid_list, description, stamp, base, archive, items = args
    path = base / "maps" / (archive + ".json")
    header = dict(
        stamp=stamp,
        geometry=description["signature"],
        archive=sha(base.parent.parent / base.name / archive),
    )
    if path.exists():
        obj = json.loads(path.read_text())
        require(header == obj["header"], "checkpoint drift")
        return obj["rows"]
    a = description["bitmap"]
    h, w = a.shape
    pitch = round(R.U * Q(description["cell"]))
    require(
        max(h, w) * abs(R.U * Q(description["cell"]) - pitch) < 16,
        "physical pitch error budget",
    )
    grid = (
        tuple(row.tobytes() for row in a),
        pitch,
        pitch * w,
        pitch * h,
        description["discs"],
        tuple(map(Q, description["origin"])),
    )
    meta = dict(uid_list)
    by = {}
    with np.load(base.parent.parent / base.name / archive, allow_pickle=False) as z:
        for x in items:
            uid = x["uid"]
            name = x["name"]
            key = x["record"]
            c = z[key + "_c"]
            t = z[key + "_t"]
            b = c.tobytes() + t.tobytes()
            ident = x["coef_sha"]
            require(
                R.digest(b) == ident and c.shape == (len(t), 6, 3), "proposal binding"
            )
            if (uid, ident) not in by:
                task = meta[uid]
                require(task["name"] == name, "body identity")
                res = R.P["prove"](b, task, grid)
                require(res["status"] == "verified", "new nominal proof")
                polys = [
                    R.P["controls"]([tuple(map(Q, v)) for v in coeff], Q(dt), 0)
                    for dt, coeff in zip(t, c)
                ]
                extra = R.bounds(name, polys, grid)
                by[uid, ident] = dict(
                    uid=uid,
                    grid=x["dataset"] + "/" + x["map"],
                    name=name,
                    sha=ident,
                    arms=[],
                    segments=len(t),
                    verified=res["leaves"],
                    **extra
                )
            by[uid, ident]["arms"].append(x["method"])
    out = []
    for row in by.values():
        row["arms"] = ",".join(sorted(row["arms"]))
        out.append(row)
    dump(path, dict(header=header, rows=out))
    return out


def replay(part):
    tag = "reserve_" + part
    base = OUT / "portable" / tag
    manifest = OUT / (tag + ".csv")
    approved = [r for r in read(manifest) if int(r["success"])]
    records = group(approved, "archive")
    seen = {(z["uid"], z["method"]): z["coef_sha"] for z in approved}
    require(len(seen) == len(approved) > 0, "incomplete")
    dependencies = [
        "reserve_check11.py",
        "reserve11.py",
        "reserve11.json",
        "verify_capsule11.py",
        "depthband11.py",
        "scope11.py",
        "corner_proof11.py",
        "notch_cert11.py",
        "proof_inputs11.json",
    ]
    stamp = sha(manifest) + R.digest(
        b"".join((here / f).read_bytes() for f in dependencies)
    )
    tasks = []
    for i, g, batch in dataset(part):
        archive = "accepted_" + str(i) + ".npz"
        items = records.pop((archive,), [])
        if not items:
            continue
        info = []
        require(g.origin[2] == 0.0 and min(g.a.shape) > 0, "raw map frame")
        for meta, sc in batch:
            if sc is None:
                continue
            name, q, t, _ = sc
            polygon = partition(name)[0].tolist()
            # Only the fifth crossover adds a new orthogonal body.
            if name == "bay11":
                from even5 import plan

                require(polygon == plan.design[name], "unbound fringe")
                R.P["LOCK"]["bodies"].setdefault(name, polygon)
            require(R.P["LOCK"]["bodies"][name] == polygon, "body mismatch")
            info.append(
                (
                    meta["uid"],
                    dict(
                        name=name,
                        times=t.tolist(),
                        start=q[0].tolist(),
                        goal=q[-1].tolist(),
                    ),
                )
            )
        sig = R.digest(
            g.a.tobytes()
            + np.array([*g.a.shape, g.r, *g.origin, g.discs], dtype="<f8").tobytes()
            + json.dumps(info, separators=(",", ":")).encode()
        )
        geometry = dict(
            bitmap=g.a, origin=g.origin.tolist(), cell=g.r, discs=g.discs, signature=sig
        )
        tasks.append((info, geometry, stamp, base, archive, items))
    require(not records, "map missing")
    print("reserve replays", part, len(tasks), len(approved), flush=True)
    out = [
        r
        for batch in parallel(job, sorted(tasks, key=lambda x: -len(x[-1])))
        for r in batch
    ]
    index = {(r["uid"], a): r["sha"] for r in out for a in r["arms"].split(",")}
    require(
        index == seen and len(index) == sum(len(r["arms"].split(",")) for r in out),
        "reserve proof scope",
    )
    write(base / "checks.csv", sorted(out, key=lambda r: (r["uid"], r["sha"])))
    result = dict(
        campaign=part,
        proofs=len(out),
        releases=len(approved),
        unresolved=sum(r["undecided"] > 0 for r in out),
        max_depth=max(r["depth"] for r in out),
        exhausted=sum(r["exhausted"] for r in out),
        verified_leaves=sum(r["verified"] for r in out),
        stamp=stamp,
    )
    print(result, flush=True)
    dump(base / "summary.json", result)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        replay(part)
