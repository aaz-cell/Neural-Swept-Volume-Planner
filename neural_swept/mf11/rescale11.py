"""Matched support retesting. No new candidates are passed to any online planner."""

from collections import Counter
from pathlib import Path
import hashlib, json, sys
import numpy as np
from protocol import OUT, SAFE, group, partition, read, write, dump, sha
from even4 import stream, root
from outer_int11 import witness
from veto11 import validate
from repair11 import audit
from integer11 import exact
from solid11 import Solid
from verified11 import Plan

P = Path(__file__).with_suffix(".json")
S = json.loads(P.read_text())
TAG = S["parent"]
FOLDER = OUT / "portability"
METHOD = S["method"]


def mark(g, sc, record):
    shape, q, t, _ = sc
    assert np.array_equal(g.origin, np.zeros(3)) and not g.discs
    b = partition(shape)[0]
    ends = q[[0, -1]]
    dd = g.distances(b, ends)
    if not np.isfinite(dd).all():
        raise ValueError("invalid endpoint distance")
    small = [witness(g, b, a) for a in ends]
    fixed = any(w is not None for w in small)
    if fixed and record["success"] == "1":
        raise ValueError("inconsistent endpoint and positive schedule")
    if any(w is not None and d >= SAFE for w, d in zip(small, dd)):
        raise ValueError("endpoint predicates disagree")
    return dict(
        start_distance=dd[0],
        end_distance=dd[1],
        start_witness=small[0],
        end_witness=small[1],
        strict=int(fixed),
        below=int(dd.min() < SAFE),
    )


def plan(g, sc, src, coeff, t, source_res):
    b = partition(sc[0])[0]
    c = coeff.copy()
    c[:, :, :2] *= g.r / source_res
    dst = hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
    results = dict(transport_sha=dst, src_sha=src["coef_sha"])
    # Log geometry independently of dynamics. An unresolved proof is a denial.
    q = Solid(b, g)
    code, h, bracket, _ = q.check(c, t)
    results.update(native=code, upper=bracket[1], native_lower=bracket[0])
    status, extra = validate(g, sc, sc[0], c, t, "chords")
    results.update(predicate=status)
    reason, data = audit(g, (sc[0], sc[1], t, sc[3]), c)
    results.update(replay=reason, dynamic_bound=data.get("dynamic", ""))
    proof = exact.verify(g, b, c, t)
    results.update(interval=proof["status"])
    ok = (
        code == 1
        and bracket[0] >= SAFE
        and status == reason == proof["status"] == "ok"
        and data["lower"] >= SAFE
    )
    if reason == "witness" and proof["code"] == 1:
        raise AssertionError(results)
    results["verified"] = int(ok)
    return results


def pair(a, b):
    x, y = a["meta"], b["meta"]
    t1, t2 = a["task"][2], b["task"][2]
    q1, q2 = a["task"][1], b["task"][1]
    same = all(x[k] == y[k] for k in ("segments", "block", "changed"))
    label = dict(match=int(same), exact_input=0)
    if not same:
        return label
    assert q1.shape == q2.shape
    err = max(
        abs(q1[:, :2] / a["g"].r - q2[:, :2] / b["g"].r).max(),
        abs(q1[:, 2] - q2[:, 2]).max(),
        abs(t1 - t2).max(),
    )
    label.update(error=err, exact_input=int(err < S["epsilon_for_association"]))
    return label


def family(g1, g2, items, index):
    archive = OUT / TAG
    pairs = {}
    fixed = []
    for i, g, tasks in items:
        with np.load(archive / f"accepted_{i}.npz", allow_pickle=False) as cache:
            for meta, sc in tasks:
                if sc is None:
                    continue
                assert g is g1 or g is g2
                uid = meta["uid"]
                r = index[uid]
                diag = mark(g, sc, r)
                plan0 = None
                if int(r["success"]):
                    assert r["archive"] == f"accepted_{i}.npz"
                    key = r["record"]
                    c, t = cache[key + "_c"], cache[key + "_t"]
                    assert (
                        hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        == r["coef_sha"]
                    )
                    plan0 = Plan(c, t)
                fixed.append(
                    dict(
                        uid=uid,
                        map=meta["map"],
                        src=meta["src"],
                        dst=meta["dst"],
                        name=meta["name"],
                        resolution=g.r,
                        success=r["success"],
                        reason=r["reason"],
                        **diag,
                    )
                )
                k = (meta["src"], meta["dst"])
                family = pairs.setdefault(k, {})
                assert (meta["name"], g.r) not in family
                family[meta["name"], g.r] = dict(
                    meta=meta, task=sc, r=r, g=g, plan=plan0, **diag
                )
    transfers = []
    for _, observations in pairs.items():
        for (name, size), a in observations.items():
            for (other, res), b in observations.items():
                if (name == other) == (size == res):
                    continue
                typ = name + "_" + str(size) + "_to_" + other + "_" + str(res)
                result = dict(
                    type=typ,
                    uid=a["meta"]["uid"],
                    target=b["meta"]["uid"],
                    map=a["meta"]["map"],
                    src_success=a["r"]["success"],
                    src_fixed=a["strict"],
                    dst_success=b["r"]["success"],
                    dst_fixed=b["strict"],
                    **pair(a, b),
                )
                if size == res and not result["exact_input"]:
                    raise ValueError("shape intervention changed support")
                if a["plan"] is not None and result["exact_input"]:
                    response = plan(
                        b["g"],
                        b["task"],
                        a["r"],
                        a["plan"].coefficients,
                        a["plan"].durations,
                        a["g"].r,
                    )
                    if response["verified"] and b["strict"]:
                        raise ValueError("inconsistent target pose")
                    result.update(response)
                transfers.append(result)
    return fixed, transfers


def run(limit=0):
    all_tasks = read(root / "tasks.csv")
    parent = OUT / (TAG + ".csv")
    index = {v["uid"]: v for v in read(parent) if v["method"] == METHOD}
    assert set(index) == {r["uid"] for r in all_tasks if r["front"] == "repair"}
    folder = FOLDER / ("pilot" if limit else "all")
    records, transfers = [], []
    spec = dict(
        config=sha(P),
        initial=sha(root / "tasks.csv"),
        archive=sha(parent),
        checker=sha(OUT / "axial11.so"),
    )
    if (folder / "frozen.json").exists():
        assert spec == json.loads((folder / "frozen.json").read_text())
    else:
        dump(folder / "frozen.json", spec)
    feed = iter(stream())
    for k, item in enumerate(feed):
        other = next(feed)
        g1, g2 = item[1], other[1]
        assert [g1.r, g2.r] == S["scale"] and np.array_equal(g1.a, g2.a)
        assert item[2][0][0]["map"] == other[2][0][0]["map"]
        table = folder / f"fixed_{k}.csv"
        result = folder / f"play_{k}.csv"
        if not table.is_file() or not result.is_file():
            x, y = family(g1, g2, [item, other], index)
            write(table, x)
            write(result, y)
        records.extend(read(table))
        transfers.extend(read(result))
        if k % 5 == 0:
            print(k, len(records), len(transfers), flush=True)
        if limit and k + 1 >= limit:
            break
    if not limit:
        assert len(records) == len(set(r["uid"] for r in records)) == len(index)
    print(
        "negative endpoints",
        Counter((r["resolution"], r["strict"], r["below"]) for r in records),
    )
    write(folder / "endpoint.csv", records)
    write(folder / "playback.csv", transfers)
    stat = []
    for (kind,), rows in sorted(group(transfers, "type").items()):
        ids = {(x["uid"], x["target"]) for x in rows}
        assert len(ids) == len(rows)
        good = [r for r in rows if r["exact_input"] == "1"]
        poses = [r for r in good if r["src_success"] == "1"]
        at_risk = [r for r in poses if r["dst_success"] == "0"]
        assert all(r.get("verified") in ("0", "1") for r in poses)
        count = lambda q, field: sum(int(v[field]) for v in q)
        metrics = dict(
            type=kind,
            total=len(rows),
            same_block=count(rows, "match"),
            same_input=len(good),
            max_error=max((float(r["error"]) for r in good), default=None),
            source=len(poses),
            target=count(good, "dst_success"),
            lost=len(at_risk),
            fixed_lost=count(at_risk, "dst_fixed"),
            verified_lost=count(at_risk, "verified"),
            played=count(poses, "verified"),
            witness=sum(r["replay"] == "witness" for r in poses),
            dynamic=sum(r["replay"] == "dynamic" for r in poses),
        )
        print(
            kind,
            metrics["same_input"],
            len(poses),
            metrics["played"],
            metrics["lost"],
            metrics["fixed_lost"],
            flush=True,
        )
        stat.append(metrics)
    write(folder / "summary.csv", stat)
    if not limit:
        write(OUT / "tables" / "portability.csv", stat)


if __name__ == "__main__":
    if sys.argv[1:] == ["pilot"]:
        run(2)
    elif sys.argv[1:] == ["all"]:
        run()
    else:
        raise SystemExit("pilot | all")
