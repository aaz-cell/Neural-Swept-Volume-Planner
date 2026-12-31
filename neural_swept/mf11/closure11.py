"""Offline witness book. Every affirmative row has an actual plan, not a union of labels.

This program joins and checks witnesses only after all online experiments.
Negative information and the resulting book never feed action selection.
"""

import os

os.environ.setdefault("MF11_TUBE", "axial")
import dyadic11 as exact
from clock11 import dataset
from certified11 import *
from threshold11 import threshold
from trial11 import scene_hash
from block import joints
from collections import Counter
from pathlib import Path
from contextlib import ExitStack

ROOT = OUT / "closed"
LAST = "random.random512-25-0.map.1712"


def index():
    index = collections.defaultdict(list)
    for tag, variants in [
        ("parity_original", ["memo", "base"]),
        ("cert_original", ["dual_memo", "hull_memo", "dual_base"]),
        ("clock_original", ["memo", "base"]),
        ("dual_full", ["fast_bridge", "fast_base"]),
    ]:
        data = read(OUT / (tag + ".csv"))
        for k in variants:
            for r in data:
                if k == r["method"] and int(r["success"]) and r.get("archive"):
                    index[r["uid"]].append((tag, k, r))
    for tag in ["within", "overlap", "ramp"]:
        for r in read(OUT / (tag + ".csv")):
            if r["status"] == "proved":
                index[r["uid"]].append((tag, "offline", r))
    index[LAST].append(("cones", "offline", {}))
    return index


def provenance(uid, t, entry, opened, context):
    tag, k, r = entry
    if tag == "cones":
        path = OUT / tag / "certified.npz"
    elif tag == "within":
        path = OUT / tag / (uid + ".npz")
    else:
        path = OUT / tag / r["archive"]
    if path not in opened:
        opened[path] = context.enter_context(np.load(path, allow_pickle=False))
    data = opened[path]
    if tag == "within":
        rec = f"path_{r['resolution']}_{r['yaw']}"
        c, h = lift(data[rec], t)
    elif k == "offline":
        c, h = data["c"], data["t"]
        rec = "c,t"
    else:
        rec = r["record"]
        c, h = data[rec + "_c"], data[rec + "_t"]
        assert hashlib.sha256(c.tobytes() + h.tobytes()).hexdigest() == r["coef_sha"]
    return (
        c,
        h,
        dict(source=tag, variant=k, archive=str(path.relative_to(OUT)), key=rec),
    )


def check(g, sc, c, t):
    name, q, t0, o = sc
    b = partition(name)[0]
    p = joints(c, t)
    assert (
        len(t) == len(c)
        and np.isfinite(c).all()
        and np.isfinite(t).all()
        and min(t) > 0
    )
    err = max(
        abs(p[0, -1] - bc0(q)[3:]).max(),
        abs(p[1, 0] - bc0(q)[:3]).max(),
        abs(p[0, :-1] - p[1, 1:]).max(initial=0.0),
    )
    dt = abs(sum(t) - sum(t0))
    assert err < 1.0e-7 and dt < 1.0e-8
    tic = now()
    d = exact.verify(g, b, c, t, limit=10000000)
    entry = dict(
        integer=d["status"],
        intervals=d["intervals"],
        integer_pairs=d["pairs"],
        join_error=err,
        time_error=dt,
        duration=sum(t),
        segments=len(t),
        initial_segments=len(t0),
        proof_ms=ms(tic),
    )
    status, info = limits(c, t)
    native = Solid(b, g, gate=1)
    code, _, bounds, _ = native.check(c, t, depth=16)
    lo, hi = bounds[:2]
    entry.update(
        upper=hi,
        lower=lo,
        dynamics=int(min(status)),
        ratio_bound=info[:, 1].max(),
        native=code,
    )
    if d["code"] != 1 or code != 1 or lo < SAFE or not (status == 1).all():
        return False, entry
    # Fresh calls, not the replay columns of the corresponding benchmark.
    why, oldcheck = audit(g, (name, q, t, o), c)
    result, lo2, hi2, calls, _ = threshold(g, b, c, t)
    entry.update(
        review=why,
        independent=result,
        independent_lower=lo2,
        legacy_lower=oldcheck.get("lower"),
        calls=calls,
        total_ms=ms(tic),
    )
    if why != "ok" or oldcheck["lower"] < SAFE or result != "ok" or lo2 < SAFE:
        return False, entry
    return True, entry


def group_report(rows):
    out = []
    for ds, part in [("all", rows)] + [
        (k[0], z) for k, z in group(rows, "dataset").items()
    ]:
        labels = Counter(r["outcome"] for r in part)
        out.append(
            dict(
                dataset=ds,
                n=len(part),
                **labels,
                upper=len(part)
                - sum(
                    labels[k]
                    for k in ("fixed_endpoint", "nav_ball", "duration", "geometry_path")
                ),
            )
        )
    write(OUT / "tables" / "closure.csv", out)
    print(out[0])


def main():
    pin()
    assert exact.tube == "axial"
    idx = index()
    out = []
    frozen = {r["uid"]: r for r in read(OUT / "window_audit.csv")}
    for i, g, tasks in dataset("original"):
        ck = ROOT / f"map_{i}.csv"
        arch = ROOT / f"map_{i}.npz"
        if not tasks:
            continue
        if not ck.exists() or not arch.exists():
            opened = {}
            part = []
            buffers = {}
            reject = []
            with ExitStack() as context:
                for m, sc in tasks:
                    uid = m["uid"]
                    rec = frozen[uid]
                    assert sc is not None
                    row = dict(
                        uid=uid,
                        dataset=m["dataset"],
                        map=m["map"],
                        shape=m["name"],
                        inputs=scene_hash(sc),
                        outcome=rec["negative"] or "unresolved",
                    )
                    if rec["negative"]:
                        assert not idx[uid]
                    for entry in idx[uid]:
                        c, t, a = provenance(uid, sc[2], entry, opened, context)
                        ok, z = check(g, sc, c, t)
                        if not ok:
                            reject.append(dict(uid=uid, **a, **z))
                            continue
                        label = "case_" + str(len(part))
                        row.update(
                            **a,
                            **z,
                            outcome="feasible",
                            book=arch.name,
                            label=label,
                            hash=hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest(),
                        )
                        buffers[label + "_c"] = c
                        buffers[label + "_t"] = t
                        break
                    if row["outcome"] == "unresolved":
                        print("unresolved", uid, flush=True)
                    part.append(row)
            b = io.BytesIO()
            np.savez_compressed(b, **buffers)
            atomic(arch, b.getvalue())
            if reject:
                write(ROOT / f"failed_{i}.csv", reject)
            write(ck, part)
        batch = read(ck)
        with np.load(arch, allow_pickle=False) as store:
            assert len(batch) == len(tasks)
            for (m, sc), r in zip(tasks, batch, strict=True):
                assert r["inputs"] == scene_hash(sc) and r["uid"] == m["uid"]
                if r["outcome"] == "feasible":
                    label = r["label"]
                    assert r["integer"] == r["review"] == r["independent"] == "ok"
                    c, t = store[label + "_c"], store[label + "_t"]
                    assert (
                        r["hash"]
                        == hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                    )
        out += batch
        if i % 50 == 0 or i >= 300:
            print(i, len(out), flush=True)
    assert len(out) == len(frozen) == 3050 and {r["uid"] for r in out} == set(frozen)
    write(OUT / "closure.csv", out)
    group_report(out)


if __name__ == "__main__":
    main()
