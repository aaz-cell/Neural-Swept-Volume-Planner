"""MF11.98. Paired threshold replays on unchanged MF11.97 inputs.
Single thread only. The callback does not modify the collection schedule. No trajectory can be published from this test.
"""

import gc, hashlib, os, resource, sys, time
import numpy as np
from pathlib import Path
from clock11 import dataset, partition
from protocol import OUT, read, write, dump
import threshold11 as T
import shapely as sh


def leg(a, b, c, t, tag):
    if tag not in ("line", "points"):
        raise ValueError(tag)
    return measure(a, b, c, t, tag == "line")


wall = time.perf_counter_ns


def measure(a, b, c, t, line):
    # Do not change CPython's collection policy or trigger a collection.
    elapsed = [0, 0, 0]
    times = [0, 0, 0]
    counters = [0, 0, 0]

    def observe(phase, info):
        j = info["generation"]
        if phase == "start":
            times[j] = wall()
        else:
            elapsed[j] += wall() - times[j]
            counters[j] += 1

    gc.callbacks.append(observe)
    try:
        bef = resource.getrusage(resource.RUSAGE_THREAD)
        start = time.thread_time_ns()
        j = wall()
        status = T.threshold(a, b, c, t, chords=line)
        dur = wall() - j
        cpu = time.thread_time_ns() - start
        aft = resource.getrusage(resource.RUSAGE_THREAD)
    finally:
        gc.callbacks.remove(observe)
    return status, dict(
        ms=dur * 1.0e-6,
        cpu=cpu * 1.0e-6,
        vol=aft.ru_nvcsw - bef.ru_nvcsw,
        invol=aft.ru_nivcsw - bef.ru_nivcsw,
        gc_ms=sum(elapsed) * 1.0e-6,
        **{"gen" + str(i): v for i, v in enumerate(counters)},
    )


def main():
    stage = OUT / "uniform_boxes"
    path = OUT / "replication" / "hull" / sys.argv[1]
    path.mkdir(parents=True, exist_ok=True)
    spec = dict(
        cpu=sorted(os.sched_getaffinity(0)),
        seed=119801,
        geos=sh.geos_version_string,
        shapely=sh.__version__,
        gc_policy=list(gc.get_threshold()),
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    assert len(spec["cpu"]) == 1 and gc.isenabled()
    dump(path / "setup.json", spec)
    book = {(r["uid"], r["method"]): r for r in read(stage.with_suffix(".csv"))}
    data = []
    first = True
    for i, g, items in dataset("original"):
        filename = stage / f"accepted_{i}.npz"
        with np.load(filename, allow_pickle=False) as a:
            for meta, task in items:
                if task is None:
                    continue
                uid = meta["uid"]
                b = partition(meta["name"])[0]
                for m in ("gate", "base"):
                    row = book[uid, m + "_shared"]
                    if row["success"] != "1":
                        continue
                    matched = book[uid, m]
                    index = row["record"]
                    assert (
                        filename.name == row["archive"] and row["name"] == meta["name"]
                    )
                    c, t = a[index + "_c"], a[index + "_t"]
                    assert (
                        hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        == row["coef_sha"]
                    )
                    if first:
                        for arm in ["points", "line"]:
                            leg(g, b, c, t, arm)
                        first = False
                    lost = matched["success"] != "1"
                    # Every shared-tree success once, flagged differences seven more times.
                    for rep in range(8 if lost else 1):
                        order = np.random.default_rng(
                            spec["seed"]
                            + i * 100000
                            + int(meta["id"]) * 10
                            + rep
                            + (m == "gate") * 10000
                        ).permutation(["points", "line"])
                        ref = None
                        for k, arm in enumerate(order):
                            s, r = leg(g, b, c, t, arm)
                            if ref is None:
                                ref = s
                            assert (
                                s == ref
                                and s[0] == "ok"
                                and s[3] == int(row["veto_hull_calls"])
                            ), (s, ref, row["veto_hull_calls"])
                            data.append(
                                dict(
                                    uid=uid,
                                    method=m,
                                    rep=rep,
                                    order=k,
                                    geometry=arm,
                                    source_ms=matched["veto_hull_ms"],
                                    coef_sha=row["coef_sha"],
                                    lost=int(lost),
                                    segments=len(t),
                                    vertices=len(b),
                                    calls=s[3],
                                    depth=s[4],
                                    **r,
                                )
                            )
        if i % 50 == 0:
            print(i, len(data), flush=True)
    write(path / "cost.csv", data)
    summary = []
    for group in ["all", "losses"]:
        for arm in ("points", "line"):
            y = [
                r
                for r in data
                if (not r["rep"] if group == "all" else r["lost"])
                and r["geometry"] == arm
            ]
            x = np.array([r["ms"] for r in y])
            if not len(y):
                continue
            d = dict(
                group=group,
                arm=arm,
                n=len(y),
                avg=x.mean(),
                median=np.median(x),
                p95=np.percentile(x, 95),
                p99=np.percentile(x, 99),
                worst=x.max(),
                gen0=sum(v["gen0"] for v in y),
                gen1=sum(v["gen1"] for v in y),
                gen2=sum(v["gen2"] for v in y),
                gt35=sum(x > 35),
                gc_ms=sum(v["gc_ms"] for v in y),
                cpu_ms=sum(v["cpu"] for v in y),
            )
            print(d, flush=True)
            summary.append(d)
    write(path / "summary.csv", summary)


if __name__ == "__main__":
    main()
