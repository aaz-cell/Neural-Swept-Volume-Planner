"""Refine the last optimistic runs and run independent terminal controls."""

import json, sys
from pathlib import Path
import numpy as np
import streamcut11 as sc
from protocol import OUT, partition, write, read, atomic, parallel
from ipa11 import grid, register
from indoorproof11 import key, source

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def test():
    register()
    v = []
    for j in range(4):
        f = 24 + j * 2
        a = np.ones((45, 69), bool)
        a[:, 33] = False
        if j % 2:
            a[9:36, 33] = True
        g = grid(a)
        name = ["rect", "rect", "slot126", "slot126"][j]
        b = partition(name)[0]
        p = np.array([[0.8, 1.1, 0.0], [2.48, 1.1, 0.0]])
        t = sc.map_poses(g, p, f, 24)
        y, r = sc.labels(g, b, t, f, 24)
        assert min(y) >= 0 and (y[0] == y[1]) == (j % 2 == 1)
        v.append(dict(name=name, connected=j % 2, **r))
        print("self-test", j, r["seconds"], flush=True)
    write(sc.dest / "fine_tests.csv", v)


def remaining():
    previous = read(sc.dest / "level_1.csv")
    work = {key(r): r for r in sc.remaining()}
    assert work.keys() == set(map(key, previous)) and len(previous) == len(work)
    return [work[key(r)] for r in previous if not int(r["separated"])]


def run():
    f, k = S["resolution"]
    rows = []
    for x in remaining():
        uid, part = key(x)
        target = sc.dest / "last" / (uid + "_" + part + ".csv")
        if target.is_file():
            rows += read(target)
            continue
        g, b, data = source(x["layout"], x["view"], x["name"])
        scene, _, ep = data[uid]
        p = ep if part == "route" else scene[1][[0, -1]]
        t = sc.map_poses(g, p, f, k)
        y, r = sc.labels(g, b, t, f, k)
        v = dict(
            uid=uid,
            part=part,
            f=f,
            k=k,
            terminals=t.tolist(),
            labels=y.tolist(),
            separated=int(min(y) < 0 or y[0] != y[1]),
            **r
        )
        write(target, [v])
        rows += read(target)
        print(v, flush=True)
    end = sc.dest / "fine.csv"
    if not rows:
        atomic(end, b"uid,part,separated\n")
    else:
        write(end, rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            test()
        elif arg == "run":
            run()
        else:
            raise ValueError(arg)
