"""Post hoc capability diagnostics on independent problems with no earlier classification.

Never adjust a recorded action, score or task list. Extra witnesses are archived
separately and cannot be used as supervision or as online successes.
"""

import io
import sys
import json
import hashlib
from collections import Counter
import numpy as np

import maps2
from closure11 import check
from outer_int11 import IntegerCover
from protocol import OUT, group, write, read, sha, dump, atomic, pin
from trial11 import scene_hash

book = OUT / "tables" / "maps2_book.csv"
folder = OUT / "maps2_late"
cfg = dict(
    max_ms=120000,
    f=96,
    k=512,
    action="gate",
    scope="all unknown rows, post hoc diagnostics only",
)


def eligible():
    pending = {(r["uid"], r["kind"]): r for r in read(book) if r["state"] == "unknown"}
    return pending


def problems():
    pending = eligible()
    for (i, g, cases), (j, h, paths) in zip(
        maps2.stream(), maps2.stream(True), strict=True
    ):
        assert i == j and np.array_equal(g.a, h.a)
        selected = []
        for (meta, task), (m, t) in zip(cases, paths, strict=True):
            assert meta == m
            uid = m["uid"]
            for part in ("route", "window"):
                item = pending.pop((uid, part), None)
                if item is None:
                    continue
                if part == "route":
                    endpoints = np.c_[g.world(np.asarray(t[1:3])), np.zeros(2)]
                else:
                    assert scene_hash(task) == m["scene_sha"]
                    endpoints = task[1][[0, -1]]
                selected.append((item, endpoints, task))
        if selected:
            yield i, g, selected
    if pending:
        raise ValueError("mismatched inputs")


def replay():
    rows = []
    for i, g, selected in problems():
        for v, e, sc in selected:
            if v["kind"] != "window":
                continue
            uid = v["uid"]
            key = hashlib.sha256(uid.encode()).hexdigest()
            log = folder / (key + ".json")
            output = folder / (key + ".npz")
            if log.exists():
                r = json.loads(log.read_text())
            else:
                raw, p = maps2.measure(g, sc, sc[0], "gate", cfg["max_ms"])
                if raw["reason"] == "timeout":
                    raise RuntimeError("diagnostic watchdog")
                r = dict(
                    uid=uid,
                    name=sc[0],
                    map=v["map"],
                    prior=v["result"],
                    inputs=scene_hash(sc),
                    ms=raw["ms"],
                    reason=raw["reason"],
                    constructed=0,
                )
                if p is not None:
                    a, b = p.coefficients, p.durations
                    ok, detail = check(g, sc, a, b)
                    if not ok:
                        raise RuntimeError((uid, "independent refusal", detail))
                    r.update(detail)
                    data = io.BytesIO()
                    np.savez_compressed(data, c=a, t=b)
                    atomic(output, data.getvalue())
                    r.update(
                        constructed=1,
                        hash=hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest(),
                        file=output.name,
                        archive_sha=sha(output),
                    )
                dump(log, r)
            assert r["inputs"] == scene_hash(sc) and r["uid"] == uid
            if r["constructed"]:
                assert sha(output) == r["archive_sha"]
                with np.load(output, allow_pickle=False) as z:
                    a, b = z["c"], z["t"]
                assert (
                    hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest() == r["hash"]
                )
                assert check(g, sc, a, b)[0]
            rows.append(r)
    write(folder / "witness.csv", rows)
    print(
        "no-clock check", Counter((r["prior"], r["reason"]) for r in rows), flush=True
    )


def refine():
    positive = {r["uid"] for r in read(folder / "witness.csv") if int(r["constructed"])}
    covers = {}
    rows = []
    for i, g, selected in problems():
        components = {}
        for v, e, sc in selected:
            uid = v["uid"]
            name = v["name"]
            result = dict(
                uid=uid, kind=v["kind"], map=v["map"], name=name, initial=v["result"]
            )
            if v["kind"] == "window" and uid in positive:
                result.update(state="constructed")
            else:
                if name not in covers:
                    marker = (0.0, -0.12) if name == "hook11" else None
                    c = IntegerCover(name, cfg["f"], cfg["k"], marker)
                    covers[name] = c
                    dump(
                        folder / (name + ".json"),
                        dict(
                            f=c.f,
                            k=c.k,
                            marker=c.marker.tolist(),
                            meta=c.meta.tolist(),
                            mask_sha=hashlib.sha256(c.masks.tobytes()).hexdigest(),
                        ),
                    )
                c = covers[name]
                if name not in components:
                    components[name] = c.solve(g)
                find, info = components[name]
                for x in e:
                    c.validate_index(x)
                u, w = find(e)
                result.update(
                    state="separated" if u != w else "unknown",
                    component0=u,
                    component1=w,
                    components=info[0],
                    nodes=info[1],
                    links=info[2],
                )
            rows.append(result)
        print("map", i, Counter(v["state"] for v in rows), flush=True)
    assert len(rows) == len(eligible())
    write(folder / "report.csv", rows)
    print(Counter((v["kind"], v["state"]) for v in rows))


if __name__ == "__main__":
    pin()
    folder.mkdir(exist_ok=True)
    conf = folder / "fixed.json"
    plan = dict(cfg, original=sha(book), tasks=sha(OUT / "maps2" / "tasks.csv"))
    if conf.is_file() and json.loads(conf.read_text()) != plan:
        raise ValueError("changed diagnostic inputs")
    if not conf.exists():
        dump(conf, plan)
    for key in sys.argv[1:]:
        {"replay": replay, "refine": refine}[key]()
