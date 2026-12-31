"""Re-run original C6 point passes and archive the disallowed solid outputs for forensic checks.

This is a post-hoc attribution, never a new accepted trajectory or wall time.
"""

from pathlib import Path
import base64, gzip, json, os, math, zlib
import numpy as np
from protocol import (
    OUT,
    HIST,
    read,
    load,
    old,
    sha,
    atomic,
    legacy,
    key,
    partition,
    certify,
    parallel,
)

T = json.loads(Path(__file__).with_name("after11.json").read_text())


def encode(d):
    return json.dumps(
        d, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def convert(row):
    return {
        k: str(row[k]) if k == "grid_reason" else float(row[k]).hex()
        for k in T["fields"]
    }


def process(args):
    name, job, tasks, home, anchor = args
    path = home / (str(name) + ".json")
    if path.exists():
        obj = json.loads(path.read_bytes())
        if set(obj["cases"]) != set(tasks) or obj["anchor"] != anchor:
            raise ValueError("incompatible checkpoint")
        return obj["cases"]
    g, data = load(job)
    cases = {}
    for m, sc in data:
        uid = key(m)
        if uid not in tasks:
            continue
        row, c = legacy.repair(sc, T["method"], cap=math.inf, seed=T["seed"])
        if c is None or c.dtype != np.dtype("<f8") or c.shape != (len(sc[2]), 6, 3):
            raise ValueError((uid, row))
        status, lo, hi, count = certify(g, partition(sc[0])[0], c, sc[2])
        row.update(grid_lower=lo, grid_upper=hi, grid_calls=count, grid_reason=status)
        b = c.tobytes() + sc[2].tobytes()
        cases[uid] = dict(
            fingerprint=convert(row),
            trajectory=base64.b64encode(zlib.compress(b)).decode(),
        )
    if set(tasks) != set(cases):
        raise ValueError("job")
    atomic(path, encode(dict(anchor=anchor, cases=cases)))
    return cases


def main():
    source = HIST / "public.csv"
    if sha(source) != T["history"]:
        raise ValueError("archive history")
    rows = [
        r for r in read(source) if r["method"] == T["method"] and r["point_ok"] == "1"
    ]
    if len(rows) != T["rows"] or len(set(map(key, rows))) != len(rows):
        raise ValueError("source scope")
    order = {key(r): r for r in rows}
    tables = OUT / "portable"
    root = OUT / "after" / "replay"
    anchor = dict(config=T, input=sha(OUT / "frozen.csv"))
    jobs = [
        (
            i,
            j,
            [
                key(r)
                for r in rows
                if (r["dataset"], r["map"], r["name"]) == tuple(map(str, j))
            ],
            root,
            anchor,
        )
        for i, j in enumerate(old.spec())
    ]
    jobs = [j for j in jobs if j[2]]
    if sorted(x for j in jobs for x in j[2]) != sorted(order):
        raise ValueError("source keys")
    legacy.warm()
    data = {k: v for one in parallel(process, jobs) for k, v in one.items()}
    if set(data) != set(order):
        raise ValueError("archive scope")
    mismatch = {
        k: sum(v["fingerprint"][k] != convert(order[uid])[k] for uid, v in data.items())
        for k in T["fields"]
    }
    print(
        "reconstructed", len(data), "historical field differences", mismatch, flush=True
    )
    for name, raw in [
        ("mf10_public.csv.gz", source.read_bytes()),
        ("capsule_after.json.gz", encode(dict(**anchor, cases=data))),
    ]:
        file = tables / name
        if file.exists() and gzip.decompress(file.read_bytes()) != raw:
            raise ValueError("changed archive")
        if not file.exists():
            atomic(file, gzip.compress(raw, compresslevel=6, mtime=0))
        print(file, file.stat().st_size, sha(file))


if __name__ == "__main__":
    main()
