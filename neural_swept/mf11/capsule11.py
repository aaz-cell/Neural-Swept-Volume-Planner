"""Export reproducible experiment tuples. Nothing is re-solved or timed here.

Use verify_capsule11.py under an isolated Python with the upstream map zips.
Only robot geometry, path coefficients, input commitments, labels and
identities are exported. No map pixels, public assets or Python pickles.
"""

from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import json
from contextlib import ExitStack
from collections import Counter
from pathlib import Path
import numpy as np
from protocol import OUT, partition, read, raw, sha, atomic
from cross11 import inputs

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def digest(s):
    return hashlib.sha256(s).hexdigest()


def make(scope):
    cases = {
        x["uid"]: x
        for x in read(OUT / "frozen.csv")
        if x["front"] == "repair" and (scope != "pilot" or x["dev"] == "1")
    }
    assert len(cases) == (327 if scope == "pilot" else 3050)
    tags = list(SPEC["methods"]) if scope == "full" else ["oneclock_original"]
    data = dict(
        version=SPEC["version"],
        scope=scope,
        arms={k: SPEC["methods"][k] for k in tags},
        source=sha(OUT / "frozen.csv"),
        evidence=sha(OUT / "closure.csv"),
        protocol=SPEC,
        raw={},
        bodies={},
        grids={},
        tasks={},
    )
    for n in [
        "BARN_dataset.zip",
        "room-map.zip",
        "maze-map.zip",
        "random-map.zip",
        "street-map.zip",
    ]:
        data["raw"][n] = sha(raw / n)
    labels = {k: {u: {} for u in cases} for k in tags}
    for tag in tags:
        for row in read(OUT / (tag + ".csv")):
            if row["uid"] not in cases:
                continue
            methods = labels[tag][row["uid"]]
            assert row["method"] not in methods
            methods[row["method"]] = row
        assert all(set(x) == set(data["arms"][tag]) for x in labels[tag].values())
    closure = {x["uid"]: x for x in read(OUT / "closure.csv")}
    n = Counter()
    replays = Counter()
    for _, g, items in inputs("dev" if scope == "pilot" else "original"):
        with ExitStack() as stack:
            opened = {}
            for info, (name, q0, t0, cloud) in items:
                uid = info["uid"]
                if uid not in cases:
                    continue
                fixed = cases[uid]
                assert uid not in data["tasks"] and fixed["name"] == name
                assert fixed["init_sha"] == digest(
                    name.encode() + q0.tobytes() + t0.tobytes() + cloud.tobytes()
                )
                body = partition(name)[0].tolist()
                assert data["bodies"].setdefault(name, body) == body
                key = fixed["dataset"] + "/" + fixed["map"]
                geom = dict(
                    occ=digest(g.a.tobytes()),
                    shape=list(g.a.shape),
                    pitch=g.r,
                    origin=g.origin.tolist(),
                    cylinders=bool(g.discs),
                )
                assert data["grids"].setdefault(key, geom) == geom
                verdicts = {}
                plans = {}

                def include(folder, filename, rec, sig):
                    p = OUT / folder / filename
                    if p not in opened:
                        opened[p] = stack.enter_context(np.load(p, allow_pickle=False))
                    a = opened[p]
                    c, t = a[rec + "_c"], a[rec + "_t"]
                    assert c.shape == (len(t), 6, 3) and c.dtype == t.dtype == np.dtype(
                        "<f8"
                    )
                    raw_c = c.tobytes() + t.tobytes()
                    assert digest(raw_c) == sig
                    b = base64.b64encode(raw_c).decode("ascii")
                    assert plans.setdefault(sig, b) == b

                for tag in tags:
                    verdicts[tag] = {}
                    for method, row in labels[tag][uid].items():
                        assert (row["name"], row["map"], row["dataset"]) == (
                            name,
                            fixed["map"],
                            fixed["dataset"],
                        )
                        ok = int(row["success"])
                        assert ok in (0, 1) and ok == bool(row["coef_sha"]) == (
                            row["reason"] == "ok"
                        )
                        verdicts[tag][method] = [row["reason"], row["coef_sha"]]
                        if ok:
                            include(tag, row["archive"], row["record"], row["coef_sha"])
                            replays[tag] += 1
                book = closure[uid]
                if book["outcome"] == "feasible":
                    include("closed", book["book"], book["label"], book["hash"])
                    replays["closure"] += 1
                else:
                    assert not plans
                data["tasks"][uid] = dict(
                    name=name,
                    grid=key,
                    init=fixed["init_sha"],
                    start=q0[0].tolist(),
                    goal=q0[-1].tolist(),
                    times=t0.tolist(),
                    status=verdicts,
                    closure=[book["outcome"], book["hash"]],
                    plans=plans,
                )
                n[fixed["dataset"]] += len(plans)
    assert set(data["tasks"]) == set(cases)
    data.update(raw_rows=len(cases), decisions=dict(replays), unique=sum(n.values()))
    payload = json.dumps(
        data, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).encode()
    path = OUT / "portable" / ("capsule_" + scope + ".json.gz")
    # No time or path metadata. Compare the canonical uncompressed content.
    if path.exists():
        if gzip.decompress(path.read_bytes()) != payload:
            raise ValueError("existing capsule differs")
    else:
        atomic(path, gzip.compress(payload, compresslevel=6, mtime=0))
    print(
        json.dumps(
            dict(
                input_rows=len(cases),
                scope=scope,
                uncompressed_sha=digest(payload),
                archive_sha=sha(path),
                unique=sum(n.values()),
                positive_decisions=dict(replays),
                per_source=dict(n),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("scope", choices=("pilot", "primary", "full"))
    make(arg.parse_args().scope)
