"""Full MF9 synthetic regression, kept separate from all new splits.

Uses identifiers and counts from MF9, not its reported timing or outcomes.
For the space/scale variants compare shapes, not only generator seeds.
"""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

from protocol import OUT, sha, read, write, partition, pin
from trial11 import PLAN, scene_hash, check_lock, startup
from core9 import counts, scene
import synthetic11

D = json.loads(Path(__file__).with_name("points9.json").read_text())
lock = OUT / "mf9_replay_manifest.csv"
tag = D["tag"]
split = D["split"]
methods = PLAN["synthetic"]


def cases():
    """Use the split/ID keys in the original trial, including unsolved cases."""
    if sha(D["file"]) != D["sha256"]:
        raise ValueError("MF9 original index has changed")
    trials = {}
    fields = ("split", "id", "seed", "n", "name", "obstacles", "status")
    with open(D["file"], newline="") as f:
        for row in csv.DictReader(f):
            ident = (row["split"], int(row["id"]) - D["offset"])
            meta = {k: row[k] for k in fields}
            if meta != trials.setdefault(ident, meta):
                raise ValueError(("inconsistent identity", ident))
    assert set(trials) == {(s, i) for s, n in counts.items() for i in range(n)}
    assert len(trials) == D["count"]
    return [trials[k] for k in sorted(trials)]


def generate(v):
    sc, m = scene(v["split"], int(v["id"]) - D["offset"], D["offset"])
    name, q, t, o = sc
    if (
        str(m["seed"]) != v["seed"]
        or m["split"] != v["split"]
        or v["name"] != name
        or int(v["n"]) != len(t)
        or (v["obstacles"] and int(v["obstacles"]) != len(o))
    ):
        raise ValueError((v, m, name, len(t), len(o)))
    return sc, m


def freeze():
    pin()
    check_lock()
    rows = []
    for i, v in enumerate(cases()):
        sc, m = generate(v)
        name, q, t, o = sc
        rows.append(
            dict(
                **v,
                uid=f"{split}.{i}",
                points=len(o),
                sha256=scene_hash(sc),
                shape=hashlib.sha256(partition(name)[0].tobytes()).hexdigest(),
                unique=hashlib.sha256(
                    q.tobytes() + o.tobytes() + name.encode()
                ).hexdigest(),
            )
        )
        if i % 500 == 0:
            print(i, v["split"], flush=True)
    newhash = {v["unique"] for v in rows}
    manifest = [OUT / "band_data" / (k + ".csv") for k in ("train", "val")] + [
        OUT / (k + "_manifest.csv") for k in PLAN["split_counts"]
    ]
    for p in manifest:
        if {v["unique"] for v in read(p)} & newhash:
            raise ValueError(("overlap", p))
    if lock.exists():
        assert [{k: str(v) for k, v in r.items()} for r in rows] == read(lock)
    else:
        write(lock, rows)
    print(
        "confirmed IDs",
        Counter(v["split"] for v in rows),
        len(newhash),
        sha(lock),
        flush=True,
    )


def run():
    startup(methods)
    check_lock()
    manifest = read(lock)
    expected = cases()
    assert len(manifest) == len(expected)
    mapping = {v["uid"]: v for v in manifest}

    def job(i):
        v = manifest[i]
        assert all(v[k] == x for k, x in expected[i].items())
        sc, m = generate(v)
        if scene_hash(sc) != v["sha256"]:
            raise RuntimeError(("different input", i))
        return sc, m

    data = synthetic11.run(
        tag,
        methods,
        split,
        D["count"],
        cap=PLAN["main_time_ms"],
        steps=PLAN["step_limit"],
        provider=job,
    )
    for row in data:
        task = mapping[row["uid"]]
        assert (
            row["name"] == task["name"]
            and row["seed"] == task["seed"]
            and row["dataset"] == task["split"]
        )
        assert bool(row.get("coef_sha")) == bool(int(row["success"]))
    print("verified rows", len(data), flush=True)


def report():
    from paired_report11 import evidence

    # Independent scenes, with the same paired CI as for point-set transfer.
    evidence(tag, [tag], D["contrasts"])


if __name__ == "__main__":
    for op in sys.argv[1:]:
        {"freeze": freeze, "run": run, "report": report}[op]()
