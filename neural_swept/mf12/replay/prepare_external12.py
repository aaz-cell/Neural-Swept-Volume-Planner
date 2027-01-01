"""Materialize the unmodified MF11 external cohorts under MF12 only."""

import hashlib
import io
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from external12 import DATA, OUT, SPLITS, EXPECTED, register, load
from replay12 import coeff, partition, read, check_lock
from protocol import atomic, dump, sha
from solid11 import Solid
from block import joints
from clock11 import dataset

HISTORY = Path("results/mf11")


def copy_inputs(split):
    patterns = {
        "maps2": ["raw/maps2/*.zip", "maps2/maps.csv", "maps2/tasks.csv",
                  "maps2/cache/*.npz", "maps2/lock.json"],
        "ros2": ["raw/glass/**/*", "raw/warehouse/**/*", "confirm_inputs/ros2*.pkl",
                 "ros2_manifest.csv"],
        "bonn": ["raw/2dslam.zip", "bonn/lock.json", "bonn/tasks.csv", "bonn/windows_*.pkl"],
        "ipa": ["raw/ipa-986c1838.tar.gz", "ipa/lock.json", "ipa/tasks.csv",
                "ipa/grids.csv", "ipa/*.pkl"],
    }
    files = {}
    for pattern in patterns[split]:
        paths = [f for f in HISTORY.glob(pattern) if f.is_file()]
        if not paths:
            raise FileNotFoundError(pattern)
        for f in paths:
            dest = OUT / f.relative_to(HISTORY)
            if not dest.exists():
                atomic(dest, f.read_bytes())
            files[str(f)] = sha(f)
            if sha(dest) != files[str(f)]:
                raise ValueError(dest)
    dump(DATA / split / "sources.json", files)


def pack(split):
    path = DATA / split
    register(split)
    check_lock()
    copy_inputs(split)
    manifest = []
    counts = Counter()
    uids = set()
    ros = {v["uid"]: v for v in read(OUT / "ros2_manifest.csv")} if split == "ros2" else {}
    for k, g, tasks in dataset(split):
        z = dict(a=g.a, r=g.r, origin=g.origin, discs=g.discs)
        rows = []
        for m, sc in tasks:
            if split == "maps2" and m["repeated"]:
                counts["mf11_duplicate_bitmap"] += 1
                continue
            counts[m["front"]] += 1
            if split == "ros2":
                entry = ros.pop(m["uid"])
                if entry["front"] != m["front"]:
                    raise ValueError(m["uid"])
                if sc and hashlib.sha256(b"".join(x.tobytes() for x in sc[1:])).hexdigest() != entry["sha256"]:
                    raise ValueError(m["uid"])
            if sc is None:
                continue
            name, q, t, cloud = sc
            if m["uid"] in uids or m["front"] != "repair":
                raise ValueError(m["uid"])
            uids.add(m["uid"])
            j = len(rows)
            c = coeff(q, t)
            body = partition(name)[0]
            ends = joints(c, t)
            meta = {s: str(m[s]) for s in ("uid", "dataset", "map", "name", "layout", "view") if s in m}
            meta.update(slot=j, initial_code=int(Solid(body, g).check(c, t)[0]), n=len(t),
                        seconds=float(t.sum()), pva=np.stack([ends[1, 0], ends[0, -1]]).tolist(),
                        curve_sha=hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest(),
                        body_sha=hashlib.sha256(body.tobytes()).hexdigest())
            z.update({f"{j}_{a}": x for a, x in zip("qto", (q, t, cloud))})
            rows.append(meta)
        if rows:
            blob = io.BytesIO()
            np.savez_compressed(blob, **z)
            output = path / f"map{k}.npz"
            if output.exists() and output.read_bytes() != blob.getvalue():
                raise ValueError("immutable input mismatch " + str(output))
            if not output.exists():
                atomic(output, blob.getvalue())
            rec = dict(key=k, sha=sha(output), tasks=rows)
            _, checked = load(split, rec)
            for m, (_, q, t, _) in checked:
                if hashlib.sha256(coeff(q, t).tobytes()+t.tobytes()).hexdigest() != m["curve_sha"]:
                    raise ValueError(m["uid"])
            manifest.append(rec)
        if k % 10 == 0:
            print(split, k, len(uids), flush=True)
    if ros or len(uids) != EXPECTED[split] or len(uids) != counts["repair"]:
        raise ValueError((split, counts, len(uids)))
    dump(path / "sample_counts.json", counts)
    dump(path / "manifest.json", manifest)
    print(split, len(manifest), counts, sha(path / "manifest.json"), flush=True)


if __name__ == "__main__":
    for split in (sys.argv[1:] or SPLITS):
        pack(split)
