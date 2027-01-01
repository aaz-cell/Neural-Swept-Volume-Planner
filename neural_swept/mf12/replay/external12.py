"""Validated local materializations of MF11 retrospective map cohorts."""

from functools import lru_cache
import json
import hashlib
import numpy as np
import shapely as sh
from replay12 import OUT, partition
from protocol import Grid, sha

DATA = OUT / "external"
SPLITS = ("maps2", "ros2", "bonn", "ipa")
EXPECTED = dict(maps2=1617, ros2=169, bonn=415, ipa=1775)


@lru_cache(None)
def register(split):
    if split == "maps2":
        from maps2 import shapes
        shapes()
    elif split in ("ros2", "bonn"):
        from confirm11 import shapes
        shapes()
    elif split == "ipa":
        from ipa11 import register as bodies
        bodies()
    else:
        raise ValueError(split)


def setup(g):
    """Recreate MF11's lossless horizontal run index for fine occupancy maps."""
    if g.discs or g.r >= .4:
        return g.setup()
    change = np.diff(np.pad(g.a.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    a, b = np.argwhere(change == 1), np.argwhere(change == -1)
    if not np.array_equal(a[:, 0], b[:, 0]) or np.sum(b[:, 1] - a[:, 1]) != g.a.sum():
        raise ValueError("lossy cover")
    g.ij = a
    g.tree = sh.STRtree(sh.box(a[:, 1]*g.r, a[:, 0]*g.r, b[:, 1]*g.r, (a[:, 0]+1)*g.r))
    g.wall = sh.box(0, 0, *g.size)
    return g


def batches(split):
    register(split)
    records = json.loads((DATA / split / "manifest.json").read_text())
    all_ids = [t["uid"] for rec in records for t in rec["tasks"]]
    if len(set(all_ids)) != len(all_ids) or len(all_ids) != EXPECTED[split]:
        raise ValueError("duplicate or absent windows")
    return records


def load(split, rec):
    register(split)
    file = DATA / split / f"map{rec['key']}.npz"
    if sha(file) != rec["sha"]:
        raise ValueError(file)
    with np.load(file, allow_pickle=False) as z:
        g = setup(Grid(z["a"], float(z["r"]), z["origin"], bool(z["discs"])))
        tasks = []
        for m in rec["tasks"]:
            if hashlib.sha256(partition(m["name"])[0].tobytes()).hexdigest() != m["body_sha"]:
                raise ValueError(m["name"])
            tasks.append((m, (m["name"], *(z[f"{m['slot']}_{k}"] for k in "qto"))))
    return g, tasks
