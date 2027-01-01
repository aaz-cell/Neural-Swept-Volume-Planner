"""MF13 immutable regression inputs and reserved development/confirmation maps.

Only (grid, scene) may be handed to the online path. Never pass metadata
(including known feasibility), reference polynomials or filenames to a solver.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely as sh
from block import joints
from protocol import Grid, coeff, partition, read, sha

BASE = Path(os.environ.get("MF13_BASE", "/home/zzz/neural_swept_ws"))
MF12 = BASE / "results/mf12"
STORE = Path("results/mf13/inputs")
EXTERNAL = ("ipa", "ros2", "bonn", "maps2")
EXPECTED = dict(original=3050, hard=500, pilot=50, ipa=1775, maps2=1617,
                ros2=169, bonn=415, wc3=130, dev=500, confirm=500, unseen=None)


def manifest(split):
    if split not in EXPECTED:
        raise ValueError(split)
    if split in EXTERNAL:
        root = MF12 / "replay/external"
    elif split == "wc3":
        root = MF12 / "replay/fresh"
    elif split in ("dev", "confirm", "unseen"):
        root = STORE
    else:
        root = MF12 / "tasks"
    return root / split / "manifest.json"


@lru_cache(None)
def _register(split):
    if split in ("maps2", "wc3", "unseen"):
        from maps2 import shapes
        shapes()
    elif split in ("ros2", "bonn"):
        from confirm11 import shapes
        shapes()
    elif split == "ipa":
        from ipa11 import register
        register()


@lru_cache(None)
def _history():
    rows = {x["uid"]: (x["initial"], x["window_evidence"], x["init_sha"])
            for x in read(BASE / "results/mf11/tables/task_index.csv")
            if x["front"] == "repair"}
    if len(rows) != 3050 or sum(y == "feasible" for _, y, _ in rows.values()) != 2645:
        raise ValueError("invalid historical evidence index")
    return rows


def batches(split):
    f = manifest(split)
    if split == "wc3":
        lock = json.loads((f.parent / "lock.json").read_text())
        if lock["manifest"] != sha(f) or lock["config"] != sha(
                BASE / "neural_swept/mf12/replay/wc3.json"):
            raise ValueError("unfrozen WC3 inputs")
    records = json.loads(f.read_text())
    uids = set()
    for rec in records:
        for m in rec["tasks"]:
            if m["uid"] in uids:
                raise ValueError("duplicate uid")
            uids.add(m["uid"])
            if split == "original":
                m["initial_status"], m["evidence"], _ = _history()[m["uid"]]
            else:
                m["initial_status"] = {0: "violation", 1: "verified"}.get(
                    m["initial_code"], "unknown")
                m["evidence"] = "feasible" if m.get("reference_ok") else "unknown"
    expected = EXPECTED[split]
    if split == "unseen":
        lock = json.loads((f.parent / "lock.json").read_text())
        if sha(f) != lock["manifest"]:
            raise ValueError("altered holdout")
        expected = lock["counts"]["repair"]
    if len(uids) != expected:
        raise ValueError(f"{split}: {len(uids)} windows")
    return records


def _setup(g, split):
    # MF12 replay/external12.setup: exact row-run boxes on fine public maps.
    if split not in EXTERNAL or g.discs or g.r >= .4:
        return g.setup()
    delta = np.diff(np.pad(g.a.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    a, b = np.argwhere(delta == 1), np.argwhere(delta == -1)
    if not np.array_equal(a[:, 0], b[:, 0]) or np.sum(b[:, 1] - a[:, 1]) != g.a.sum():
        raise ValueError("lossy horizontal cover")
    g.ij = a
    g.tree = sh.STRtree(sh.box(a[:, 1]*g.r, a[:, 0]*g.r, b[:, 1]*g.r, (a[:, 0]+1)*g.r))
    g.wall = sh.box(0, 0, *g.size)
    return g


def _digest(*arr):
    return hashlib.sha256(b"".join(v.tobytes() for v in arr)).hexdigest()


def _check(split, m, sc):
    name, q, t, o = sc
    c = coeff(q, t)
    e = joints(c, t)
    if (m["n"] != len(t) or abs(m["seconds"] - t.sum()) > 1e-7
            or not np.allclose(m["pva"], [e[1, 0], e[0, -1]], rtol=0, atol=1e-7)
            or _digest(c, t) != m["curve_sha"]
            or _digest(partition(name)[0]) != m["body_sha"]):
        raise ValueError(f"{m['uid']}: altered curve, time, PVA or footprint")
    if split == "original":
        init = hashlib.sha256(name.encode()+q.tobytes()+t.tobytes()+o.tobytes()).hexdigest()
        if init != _history()[m["uid"]][2]:
            raise ValueError(f"{m['uid']}: initial problem changed")


def load(split, rec):
    _register(split)
    file = manifest(split).parent / f"map{rec['key']}.npz"
    if sha(file) != rec["sha"]:
        raise ValueError(file)
    with np.load(file, allow_pickle=False) as z:
        g = _setup(Grid(z["a"], float(z["r"]), z["origin"], bool(z["discs"])), split)
        tasks = []
        for m in rec["tasks"]:
            sc = (m["name"], *(z[f"{m['slot']}_{k}"] for k in "qto"))
            _check(split, m, sc)
            tasks.append((m, sc))
    return g, tasks


def prepare(split):
    f = manifest(split)
    if not f.exists() and split in ("dev", "confirm", "unseen"):
        from generate13 import generate
        generate(split)
    batches(split)
    return f
