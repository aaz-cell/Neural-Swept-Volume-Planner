"""Fresh held-out MovingAI WC3 task access. No algorithm or score used here."""
import hashlib
import json
from pathlib import Path
import numpy as np
from external12 import register
from replay12 import OUT, partition
from protocol import Grid, sha

DATA = OUT / "fresh"
SPLITS = ("wc3",)
SPEC_FILE = Path(__file__).with_name("wc3.json")
SPEC = json.loads(SPEC_FILE.read_text())


def batches(split):
    if split != SPEC["split"]:
        raise ValueError(split)
    path = DATA / split
    lock = json.loads((path / "lock.json").read_text())
    if lock["config"] != sha(SPEC_FILE) or lock["manifest"] != sha(path / "manifest.json"):
        raise ValueError("unfrozen manifest")
    rows = json.loads((path / "manifest.json").read_text())
    keys = [v["uid"] for b in rows for v in b["tasks"]]
    if len(keys) != len(set(keys)) or len(keys) != lock["counts"]["repair"]:
        raise ValueError("invalid repair subset")
    return rows


def load(split, rec):
    if split != SPEC["split"]:
        raise ValueError(split)
    register("maps2")
    f = DATA / split / f"map{rec['key']}.npz"
    if sha(f) != rec["sha"]:
        raise ValueError(f)
    with np.load(f, allow_pickle=False) as z:
        g = Grid(z["a"], float(z["r"]), z["origin"], bool(z["discs"])).setup()
        tasks = []
        for m in rec["tasks"]:
            if hashlib.sha256(partition(m["name"])[0].tobytes()).hexdigest() != m["body_sha"]:
                raise ValueError(m["name"])
            tasks.append((m, (m["name"], *(z[f"{m['slot']}_{k}"] for k in "qto"))))
    return g, tasks
