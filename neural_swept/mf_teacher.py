"""Mine occupied centers from planner traces. Distance labels are in meters."""

import ctypes as ct
import json, multiprocessing as mp, sys
from math import comb
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
import minco_data as md
from geometry import ptr, root


def speed_bound(c, T, r):
    v = np.array(
        [
            sum(
                c[k + 1] * (k + 1) * T**k * comb(i, k) / comb(4, k)
                for k in range(i + 1)
            )
            for i in range(5)
        ]
    )
    return np.linalg.norm(v[:, :2], axis=1).max() + r * abs(v[:, 2]).max()


def label(item):
    mid, sid, c, t, meta = item
    p = md.polys[sid]
    q = md.sample(c, t, 5)
    radius = np.linalg.norm(p, axis=1).max()
    span = speed_bound(c, t[1], radius) * (t[1] - t[0])
    pts = occupied[mid]
    o = pts[np.linalg.norm(pts - q[2, :2], axis=1) <= radius + 0.19 + span / 2]
    if not len(o):
        return

    def query(n):
        y = np.empty((len(o), 4))
        lib.annotate(p, len(p), c, *t, o, len(o), n, y)
        return y

    d = query(32)[:, 0]
    # Keep contact, inflated cell boundary and planner hinge, plus deep contacts.
    score = np.min(abs(d[:, None] - [0, cell[mid], cell[mid] + 0.09]), axis=1)
    keep = np.unique(np.r_[np.argsort(score)[:20], np.argsort(d)[:4]])
    o = o[keep[d[keep] <= 0.18 + span / 64]]
    if not len(o):
        return
    n = max(512, int(np.ceil(span / 0.0005)))
    alt = query(n // 2)
    y = query(n)
    err = span / (2 * n)
    assert np.isfinite(y).all() and err <= 0.000250001
    union = y[:, 0].copy()
    inside = union < err
    diff = np.zeros(len(o))
    if inside.any():

        def volume(k):
            return md.swept_poses(p, md.sample(c, t, k + 1), o[inside])

        a, b = volume(64), volume(128)
        for k in [256, 512]:
            if abs(b - a).max() <= 0.00025:
                break
            a, b = b, volume(k)
        union[inside] = b
        diff[inside] = abs(a - b)
    dx, dy = (o[:, None, :] - q[None, :, :2]).transpose(2, 0, 1)
    co, si = np.cos(q[:, 2]), np.sin(q[:, 2])
    z = np.stack([co * dx + si * dy, co * dy - si * dx], 2).reshape(-1, 10)
    meta.update(
        coeff=c.tolist(),
        seconds=t.tolist(),
        shape=md.names[sid],
        steps=n,
        map_hash=md.hashes[mid],
    )
    return meta, dict(
        z=z,
        y=y,
        obstacle=o,
        union=union,
        union_delta=diff,
        union_valid=(diff <= 0.00025) & (np.signbit(union) == np.signbit(y[:, 0])),
        valid=np.linalg.norm(y[:, 2:] - alt[:, 2:], axis=1) < 0.04,
        delta=abs(y[:, 0] - alt[:, 0]),
        bound=np.full(len(o), err),
        shape=np.full(len(o), sid),
        map_id=np.full(len(o), mid),
        cell=np.full(len(o), cell[mid]),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    lib = ct.CDLL(str(root / "results/minco_labels.so"))
    lib.annotate.argtypes = [
        ptr,
        ct.c_int,
        ptr,
        ct.c_double,
        ct.c_double,
        ptr,
        ct.c_int,
        ct.c_int,
        ptr,
    ]
    lib.annotate.restype = None
    md.batches = sorted((out / "mining/batch").glob("*/runs.jsonl"))
    md.maps = [
        e["id"]
        for e in yaml.safe_load((out / "mining/datasets.yaml").read_text())["datasets"]
    ]
    md.hashes = []
    occupied = []
    cell = []
    for m in md.maps:
        d = root / "planner_experiments/maps" / m
        cfg = yaml.safe_load((d / "map.yaml").read_text())
        assert not cfg["negate"] and cfg["origin"][2] == 0 and m != "bench_dual_route"
        image = np.asarray(Image.open(d / cfg["image"]))[::-1]
        cells = np.argwhere(1.0 - image / 255.0 > cfg["occupied_thresh"])[:, ::-1]
        occupied.append(
            np.ascontiguousarray((cells + 0.5) * cfg["resolution"] + cfg["origin"][:2])
        )
        cell.append(cfg["resolution"] / np.sqrt(2))
        md.hashes.append(cfg["map_hash"])
    rows = list(md.windows())
    print("windows", np.bincount([r[0] for r in rows]), flush=True)
    with mp.get_context("fork").Pool(6) as pool:
        meta, data = zip(*(a for a in pool.imap(label, rows, chunksize=4) if a))
    (out / "windows.jsonl").write_text("".join(json.dumps(v) + "\n" for v in meta))
    arrays = {k: np.concatenate([a[k] for a in data]) for k in data[0]}
    arrays["group"] = np.repeat(np.arange(len(data)), [len(a["y"]) for a in data])
    np.savez_compressed(out / "hard.npz", **arrays)
    print(
        len(data),
        np.bincount(arrays["map_id"]),
        np.bincount(arrays["map_id"][arrays["y"][:, 0] < 0]),
        arrays["delta"].max(),
        arrays["bound"].max(),
    )
