"""从历史规划器 trace 中提取去重的候选窗口。按地图隔离，记录每一行的来源。"""

from multidata import names, polys, swept_poses
from geometry import ptr, root
from PIL import Image
import numpy as np
import ctypes as ct
from pathlib import Path
import multiprocessing as mp
import yaml, json, sys

maps = [
    "bench_random_obstacles_seed1",
    "bench_l_corner_180",
    "bench_narrow_door_180",
    "test",
    "bench_dual_route",
]
split = [0, 0, 0, 1, 2]
source = root / "results/v2/study-VYrOYgMa"


def windows():
    seen = set()
    for batch in batches:
        for line in batch.read_text().splitlines():
            r = json.loads(line)
            trace = batch.parent / "runs" / r["run_id"] / "swept.trace"
            if r["map_name"] not in maps or not trace.exists():
                continue
            mid = maps.index(r["map_name"])
            sid = names.index(r["robot_shape"])
            if r["map_hash"] != hashes[mid]:
                continue
            cand = -1
            for line in trace.read_text().splitlines():
                s = line.split()
                if not s:
                    continue
                if s[0] == "candidate":
                    cand += 1
                    vertices = []
                    c = None
                elif s[0] == "vertex":
                    vertices.append(list(map(float, s[1:])))
                elif s[0] == "piece":
                    c = None
                    duration = float(s[4])
                elif s[0] == "coeff":
                    c = np.array(s[3:], float).reshape(6, 3)
                    assert np.allclose(vertices, polys[sid])
                elif s[0] == "window" and c is not None:
                    # 窗口起止时间用相邻 piece 的实际时长换算。
                    t = np.array(s[4:6], float) * duration
                    q = sample(c, t, 5)
                    key = (sid, *q.round(6).ravel())
                    if key in seen:
                        continue
                    seen.add(key)
                    yield (
                        mid,
                        sid,
                        c,
                        t,
                        dict(
                            trace=str(trace.relative_to(root)),
                            candidate=cand,
                            outer=int(s[1]),
                            window=int(s[2]),
                            piece=int(s[3]),
                            map=maps[mid],
                        ),
                    )


def sample(c, t, n):
    return np.vander(np.linspace(*t, n), 6, increasing=True) @ c


def label(item):
    index, (mid, sid, c, t, meta) = item
    p = polys[sid]
    rng = np.random.default_rng(1717 + index)
    q = sample(c, t, 5)
    radius = np.linalg.norm(p, axis=1).max()
    pts = occupied[mid]
    near = np.linalg.norm(pts - q[2, :2], axis=1)
    choices = np.flatnonzero(near < radius + 0.35)
    if len(choices) > 40:
        choices = rng.choice(choices, 40, replace=False)
    o = pts[choices]
    # 额外的边缘扰动点只参与训练，明确标记，与实测栅格分别评估。
    if split[mid] == 0:
        k = 32
        a = rng.integers(len(p), size=k)
        v = p[(a + 1) % len(p)] - p[a]
        h = p[a] + rng.random((k, 1)) * v + rng.normal(0, 0.055, (k, 2))
        states = sample(c, t, 65)[rng.integers(65, size=k)]
        co, si = np.cos(states[:, 2]), np.sin(states[:, 2])
        aug = (
            states[:, :2]
            + np.c_[co * h[:, 0] - si * h[:, 1], si * h[:, 0] + co * h[:, 1]]
        )
        o = np.vstack([o, aug])
    if not len(o):
        return None

    def annotate(n):
        y = np.empty((len(o), 4))
        lib.annotate(p, len(p), c, *t, o, len(o), n, y)
        return y

    y = annotate(256)
    alt = annotate(128)
    valid = np.linalg.norm(y[:, 2:] - alt[:, 2:], axis=1) < 0.04
    union = swept_poses(p, sample(c, t, 49), o)
    delta = o[:, None, :] - q[None, :, :2]
    co, si = np.cos(q[:, 2]), np.sin(q[:, 2])
    dx, dy = delta.transpose(2, 0, 1)
    z = np.stack([co * dx + si * dy, co * dy - si * dx], 2).reshape(-1, 10)
    meta.update(coeff=c.tolist(), seconds=t.tolist(), shape=names[sid])
    return meta, dict(
        z=z,
        y=y,
        union=union,
        valid=valid,
        obstacle=o,
        angle=np.tile(q[:, 2], (len(o), 1)),
        grid=np.arange(len(o)) < len(choices),
        shape=np.full(len(o), sid),
        split=np.full(len(o), split[mid]),
        map_id=np.full(len(o), mid),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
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
    hashes = []
    occupied = []
    for m in maps:
        d = (
            source / "maps/test"
            if m == "test"
            else root / "planner_experiments/maps" / m
        )
        cfg = yaml.safe_load((d / "map.yaml").read_text())
        assert not cfg["negate"] and cfg["origin"][2] == 0
        image = np.asarray(Image.open(d / cfg["image"]))[::-1]
        cells = np.argwhere(1.0 - image / 255.0 > cfg["occupied_thresh"])[:, ::-1]
        occupied.append(
            np.ascontiguousarray((cells + 0.5) * cfg["resolution"] + cfg["origin"][:2])
        )
        hashes.append(cfg["map_hash"])
    assert len(set(hashes)) == len(maps)
    batches = sorted((root / "results").rglob("runs.jsonl"))
    if len(sys.argv) > 2:
        batches = [root / s for s in Path(sys.argv[2]).read_text().splitlines()]
    (out / "sources.txt").write_text(
        "".join(str(b.relative_to(root)) + "\n" for b in batches)
    )
    rows = list(windows())
    print("windows", np.bincount([r[0] for r in rows]), flush=True)
    with mp.get_context("fork").Pool(8) as pool:
        data = [v for v in pool.imap(label, enumerate(rows), chunksize=8) if v]
    meta, arrays = zip(*data)
    (out / "windows.jsonl").write_text("".join(json.dumps(v) + "\n" for v in meta))
    a = {k: np.concatenate([r[k] for r in arrays]) for k in arrays[0]}
    a["group"] = np.repeat(np.arange(len(meta)), [len(r["y"]) for r in arrays])
    assert all(np.isfinite(v).all() for v in a.values())
    np.savez(out / "minco.npz", **a)
    for i, m in enumerate(maps):
        mask = a["map_id"] == i
        print(
            m,
            len(np.unique(a["group"][mask])),
            mask.sum(),
            a["grid"][mask].sum(),
            (a["y"][mask, 0] < 0).sum(),
        )
