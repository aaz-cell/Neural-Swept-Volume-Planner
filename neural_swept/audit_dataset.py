"""从 dual.npz 重新统计组划分、距离标签与运动分布。"""

from pathlib import Path
import sys
import json
import numpy as np

a = np.load(Path(sys.argv[1]) / "dual.npz")
x, y, split, groups, shapes = (a[k] for k in ("x", "y", "split", "group", "shape"))
ids, first, inv, counts = np.unique(
    groups, return_index=True, return_inverse=True, return_counts=True
)
assert np.array_equal(split, split[first][inv])
assert np.array_equal(shapes, shapes[first][inv])
assert np.array_equal(x[:, :8], x[first, :8][inv])
assert np.all(counts == 32)
assert np.isfinite(y).all() and np.isfinite(a["union"]).all()
assert np.all((y[:, 1] >= x[:, 6] - 1e-10) & (y[:, 1] <= x[:, 7] + 1e-10))
out = {}
for i, name in enumerate(["train", "validation", "test"]):
    mask = split == i
    g = ids[split[first] == i]
    dist = y[mask, 0]
    out[name] = dict(
        groups=len(g),
        queries=len(dist),
        shape_counts=np.bincount(shapes[mask]).tolist(),
        motion_branches=np.bincount(g % 6).tolist(),
        collision=int((dist < 0).sum()),
        near_zero_1cm=int((abs(dist) < 0.01).sum()),
        near_safe_1cm=int((abs(dist - 0.09) < 0.01).sum()),
        gradient_valid=int(a["valid"][mask].sum()),
    )
print(json.dumps(out, indent=2))
