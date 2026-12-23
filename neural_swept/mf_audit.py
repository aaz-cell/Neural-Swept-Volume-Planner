"""Independent GEOS distance at the chosen time and a uniform time grid."""

import sys, json
from pathlib import Path
import numpy as np
import shapely as sh
from multidata import polys

out = Path(sys.argv[1])
a = np.load(out / "hard.npz")
meta = list(map(json.loads, (out / "windows.jsonl").read_text().splitlines()))
assert np.all(a["shape"] == 2) and all(m["map"] != "bench_dual_route" for m in meta)
poly = sh.Polygon(polys[2])


def sdf(x, y):
    points = sh.points(x, y)
    return sh.distance(poly.boundary, points) * np.where(
        sh.contains(poly, points), -1.0, 1.0
    )


errors = []
residuals = []
grads = []
for g, m in enumerate(meta):
    idx = np.flatnonzero(a["group"] == g)
    y = a["y"][idx]
    l, h = m["seconds"]
    u = np.column_stack((y[:, 1], np.tile(np.linspace(0, 1, 129), (len(idx), 1))))
    assert u.min() >= -1e-12 and u.max() <= 1 + 1e-12
    q = (
        np.vander((l + (h - l) * u).ravel(), 6, increasing=True) @ np.array(m["coeff"])
    ).reshape(*u.shape, 3)
    dx, dy = (a["obstacle"][idx, None, :] - q[:, :, :2]).transpose(2, 0, 1)
    c, s = np.cos(q[:, :, 2]), np.sin(q[:, :, 2])
    x, v = c * dx + s * dy, c * dy - s * dx
    values = sdf(x, v)
    errors.extend(abs(values[:, 0] - y[:, 0]))
    residuals.extend(y[:, 0] - values[:, 1:].min(1))
    x, v, c, s = [t[:, 0] for t in (x, v, c, s)]
    eps = 1e-6
    gx = (sdf(x + eps * c, v - eps * s) - sdf(x - eps * c, v + eps * s)) / (2 * eps)
    gy = (sdf(x + eps * s, v + eps * c) - sdf(x - eps * s, v - eps * c)) / (2 * eps)
    grads.extend(np.linalg.norm(np.c_[gx, gy] - y[:, 2:], axis=1))
assert max(errors) < 1e-8 and max(residuals) < 0.000251
valid = a["valid"] & (np.asarray(grads) <= 0.04)
np.save(out / "gradient_valid.npy", valid)
report = dict(
    gradient_retained=int(valid.sum()),
    n=len(errors),
    max_critical_error=max(errors),
    max_grid_improvement=max(0.0, max(residuals)),
    gradient_difference_over_004=int((np.array(grads) > 0.04).sum()),
    unstable=int((~a["valid"]).sum()),
    inside=int((a["y"][:, 0] < 0).sum()),
    union_unresolved=int((~a["union_valid"]).sum()),
)
print(report)
(out / "audit.json").write_text(json.dumps(report, indent=2))
