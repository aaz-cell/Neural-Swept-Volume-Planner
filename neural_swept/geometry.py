"""共享 C++ 几何监督。距离单位米，角度弧度，u 为归一化时间。"""

from pathlib import Path
import ctypes as ct
import numpy as np
import yaml

root = Path(__file__).resolve().parents[1]
T = np.array(
    yaml.safe_load(
        (root / "planner_experiments/config/robot_shapes/t_shape.yaml").read_text()
    )["footprint"]
)
lib = ct.CDLL(str(root / "results/labels.so"))
ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
lib.labels.argtypes = [ptr, ct.c_int, ptr, ct.c_int, ct.c_int, ptr]
lib.labels.restype = None


def query(x, n=96, p=T):
    x = np.ascontiguousarray(x, dtype=float).reshape(-1, 10)
    p = np.ascontiguousarray(p, dtype=float).reshape(-1, 2)
    assert n > 0 and len(p) >= 3
    y = np.empty((len(x), 11))
    lib.labels(p, len(p), x, len(x), n, y)
    return y


def poses(x, u):
    u = x[:, 6:7] + np.asarray(u) * (x[:, 7:8] - x[:, 6:7])
    return (
        x[:, None, :3]
        + (x[:, None, 3:6] - x[:, None, :3])
        * (u**3 * (10 - 15 * u + 6 * u * u))[:, :, None]
    )


def features(x):
    q = poses(x, np.linspace(0, 1, 5))
    c, s = np.cos(q[:, :, 2]), np.sin(q[:, :, 2])
    dx, dy = (x[:, None, 8:] - q[:, :, :2]).transpose(2, 0, 1)
    return np.stack([c * dx + s * dy, c * dy - s * dx], 2).reshape(-1, 10)
