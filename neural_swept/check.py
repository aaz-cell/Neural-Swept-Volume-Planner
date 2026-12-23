"""逐项核对 C++ 前向、PyTorch 导出与查询点/两端位姿中心差分。"""

import sys
from geometry import *

path = Path(sys.argv[1])
data = np.load(path / "data.npz")
lib.infer.argtypes = [ct.c_char_p, ptr, ptr, ct.c_int, ptr]


def run(x, file=path / "model.txt", poly=T):
    out = np.empty((len(x), 10))
    if not lib.infer(str(file).encode(), poly, np.ascontiguousarray(x), len(x), out):
        return None
    return out


x = data["x"][data["split"] == 2][:256].copy()
out = run(x)
ok = out[:, 1] > 0
assert (
    ok.sum() > 150 and run(x, path / "missing") is None and run(x, poly=T * 2) is None
)
assert run(x + np.eye(10)[9] * 10)[:, 1].sum() == 0
for i in range(3):
    ids = set(data["group"][data["split"] == i])
    assert not ids.intersection(data["group"][data["split"] != i])
pred = np.loadtxt(path / "test.csv", delimiter=",")[: len(x), 1]
err = np.max(abs(out[ok, 0] - pred[ok]))
assert err < 1e-5, err
delta = []
for j, k in enumerate([8, 9, 0, 1, 2, 3, 4, 5]):
    e = np.eye(10)[k] * 1e-5
    fd = (run(x + e)[:, 0] - run(x - e)[:, 0]) / 2e-5
    delta.append(np.max(abs(fd - out[:, 2 + j])[ok]))
assert max(delta) < 1e-4, delta
print("N, max export error, max FD error", ok.sum(), err, max(delta))
assert not np.any((data["y"][:, 0] <= 0.05) & (data["y"][:, 10] == 0))
