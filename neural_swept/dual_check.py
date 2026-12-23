"""四个轮廓分别核对 CPU C++ 双输出与 PyTorch 结果。"""

from multidata import *
import sys, os

d = Path(sys.argv[1])
lib2 = ct.CDLL(os.getenv("DUAL_CHECK_SO", str(root / "results/dual_check.so")))
lib2.check.argtypes = [ct.c_char_p, ptr, ct.c_int, ptr, ct.c_int, ptr]
a = np.load((Path(sys.argv[2]) if len(sys.argv) > 2 else d) / "dual.npz")
b = np.load(d / "predictions.npz")
x = a["x"][a["split"] == 2]
# 同一轨迹的全部查询必须在同一个集合中，允许每组点数变化。
_, first, inverse = np.unique(a["group"], return_index=True, return_inverse=True)
assert set(a["split"].tolist()) == {0, 1, 2}
assert np.array_equal(a["split"], a["split"][first][inverse])
for j, p in enumerate(polys):
    ids = np.where(b["ids"] == j)[0]
    if "region" not in b:
        ids = ids[:1024]
    out = np.empty((len(ids), 8))
    assert lib2.check(str(d / "shared.txt").encode(), p, len(p), x[ids], len(ids), out)
    valid = out[:, 4] > 0
    if "region" in b:
        keep = out[:, 7] >= 0
        assert np.all(keep[b["truth"][ids, 0] <= 0.09])
        same = out[:, 6] == b["region"][ids]
        print(
            "regional", names[j], "kept", keep.sum(), "route_differences", (~same).sum()
        )
        assert same.all()
        assert np.max(np.abs(out[:, 5] - b["t_pred"][ids])) < 1e-4
    delta = abs(out[:, :4] - np.c_[b["pred"][ids], b["go"][ids]])[valid].max(0)
    print(names[j], valid.sum(), delta)
    assert valid.mean() > 0.95 and delta[:2].max() < 1.0e-5 and delta[2:].max() < 0.001
assert not lib2.check(str(d / "shared.txt").encode(), p * 2, len(p), x, 1, out)
