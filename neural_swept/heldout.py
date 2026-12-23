"""复用 v1 独立 T 形测试集，逐条比较并检查保守偏移对误报的影响。"""

from geometry import *
import sys, json

src, d = map(Path, sys.argv[1:3])
a = np.load(src / "data.npz")
test = a["split"] == 2
x = a["x"][test]
truth = a["y"][test, 0]
old = np.loadtxt(src / "test.csv", delimiter=",")[:, 1]
assert len(x) == len(old)
lib2 = ct.CDLL(str(root / "results/dual_check.so"))
lib2.check.argtypes = [ct.c_char_p, ptr, ct.c_int, ptr, ct.c_int, ptr]
out = np.empty((len(x), 5))
assert lib2.check(str(d / "shared.txt").encode(), T, len(T), x, len(x), out)


def metrics(p):
    return dict(
        mae=float(abs(p - truth).mean()),
        rmse=float(np.sqrt(((p - truth) ** 2).mean())),
        collision_miss=float((p[truth < 0] >= 0).mean()),
        safe_miss=float((p[truth < 0.09] >= 0.09).mean()),
        fp=float((p[truth >= 0] < 0).mean()),
    )


report = dict(
    n=len(x),
    valid=int(out[:, 4].sum()),
    first=metrics(old),
    dual=metrics(out[:, 0]),
    guard=metrics(out[:, 0] - 0.004),
)
print(report)
(d / "same_test.json").write_text(json.dumps(report, indent=2))
