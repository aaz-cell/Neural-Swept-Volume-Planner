"""完整合成与地图留出集上的候选路由、距离、时刻和梯度互操作核查。"""

from multidata import polys, features, poses
from geometry import ptr
import numpy as np, sys, ctypes as ct
from pathlib import Path

d = Path(sys.argv[1])
lib = ct.CDLL(str(d / "topk_check.so"))
lib.check.argtypes = [ct.c_char_p, ptr, ct.c_int, ptr, ct.c_int, ptr]
for name, file in [("synthetic", sys.argv[2]), ("minco", sys.argv[3])]:
    b = np.load(d / (name + ".npz"))
    a = np.load(file)
    mask = a["split"] == 2
    if name == "synthetic":
        x = a["x"][mask]
        z = np.c_[features(x), poses(x, np.linspace(0, 1, 5))[:, :, 2]]
    else:
        z = np.c_[a["z"][mask], a["angle"][mask]]
    out = np.empty((len(z), 10))
    for k, p in enumerate(polys):
        for ids in np.array_split(np.flatnonzero(b["ids"] == k), 32):
            if not len(ids):
                continue
            tmp = np.empty((len(ids), 10))
            assert lib.check(
                str(d / "shared.txt").encode(),
                p,
                len(p),
                np.ascontiguousarray(z[ids]),
                len(ids),
                tmp,
            )
            out[ids] = tmp
    expected = np.c_[b["pred"], b["go"]]
    same = (out[:, 5:7] == b["regions"]).all(1)
    winner = np.take_along_axis(
        b["regions"], b["pair"][:, :, 0].argmin(1)[:, None], axis=1
    ).ravel()
    stable = same & (out[:, 7] == winner)
    delta = abs(out[stable, :5] - expected[stable]).max(0)
    print(
        name,
        len(out),
        "route differences",
        sum(~same),
        "winner differences",
        sum(~stable),
        "disagree",
        int(out[:, 8].sum()),
        "valid",
        int(out[:, 9].sum()),
        "max abs error",
        delta,
    )
    if name == "synthetic":
        print("L regression", out[6835])
    assert stable.mean() > 0.9999 and delta[:3].max() < 1e-4 and delta[3:].max() < 1e-3
    np.save(d / (name + "-cpp.npy"), out)
