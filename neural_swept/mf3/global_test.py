"""Evaluate the induced whole-body estimate on all unique queries of the four MF1 shapes."""

from accuracy import prediction, load, metric
from data3 import *


def run():
    src = load(OUT / "data", 3)
    _, index = np.unique(src["x"][:, :23], axis=0, return_index=True)
    index = index[src["info"][index, 1] < 4]
    a = {k: v[index].copy() for k, v in src.items()}
    x = a["x"]
    y = a["y"]
    bench = {"Top2": np.load(OUT / "prediction.npz")["Top2"][index]}
    b = {k: np.repeat(v, 8, axis=0) for k, v in a.items()}
    b["x"][:, 23] = np.tile(np.arange(8), len(index))
    for i, name in enumerate(NAMES[:4]):
        ix = b["info"][:, 1] == i
        b["y"][ix], b["f"][ix] = teach(name, b["x"][ix], 24)
    bad = b["y"][:, 21] == 0
    for key in ["Grid", "E"]:
        z = prediction(b, key)
        z[bad, 0] = b["y"][bad, 0]
        z[bad, 1] = b["y"][bad, 1]
        ids = z[:, 0].reshape(-1, 8).argmin(1) + 8 * np.arange(len(index))
        bench[key] = z[ids]
    # Exclude uncertain gradient labels for all methods, including OOD winner.
    t = y[:, 18]
    q = np.einsum(
        "ij,ijk->ik", np.vander(t, 6, increasing=True), x[:, :18].reshape(-1, 6, 3)
    )
    dx, dy = (x[:, 21:23] - q[:, :2]).T
    y[:, 0] = y[:, 14]
    y[:, 1] = (t - x[:, 19]) / (x[:, 20] - x[:, 19])
    y[:, 4:6] = y[:, 15:17]
    y[:, 6:8] = -y[:, 4:6]
    y[:, 8] = dy * y[:, 4] - dx * y[:, 5]
    a["support"] = (
        np.einsum("ij,ijk->ik", np.vander(t, 6, increasing=True), a["jac"])[:, :, None]
        * y[:, None, 6:9]
    )
    a["valid"] = (y[:, 17] == 0) & ~bad.reshape(-1, 8).any(1)
    # Physical fallback uses only the lower bound and coarse query, never the test label.
    risk = b["y"][:, 22].reshape(-1, 8).min(1) <= 0
    raw = b["y"][::8]
    u = raw[:, 18]
    gx, gy = raw[:, 15:17].T
    pose = np.einsum(
        "ij,ijk->ik", np.vander(u, 6, increasing=True), x[:, :18].reshape(-1, 6, 3)
    )
    yaw = gx * (x[:, 22] - pose[:, 1]) - gy * (x[:, 21] - pose[:, 0])
    phi = np.einsum("ij,ijk->ik", np.vander(u, 6, increasing=True), a["jac"])
    grad = (phi[:, :, None] * np.c_[-gx, -gy, yaw][:, None, :]).reshape(-1, 6)
    geom = np.c_[
        raw[:, 14],
        (u - x[:, 19]) / (x[:, 20] - x[:, 19]),
        np.zeros(len(u)),
        gx,
        gy,
        yaw,
        grad,
    ]
    bench["E_body"] = np.where(risk[:, None], geom, bench["E"])
    bench["Grid_body"] = np.where(risk[:, None], geom, bench["Grid"])
    bench["Body24"] = geom
    rows = []
    for label, ix in [
        ("all", np.ones(len(y), bool)),
        ("exterior", y[:, 0] >= 0),
        ("penetration", y[:, 0] < 0),
    ]:
        for key, z in bench.items():
            r = metric(a, z, ix, key, label)
            r["ood_cells"] = int(bad.reshape(-1, 8)[ix].sum())
            r["body24"] = (
                int(sum(risk[ix]))
                if key.endswith("_body")
                else int(ix.sum()) if key == "Body24" else 0
            )
            rows.append(r)
            print(
                key,
                label,
                len(y[ix]),
                r["mae"],
                r["angle"],
                r["risk_p99"],
                r["support_angle"],
            )
    write(OUT / "global.csv", rows)
    np.savez_compressed(
        OUT / "global.npz",
        **bench,
        index=index,
        truth=y[:, 0],
        valid=a["valid"],
        ood=bad.reshape(-1, 8)
    )


if __name__ == "__main__":
    run()
