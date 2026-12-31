"""Account for the BARN grid / Gazebo discrepancy without modifying any world."""

from protocol import *
import zipfile
from scipy.ndimage import binary_erosion, generate_binary_structure


def one(i):
    with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:

        def arr(k):
            return np.load(io.BytesIO(z.read(f"BARN_dataset/{k}_files/{k}_{i}.npy")))

        g = arr("grid").astype(bool)
        q = arr("path")
    grid, t = old.barn(i)
    w = grid.a[34:64].T
    xy = grid.world(q[:, ::-1] + [34, 0])
    assert np.allclose(xy, (q + 0.5) * 0.15 + [-4.5, 5.1])
    assert not w[tuple(q.T)].any() and not g[tuple(q.T)].any()
    a = dict(
        map=i,
        missing=int((g & ~w).sum()),
        extra=int((w & ~g).sum()),
        grid=int(g.sum()),
        world=int(w.sum()),
        start_x=xy[0, 0],
        start_y=xy[0, 1],
        goal_x=xy[-1, 0],
        goal_y=xy[-1, 1],
        raw_path_nodes=len(q),
    )
    for n, mode in [(4, 1), (8, 2)]:
        inner = binary_erosion(g, generate_binary_structure(2, mode))
        a[f"missing_noninner{n}"] = int((g & ~w & ~inner).sum())
        a[f"kept_inner{n}"] = int((inner & w).sum())
    return a


if __name__ == "__main__":
    v = parallel(one, range(300), 6)
    write(OUT / "barn_alignment.csv", v)
    print(
        {
            k: sum(r[k] for r in v)
            for k in v[0]
            if k not in ["map"] and not k.startswith(("start", "goal"))
        }
    )
