"""Optional numerical experiment only. Stopped knots join pure drives and turns."""

from base5 import *


def dd(y, reverse):
    # Common endpoints and heading. Three drives separated by turns, plus
    # zero-translation rotations at the start and the end.
    xy = np.array([[0, 0], [1.6, y], [3.2, y], [4.8, 0]])
    heading = np.arctan2(*np.diff(xy, axis=0).T[::-1])
    if reverse:
        heading += np.pi
    p = [[0, 0, 0]]
    for j, h in enumerate(heading):
        p.extend([[*xy[j], h], [*xy[j + 1], h]])
    p = np.array(p + [[4.8, 0, 0]])
    t = np.array([4.0, 4.0, 2.0, 4.0, 2.0, 4.0, 4.0])
    C = np.zeros((7, 6, 3))
    C[:, 0] = p[:-1]
    C[:, 3:] = (
        np.diff(p, axis=0)[:, None, :]
        * np.array([10, -15, 6])[None, :, None]
        / t[:, None, None] ** np.arange(3, 6)[None, :, None]
    )
    return C, t


if __name__ == "__main__":
    rows = []
    for name in names:
        for reverse in (True, False):
            for wall in (False, True):
                o = (
                    np.array([[2.4, 0.0], [2.4, 1.1], [2.4, -1.1]])
                    if wall
                    else np.array([[2.4, 0.0]])
                )
                for y in (0.0, 0.53, -0.53, 0.84, -0.84):
                    c, t = dd(y, reverse)
                    m = stats4(c, t, gate5(name, c, t, o))
                    w = t[:, None] * np.linspace(0, 1, 65)
                    p = basis(w) @ c
                    v = basis(w, 1) @ c
                    speed = (
                        v[:, :, 0] * np.cos(p[:, :, 2])
                        + v[:, :, 1] * np.sin(p[:, :, 2])
                    ).min()
                    ok = reason(m) == "ok" and m["lateral"] < 1e-8
                    rows.append(
                        dict(
                            name=name,
                            reverse=int(reverse),
                            wall=int(wall),
                            y=y,
                            forward_only=int(ok and speed >= -1e-8),
                            either=int(ok),
                            **m
                        )
                    )
                    assert m["lateral"] < 1e-8 and m["join"] < 1e-7
    save5("dd", rows)
    for w in (0, 1):
        for k in ("forward_only", "either"):
            print(
                w,
                k,
                sum(
                    any(
                        r[k]
                        for r in rows
                        if r["wall"] == w and r["name"] == n and r["reverse"] == rev
                    )
                    for rev in (0, 1)
                    for n in names
                ),
            )
