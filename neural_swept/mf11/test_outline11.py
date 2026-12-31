"""Verify input polygon integrity separately from legacy eight-region Voronoi coding."""

import sys
from collections import Counter

import numpy as np

from entry11 import footprint
from protocol import OUT, write, partition
from solid_data11 import SHAPES_TRAIN, shapes


def catalog(prefix):
    shapes()
    rows = []
    for name in SHAPES_TRAIN:
        vertices = partition(name)[0]
        for k in range(len(vertices)):
            for mode in ("cycle", "subdivide"):
                q = np.roll(vertices, k, axis=0)
                if mode == "subdivide":
                    v = np.repeat(q, 2, axis=0)
                    v[1::2] = 0.5 * (q + np.roll(q, -1, axis=0))
                    q = v
                a = q.copy()
                r = dict(shape=name, offset=k, mode=mode, n=len(a))
                try:
                    label = footprint(a)
                    a.fill(np.nan)
                    r.update(
                        ok=int(np.array_equal(partition(label)[0], q)), status="ok"
                    )
                except (ValueError, AssertionError) as e:
                    r.update(ok=0, status=repr(e))
                rows.append(r)
    write(OUT / f"outlines_{prefix}.csv", rows)
    print(prefix, Counter((r["mode"], r["ok"]) for r in rows))
    if prefix == "before":
        return
    assert all(r["ok"] for r in rows)
    b = np.array([[-0.3, -0.2], [0.3, -0.2], [0.3, 0.2], [-0.3, 0.2]])
    label = footprint(b)
    assert label == footprint(np.vstack((b, b[0])))
    assert label == footprint(b[::-1])
    v = partition(label)[0]
    assert not v.flags.writeable
    try:
        v.setflags(write=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Can mutate a checked polygon")
    for bad in (
        b[:2],
        b[[0, 1, 3, 2]],
        b[[0, 1, 1, 2, 3]],
        np.vstack([b, b[0] + 1.0e-12]),
        b * np.nan,
        b * 1.0e-4,
        np.zeros((4, 3)),
        b[[0, 1, 0]],
    ):
        try:
            footprint(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Rejected geometry passed validation")


if __name__ == "__main__":
    catalog(sys.argv[1] if len(sys.argv) > 1 else "after")
