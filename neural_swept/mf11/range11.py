"""11.74. Does the remaining gap disappear with more states in the same graph?"""

from runs11 import *


class More(Runs):
    local_arcs = staticmethod(functools.partial(edges, mode=2, levels=8, limit=120000))


class Twice(Runs):
    local_arcs = staticmethod(functools.partial(edges, mode=2, levels=16, limit=120000))


def profile(g, sc, name, key, cap):
    return window(
        g,
        sc,
        name,
        "axial",
        cap,
        review={"retry": Retry, "more": More, "twice": Twice}[key],
    )


def study(split, cap):
    ext = {"source": fine, "population": 72} if split == "fine" else {}
    methods = ["retry", "more", "twice"]
    tag = "range_" + ("diag_" if cap > 35 else "") + split
    paired11.compare(
        tag,
        split,
        False,
        methods,
        cap,
        117401,
        profile,
        more,
        stamp=dict(nodes=[4000, 120000, 120000], angles=[8, 8, 16]),
        **ext
    )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        study(split, 2500.0)
        study(split, 35.0)
