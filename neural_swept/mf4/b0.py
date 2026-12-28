"""Reuse MF2 solve and only inject the all-variable policy into a private function namespace."""

from common4 import *
import types

full = types.FunctionType(
    solve.__code__,
    dict(solve.__globals__, mask=lambda s, cfg: np.arange(len(s[1]) - 2)),
    name="full",
    argdefs=solve.__defaults__,
)


def run(job):
    id, s = job
    r, _ = full(s, "E0", "long", CONFIG)
    assert r["selected_points"] == 2
    return id, dict(id=id, group="B0", **r)


if __name__ == "__main__":
    for n in NAMES:
        geo(n)
    save("b0", repeat("b0", list(scenes()), run))
