"""Exact subtraction of endpoint masks from required-free rotation tests."""

import sys, json
import ctypes as ct
from pathlib import Path
import numpy as np
from protocol import Grid, OUT, partition, write, pin
from rowrequest11 import selected, experiment
from solid11 import Solid, ptr
from ipa11 import register

S = json.loads(Path(__file__).with_suffix(".json").read_text())
lib = ct.CDLL(str(OUT / "ring11.so"))
ring = lib.ring11
ring.argtypes = selected.argtypes
ring.restype = selected.restype
compare = lib.match_masks11
compare.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
compare.restype = ct.c_int


def test():
    pin()
    register()
    rows = []
    for n in (
        "rect",
        "chisel11",
        "recess11",
        "slot126",
        "arm141",
        "U",
        "T",
        "long",
        "L",
        "hook",
        "jackal",
        "circle",
    ):
        body = partition(n)[0]
        for pitch, f, k in [(0.05, 1, 16), (0.05, 3, 32), (0.12, 5, 24), (0.15, 7, 12)]:
            g = Grid(np.zeros((71, 80), bool), pitch).setup()
            s = Solid(body, g, gate=2)
            out = np.zeros(6)
            check = compare(s.handle, f, k, ptr(out))
            assert check == 0 and out[-1] == k
            rows.append(
                dict(
                    name=n,
                    pitch=pitch,
                    f=f,
                    k=k,
                    endpoints=int(out[0]),
                    turn=int(out[1]),
                    residual=int(out[2]),
                    missing=int(out[3]),
                    nonzero=int(out[4]),
                )
            )
    write(OUT / "ring_test.csv", rows)
    print(
        "offsets",
        len(rows),
        sum(r["k"] for r in rows),
        sum(r["turn"] for r in rows),
        sum(r["residual"] for r in rows),
    )


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        if phase == "test":
            test()
        else:
            experiment(
                "ring", S, dict(eager=selected, ring=ring), phase, retain_limits=True
            )
