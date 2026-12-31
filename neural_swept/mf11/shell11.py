"""Verify the turn intersection before reconsidering a budgeted experiment."""

from pathlib import Path
import ctypes as ct
import sys, json
from rowrequest11 import selected, experiment, audit, plans
from ring11 import ring
from protocol import write, read, pin, OUT
import numpy as np

S = json.loads(Path(__file__).with_suffix(".json").read_text())
lib = ct.CDLL(str(OUT / "shell11.so"))
shell = lib.shell11
shell.argtypes = selected.argtypes
shell.restype = selected.restype


def tracing():
    pin()
    rng = np.random.default_rng(S["test_seed"])
    lost = [
        x
        for x in read(OUT / "ring_dev.csv")
        if x["method"] == "ring" and float(x["code"]) == -2
    ]
    rows = []
    for j, name, g, b, ep in plans():
        for r in lost:
            if int(float(r["j"])) == j:
                v = audit(
                    g,
                    b,
                    ep,
                    {"eager": selected, "ring": ring, "shell": shell},
                    int(float(r["k"])),
                    int(float(r["f"])),
                    j,
                    rng,
                    strict=False,
                    retain_limits=True,
                )
                record = {row["method"]: row for row in v}
                assert (
                    record["ring"]["band_runs"] > 6000000
                    and record["shell"]["code"] == record["eager"]["code"]
                )
                rows += v
                print(j, "runs", [(p["method"], p["band_runs"]) for p in v], flush=True)
    assert len(lost) * 3 == len(rows)
    write(OUT / "shell_limits.csv", rows)


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        if phase == "limit":
            tracing()
        else:
            experiment("shell", S, dict(eager=selected, shell=shell), phase)
