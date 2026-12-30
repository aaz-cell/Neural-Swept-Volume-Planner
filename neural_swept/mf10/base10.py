import os
import sys

os.environ.setdefault("MF9_OUT", "results/mf10")
from online9 import *
from diagnose9 import canon
from factors9 import external

if not __debug__:
    raise RuntimeError("Safety audits require assertions enabled")
if O.resolve() == Path("results/mf9").resolve():
    raise RuntimeError("Set MF9_OUT to a dedicated MF10 output directory via run.sh")
ROOT = Path(os.getenv("MF10_MODEL", "models/mf10"))
ROOT.mkdir(parents=True, exist_ok=True)
B = [
    (0, "Long", 4),
    (0, "Long", 8),
    (1, "Long", 8),
    (13, "Long", 8),
    (6, "Long", 8),
    (7, "Long", 8),
    (7, "Value", 8),
]


def pin():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    params(801)
    weights8(801)
    for i in range(7):
        baseline(scene("hard", 0, 51000000)[0], i)


def baseline(sc, i, cap=35, limit=np.inf, k=8):
    a, key, h = B[i]
    return solve(sc, a, key, cap, total=h if k == 8 else k, limit=limit)


# Keep MF9 frozen. Capture discordant full replays instead of aborting the batch.
from types import FunctionType


def audit10(sc, row, c):
    t0 = now()
    m = evaluate5(sc, c, Counter())
    wrong = int(row["success"] and reason(m) != "ok")
    row.update(**m, audit_ms=elapsed(t0), wrong=wrong)
    if wrong:
        row.update(success=0, reason="audit_" + reason(m))


solve = FunctionType(
    solve.__code__,
    dict(solve.__globals__, audit=audit10),
    solve.__name__,
    solve.__defaults__,
)

if __name__ == "__main__":
    pin()
    (O / "turtlebot3_world.pgm").write_bytes(
        Path("results/mf9/turtlebot3_world.pgm").read_bytes()
    )
    rows = []
    for k in range(int(sys.argv[1])):
        for sp in counts:
            sc, m = scene(sp, k, 10000000)
            for i in np.random.default_rng(m["seed"]).permutation(7):
                r, _ = baseline(sc, i)
                rows.append(dict(**m, method="B" + str(i), **r))
        if k % 5 == 0:
            print(k, flush=True)
    write("baseline", rows)
    write("points", [x for i in range(50) for x in external((i,))])
