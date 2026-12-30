"""Separate instrumented rollouts. Timing never replaces the headline uninstrumented trials."""

from net10 import *
import branch7


def measure(i):
    sc, m = sample("test", i)
    old = branch7.linear
    log = Counter()

    def timed(*args):
        start = now()
        ret = old(*args)
        log["jacobian_ms"] += elapsed(start)
        return ret

    branch7.linear = timed
    try:
        tr = []
        row, _ = repair(sc, "C5", np.inf, trace=tr)
    finally:
        branch7.linear = old
    return dict(idx=i, jacobian_ms=log["jacobian_ms"], **row)


if __name__ == "__main__":
    pin()
    warm()
    measure(0)
    write("profile", [measure(i) for i in range(100)])
