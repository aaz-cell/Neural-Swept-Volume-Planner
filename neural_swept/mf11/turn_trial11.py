"""A negative development example is kept as a diagnostic, not a test split."""

from lift11 import *


def tilecase():
    g, a = load(("maze", "maze512-1-6.map", "rect"))
    m, sc = next((m, sc) for m, sc in a if int(m["id"]) == 11475)
    return g, m, sc


def single():
    g, m, sc = tilecase()
    name, q, t, o = sc
    s = Solid(partition(name)[0], g, gate=1)
    rows = []
    for p, k, j in [(2, 8, 0), (4, 16, 0), (4, 16, 1), (8, 32, 1)]:
        a = now()
        v, x = attempt(s, q, p, k, j, 5000.0, maxloops=250000)
        v.update(time_ms=ms(a), phase=p, bins=k, joint=j)
        if x is not None:
            c0, t0 = profile(x)
            r = lift(x, t)
            v.update(duration=t0.sum(), within=int(r is not None))
            if r is not None:
                c1, t1 = r
                v["checked"] = s.check(c1, t1)[0]
                v["deriv"] = limits(c1, t1)[0].min()
                v["veto"] = audit(g, (name, q, t1, o), c1)[0]
        print(v, flush=True)
        rows.append(v)
    write(OUT / "turn_trial.csv", rows)


if __name__ == "__main__":
    single()
