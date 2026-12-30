from online9 import *


def visit(job):
    sp, k, offset, exhaust = job
    sc, m = scene(sp, k, offset)
    s = Counter()
    tic = now()
    st = begin(sc, s)
    a, b = pick(st, 7, s, 801)
    hist = [st]
    out = []
    why = follow(hist, -1, a, s, 2)
    if why == "ok":
        replay(sc, hist[-1])
        return []
    if len(hist) != 3 or not len(hist[-1].a):
        return []
    choices = (
        range(6) if exhaust else [decide(hist, a, "Value", s, 801, elapsed(tic), 35, 6)]
    )
    for d in choices:
        path = hist.copy()
        w = follow(path, d, b, Counter(), 2)
        if w == "ok":
            replay(sc, path[-1])
        if not exhaust and (w == "ok" or not len(path[-1].a)):
            continue
        x = feature(path, a, elapsed(tic), 35, 4)
        for e in range(6):
            z = path.copy()
            t = now()
            reason0 = (
                w
                if w == "ok" or not len(z[-1].a)
                else follow(z, e, b, Counter(), 4 if exhaust else 8)
            )
            cost = elapsed(t)
            if reason0 == "ok":
                replay(sc, z[-1])
            out.append(
                (
                    dict(
                        split=sp,
                        seed=m["seed"],
                        d=d,
                        e=e,
                        success=int(reason0 == "ok"),
                        steps=len(z) - len(path),
                        ms=cost,
                        remaining=vio(z[-1].a),
                        new=len(danger(z[-1].a) - danger(path[-1].a)),
                    ),
                    x,
                )
            )
    return out


if __name__ == "__main__":
    params(801)
    weights8(801)
    for tag, n, offset, exhaust in [
        ("aug", 100, 6000000, False),
        ("two", 20, 4075000, True),
    ]:
        jobs = list(
            it.product(
                ["ID", "hard", "Combined", "Density", "Topology"],
                range(n),
                [offset],
                [exhaust],
            )
        )
        data = [x for v in runbatch(tag, jobs, visit) for x in v]
        write(tag, [r for r, x in data])
        if not exhaust:
            np.savez(
                O / "aug.npz",
                X=np.stack([x for _, x in data[::6]]),
                Y=np.array(
                    [
                        [r[k] for k in ["success", "steps", "ms", "remaining", "new"]]
                        for r, x in data
                    ]
                ).reshape(-1, 6, 5),
            )
