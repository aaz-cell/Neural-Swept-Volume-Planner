"""Offline variant: transfer local increments only, verify against original data."""

from online9 import *
from diagnose9 import canon


def canonical_repair(sc):
    st = begin(sc, Counter())
    frame = canon(sc)
    x = begin(frame, Counter())
    s = Counter()
    a, _ = pick(x, 7, s, 801)
    hist = [x]
    follow(hist, -1, a, s, 8)
    dc = hist[-1].c - x.c
    dc[:, :, :2] = dc[:, :, :2] @ rot(sc[1][0, 2]).T
    c = st.c + dc
    ok = verify(State(sc, c, st.a), Gate(st, s, 5), s) == "ok"
    if ok:
        replay(sc, State(sc, c, st.a))
    return a, ok, dc, c if ok else None


def run():
    rows = []
    rng = np.random.default_rng(9821)
    for k in range(60):
        sc = scene7("hard", k)[0]
        name, q, t, o = sc
        a, ok, dc, _ = canonical_repair(sc)
        ang = rng.uniform(-6, 6)
        p = rng.normal(size=2)
        r = rot(ang)
        alt = (
            name,
            np.c_[q[:, :2] @ r.T + p, q[:, 2] + ang],
            t,
            rng.permutation(o @ r.T + p),
        )
        b, check, d, _ = canonical_repair(alt)
        dc[:, :, :2] = dc[:, :, :2] @ r.T
        rows.append(
            dict(
                k=k,
                a=a,
                b=b,
                verified=int(ok),
                transformed=int(check),
                error=abs(dc - d).max(),
            )
        )
    write("frame", rows)


if __name__ == "__main__":
    run()
