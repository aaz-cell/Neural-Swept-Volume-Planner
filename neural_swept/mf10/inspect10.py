from net10 import *


def transfer(sc):
    st = begin(sc, Counter())
    frame = canon(sc)
    tr = []
    r, c = repair(frame, "C5", np.inf, trace=tr)
    d = tr[-1][1].c - tr[0][0].c if tr else st.c * 0
    d[:, :, :2] = d[:, :, :2] @ rot(sc[1][0, 2]).T
    s = Counter()
    out = State(sc, st.c + d, st.a)
    valid = verify(out, Gate(st, s, 5), s) == "ok"
    if valid:
        replay(sc, out)
    return int(valid), d


def frame():
    rows = []
    for i in range(30):
        sc, _ = sample("test", i)
        n, q, t, o = sc
        R = rot(0.73)
        v = np.array([3.0, 2.0])
        y = (
            n,
            np.c_[q[:, :2] @ R.T + v, q[:, 2] + 0.73],
            t,
            np.ascontiguousarray(o[::-1] @ R.T + v),
        )
        a, d = transfer(sc)
        b, e = transfer(y)
        d[:, :, :2] = d[:, :, :2] @ R.T
        rows.append(dict(idx=i, original=a, moved=b, error=abs(d - e).max()))
    write("canonical", rows)


def repeat(job):
    (i,) = job
    sc, m = sample("test", i)
    out = []
    for key in ["C0", "C4", "C5", "C6"]:
        for seed in ([1001] if key == "C0" else [1001, 1002, 1003]):
            r, _ = repair(sc, key, np.inf, seed=seed)
            out.append(dict(idx=i, method=key, network=seed, **r))
    return out


if __name__ == "__main__":
    warm()
    frame()
    write(
        "frozen_steps",
        [
            r
            for rows in runbatch(
                "no_cap", [(i,) for i in range(int(sys.argv[1]))], repeat
            )
            for r in rows
        ],
    )
