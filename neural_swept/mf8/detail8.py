from policy8 import *


def detail(job):
    sp, k = job
    sc, m, _ = scene7(sp, k)
    st = begin(sc, Counter())
    if not vio(st.a):
        return []
    vs = []
    sets = []
    err = []
    for a in range(12):
        d, l = st.move(a, Counter())
        nxt = advance(st, d, l, Counter())
        vs.append(((d - st.c)[:, 0] * [1, 1, st.R]).ravel())
        sets.append(danger(nxt.a))
        err.append(np.mean(abs(fixed(sc, d, st.a) - descriptor(st, d)[1])))
    v = np.stack(vs)
    unit = v / np.maximum(1e-10, np.linalg.norm(v, axis=1, keepdims=True))
    return [
        dict(
            split=sp,
            id=k,
            a=a,
            b=b,
            cos=unit[a] @ unit[b],
            distance=np.linalg.norm(v[a] - v[b]) / st.R,
            jaccard=(
                len(sets[a] & sets[b]) / len(sets[a] | sets[b])
                if sets[a] | sets[b]
                else 1
            ),
            linear_error=err[a],
        )
        for a, b in pairs
    ]


if __name__ == "__main__":
    write(
        "directions",
        [
            r
            for rows in runbatch(
                "directions",
                [(sp, k) for sp, n in [("hard", 300), ("ID", 500)] for k in range(n)],
                detail,
            )
            for r in rows
        ],
    )
