from gate7 import *


def test(job):
    sp, i = job
    sc, m, ref = scene7(sp, i)
    rows = []
    seen = set()
    tic = now()
    for k in range(A):
        s = Counter()
        st = begin(sc, s)
        d, l = st.move(k, s)
        sig = d.round(9).tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        z, w, _ = rollout(st, [k], Gate(st, s, 1), s)
        rows.append((k, z, w))
    ms = elapsed(tic)
    for k, z, w in rows:
        if w == "ok":
            assert reason(evaluate5(sc, z.c, Counter())) == "ok"
    st = begin(sc, Counter())
    diff = (ref - st.c)[:, 0]
    p = st.l.ids
    d = st.l.add(st.c, diff[p])
    local = evaluate5(sc, d, Counter())
    assert reason(evaluate5(sc, ref, Counter())) == "ok"
    meta = dict(
        **m,
        enum_ms=ms,
        distinct=len(seen),
        one=sum(w == "ok" for k, z, w in rows),
        local_ref=int(reason(local) == "ok"),
        global_ref=1
    )
    # Exhaust the ordered 12 x 12 menu, including alternatives at the second state.
    two = []
    if i < 45:
        for k in range(A):
            for j in range(A):
                s = Counter()
                tic = now()
                z, w, _ = rollout(st, [k, j], Gate(st, s, 5), s)
                cost = elapsed(tic)
                if w == "ok":
                    assert reason(evaluate5(sc, z.c, Counter())) == "ok"
                two.append(
                    dict(seed=m["seed"], id=i, k=k, j=j, ok=int(w == "ok"), ms=cost)
                )
    return meta, two


if __name__ == "__main__":
    data = batch("exhaust", [("hard", i) for i in range(300)], test)
    save("exhaust", [d[0] for d in data])
    save("two", [x for d in data for x in d[1]])
