from value7 import *


def job(i):
    sc, m, _ = scene7("train", i)
    s = Counter()
    st = begin(sc, s)
    if not vio(st.a):
        return None
    k = score7(nets, "N5", *features7(st)).argmax()
    d, l = st.move(k, s)
    st = advance(st, d, l, s, True)
    if not vio(st.a):
        return None
    X, aux = features7(st, 30)
    rows = []
    for h in range(A):
        times = []
        for rep in range(3):
            start = now()
            ss = Counter()
            z, w, new = rollout(st, [h], Gate(st, ss, 1), ss, 3)
            times.append(elapsed(start))
        audit = evaluate5(sc, z.c, Counter())
        assert w != "ok" or reason(audit) == "ok"
        rows.append(
            dict(
                seed=m["seed"],
                state=1,
                action=h,
                success=int(w == "ok"),
                ms=np.median(times),
                violation=max(0, 0.09 - audit["clearance"]),
                new=new,
                jerk=audit["jerk"],
                length=audit["length"],
                clearance=audit["clearance"],
                reason=w,
            )
        )
    return dict(X=X, aux=aux, rows=rows)


from gate7 import Gate


def wrap(arg):
    return job(arg[0])


if __name__ == "__main__":
    nets = load(keys=["N5"])
    d = batch("visited", [(i,) for i in range(int(sys.argv[1]))], wrap)
    f = OUT / "feedback"
    f.mkdir(exist_ok=True)
    for i, x in enumerate(d):
        if x:
            (f / f"{i}.pkl").write_bytes(pickle.dumps(x))
    save("feedback", [r for v in d if v for r in v["rows"]])
