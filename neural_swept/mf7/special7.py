from online7 import *


def study(job):
    sp, i = job
    sc, m, ref = scene7(sp, i)
    st = begin(sc, Counter())
    n, q, t, o = sc
    ds = lambda c: np.array([gate5(n, c, t, p[None])[:, 0].min() for p in o])
    r = dict(**m)
    d0 = ds(st.c)
    paths = []
    scores = []
    for k in range(A):
        s = Counter()
        tr = []
        z, w, _ = rollout(st, [k], Gate(st, s, 5), s, trace=tr)
        if w == "ok":
            assert reason(evaluate5(sc, z.c, Counter())) == "ok"
        paths.append(z.c)
        scores.append(int(w == "ok"))
        if k == 0:
            d1 = ds(tr[0][2].c) if tr else d0
            r.update(
                new_collision=int(((d0 >= 0) & (d1 < 0)).any()),
                removed=int(((d0 < 0) & (d1 >= 0)).any()),
            )
    if len(st.a):
        pos = st.a[st.a[:, 8].argmin()]
        i0 = int(pos[22])
        obs = o[int(pos[0])]
        # Opposite lateral sides at closest pass measured along the original tangent.
        v = at(st.c, pos[None], 1)[0, :2]
        normal = np.array([-v[1], v[0]]) / max(np.linalg.norm(v), 1e-6)
        sides = []
        for k, c in enumerate(paths):
            if scores[k]:
                xy = (basis(t[:, None] * np.linspace(0, 1, 33)) @ c)[:, :, :2].reshape(
                    -1, 2
                ) - obs
                sides.append(xy[np.linalg.norm(xy, axis=1).argmin()] @ normal)
        r["opposite"] = int(
            min(sides, default=0) < -0.09 and max(sides, default=0) > 0.09
        )
    r.update(
        early_only=int(scores[6] and not scores[7]),
        rotation_only=int(scores[3] and not scores[2]),
        wide_only=int(scores[8] and sum(scores) == 1),
        all_failed=int(not any(scores)),
    )
    return r


if __name__ == "__main__":
    save(
        "phenomena",
        batch(
            "phenomena",
            [
                (sp, i)
                for sp, count in [("hard", 300), ("ID", 500)]
                for i in range(count)
            ],
            study,
        ),
    )
