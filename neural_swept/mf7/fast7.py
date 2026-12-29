"""CPU implementation of the same N4 inference, float32 weights, no torch in timed calls."""

from online7 import *


def compact(st, budget=35):
    n, q, t, o = st.sc
    a = st.a
    G, b, r, _ = st.lin
    k = a[:, 22].astype(int)
    u = a[:, 7]
    c = st.c[k]
    p = c[:, 5]
    v = 0.0
    acc = 0.0
    for i in range(4, -1, -1):
        acc = acc * u[:, None] + 2 * v
        v = v * u[:, None] + p
        p = p * u[:, None] + c[:, i]
    cos = np.cos(p[:, 2])
    sin = np.sin(p[:, 2])

    def local(dst, z):
        x[:, dst] = cos * z[:, 0] + sin * z[:, 1]
        x[:, dst + 1] = -sin * z[:, 0] + cos * z[:, 1]

    x = np.empty((len(k), 26))
    x[:, 0] = a[:, 8]
    x[:, 1] = 0.09 - a[:, 8]
    x[:, 2] = u / t[k]
    x[:, 3] = k / len(t)
    local(4, a[:, 9:11] - p[:, :2])
    local(6, a[:, 11:13])
    x[:, 8] = a[:, 15]
    g = st.l.grad(a)
    g[:, 2::3] /= st.R
    norm = np.sqrt(np.einsum("ij,ij->i", g, g))
    unit = g / np.maximum(norm[:, None], 1e-8)
    x[:, 9] = norm
    x[:, 10] = unit @ unit.mean(0)
    x[:, 11] = abs(g) @ r
    speed = np.hypot(v[:, 0], v[:, 1])
    x[:, 12] = speed
    x[:, 13] = v[:, 2]
    x[:, 14] = (
        (v[:, 0] * acc[:, 1] - v[:, 1] * acc[:, 0]) / np.maximum(speed, 0.08) ** 3
    ).clip(-5, 5)
    dx = o[:, 0] - p[:, 0, None]
    dy = o[:, 1] - p[:, 1, None]
    z = np.hypot(dx, dy)
    z[np.arange(len(a)), a[:, 0].astype(int)] = 5
    for j, w in enumerate(
        [dx * cos[:, None] + dy * sin[:, None], dy * cos[:, None] - dx * sin[:, None]]
    ):
        x[:, 15 + 2 * j] = np.where(w > 0, z, 5).min(1)
        x[:, 16 + 2 * j] = np.where(w < 0, z, 5).min(1)
    local(19, v)
    x[:, 21] = st.R
    x[:, 22:25] = abs(g.reshape(len(g), -1, 3)).sum(1)
    x[:, 25] = t[k]
    h = np.array(
        [
            *np.ptp(partition(n)[0], axis=0),
            len(a),
            len(st.l.ids),
            r.max(),
            len(t),
            len(o),
            vio(a),
            float(conflict(a)),
            *st.hist,
            budget / 35,
        ]
    )
    return x, h


def weights(net):
    return {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}


def numpy_score(w, x, h):
    x = ((x.astype("f") - w["mu"][:26]) / w["sd"][:26]).clip(-6, 6)
    z = np.concatenate(
        [
            x.mean(0),
            x.max(0),
            ((h.astype("f") - w["mu"][26:]) / w["sd"][26:]).clip(-6, 6),
        ]
    )
    for k in ["enc.0", "enc.2", "head"]:
        z = w[k + ".weight"] @ z + w[k + ".bias"]
        if k != "head":
            z = z / (1 + np.exp(-z.clip(-70, 70)))
    v = z.reshape(A, 7)
    return (
        v[:, 6]
        + 1 / (1 + np.exp(-v[:, 0]))
        + 1 / (1 + np.exp(-v[:, 5]))
        - 0.08 * v[:, 1]
    )


def fast_rank(st, key, s, nets, remaining, rng):
    if key not in ["M10", "M12", "Top3"]:
        return rank(st, key, s, nets, remaining, rng)
    tic = now()
    x, h = compact(st, min(35, remaining))
    s["features"] += elapsed(tic)
    tic = now()
    score = numpy_score(w, x, h)
    s["inference"] += elapsed(tic)
    s["net"] += 1
    return np.argsort(-score) if np.isfinite(score).all() else [0]


def job(j):
    sp, i = j
    sc, m, _ = scene7(sp, i)
    rows = []
    for k in np.random.default_rng(i).permutation(
        ["M0", "M1", "M3", "M10", "M12", "Top3", "Rule2", "Rule3"]
    ):
        r, c = run(sc, str(k))
        audit(sc, r, c)
        rows.append(dict(r, **m))
    return rows


if __name__ == "__main__":
    import online7

    setup7([701])
    w = weights(online7.models[701][0]["N4"])
    for i in range(100):
        st = begin(scene7("hard", i)[0], Counter())
        x, h = compact(st)
        a, b = features7(st)
        assert np.allclose(x, a) and np.allclose(h, b)
        assert np.allclose(
            numpy_score(w, x, h), score7(online7.models[701][0], "N4", a, b), atol=2e-5
        )
    online7.rank = fast_rank
    np.savez(MODEL / "N4-fast.npz", **w)
    jobs = [
        (sp, i)
        for sp, n in [("ID", 500), ("hard", 300), ("confirm", 120)]
        for i in range(n)
    ]
    save("fast", [r for a in batch("fast", jobs, job) for r in a])
