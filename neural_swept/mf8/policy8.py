from base8 import *

center = np.array([0.5, 0.5, 0.5, 0.5, 0, 0.5, 0.5, 1, 0.2])


def frame(st, l):
    ids = l.ids
    v = st.c[ids, 1, :2]
    yaw = np.where(
        np.linalg.norm(v, axis=1) < 0.01, st.c[ids, 0, 2], np.arctan2(v[:, 1], v[:, 0])
    )
    R = np.tile(np.eye(3), (len(ids), 1, 1))
    R[:, :2, :2] = rot(yaw)
    return R


def system(st, a, width=3, basis_type="gauss"):
    t = st.sc[2]
    l = st.l if width == 1 else Lift(t, windows(st.a, t, width))
    G, b, r, scale = linear(st.a, l, t, st.R, Counter())
    R = frame(st, l)
    g = np.einsum("mki,kij->mkj", G.reshape(len(b), -1, 3), R).reshape(G.shape)
    H = np.zeros((len(r), len(r)))
    u = np.zeros(len(r))
    time = np.r_[0, t.cumsum()]
    for h, (lo, hi, sl, _) in enumerate(l.blocks):
        x = np.clip(a if a.ndim == 1 else a[h], 0, 1)
        k = np.arange(sl.start * 3, sl.stop * 3)
        r[k] *= 0.25 + 0.75 * x[7]
        D = np.diff(np.eye(len(k) // 3), axis=0)
        H[np.ix_(k, k)] = np.diag(
            np.tile(10 ** (2 * x[:3] - 1) + 1e-5, len(k) // 3)
        ) + 4 * x[8] * np.kron(D.T @ D, np.eye(3))
        f = (time[l.ids[sl]] - time[lo]) / (time[hi] - time[lo])
        q = (f - x[5]) / (0.08 + 0.42 * x[6])
        phi = (
            np.exp(-q * q / 2)
            if basis_type == "gauss"
            else np.maximum(0, 1 - (q / 2) ** 2) ** 3
        )
        u[k] = (
            (
                phi[:, None]
                * np.array([np.cos(2 * np.pi * x[3]), np.sin(2 * np.pi * x[3]), 0])
            ).ravel()
            * x[4]
            * min(st.R * 0.35, 0.16)
        )
    return l, g, b, r, scale, R, H, u


def obj(z, g, b, H, u):
    e = (b - g @ z).clip(0)
    h = H @ (z - u)
    return 0.5 * (z - u) @ h + 100 * (e @ e), h - 200 * g.T @ e


def qp(g, b, r, H, u):
    return minimize(
        obj,
        u.clip(-r, r),
        args=(g, b, H, u),
        jac=True,
        method="L-BFGS-B",
        bounds=np.c_[-r, r],
        options={"maxiter": 24, "ftol": 1e-10},
    ).x


def project(g, v, mode):
    if mode == "qr":
        Q, T, _ = qr(g.T, pivoting=True, mode="economic")
        B = Q[:, abs(np.diag(T)) > 1e-9]
        return v - B @ (B.T @ v)
    if mode in ("implicit", "damped"):
        A = g @ g.T
        return v - g.T @ (
            np.linalg.pinv(A, hermitian=True, rcond=1e-11) @ (g @ v)
            if mode == "implicit"
            else np.linalg.solve(A + 0.01 * np.eye(len(A)), g @ v)
        )
    _, s, V = np.linalg.svd(g, full_matrices=False)
    B = V[s > 1e-9]
    return v - B.T @ (B @ v)


def step(st, a, s, mode="P9", width=3):
    tic = now()
    if mode == "P3":
        a = np.r_[a[0], a[0], a[2], 0.5, 0, 0.5, 0.5, a[7], 0]
    if mode == "P5":
        a = np.r_[a[0], a[0], a[2], a[3:5], 0.5, 0.5, a[7], 0]
    l, g, b, r, scale, R, H, u = system(
        st, a, width, "poly" if mode == "poly" else "gauss"
    )
    z = qp(g, b, r, H, u)
    if mode == "minnorm":
        z = np.linalg.lstsq(g, b, rcond=1e-6)[0]
    if mode == "principal":
        v = np.linalg.svd(g, full_matrices=False)[2][0]
        z = v * (z @ v)
    if mode in ("svd", "implicit", "qr", "damped", "smooth"):
        ids = l.ids
        k = np.vstack([st.c[:, 0], st.sc[1][-1]])
        smooth = (k[ids - 1] + k[ids + 1]) * 0.5 - k[ids]
        v = np.einsum("kji,kj->ki", R, smooth).ravel() * scale - z
        if mode != "smooth":
            # Include retained near-safe witnesses. They guide but never certify motion.
            near = st.a[st.a[:, 8] >= 0.09]
            if len(near):
                J = np.einsum(
                    "mki,kij->mkj", (l.grad(near) / scale).reshape(len(near), -1, 3), R
                ).reshape(len(near), -1)
                v += 5 * J.T @ (0.15 - near[:, 8] - J @ z).clip(0)
        active = g[b > 0.006]
        p = project(active, v, "svd" if mode == "smooth" else mode)
        # Tangent cone at saturated coordinates via a second projection.
        bound = (abs(z) > r - 1e-8) & (z * p > 0)
        if bound.any():
            p = project(
                np.vstack([active, np.eye(len(r))[bound]]),
                v,
                "svd" if mode == "smooth" else mode,
            )
        alpha = min(
            1,
            ((r - np.sign(p) * z) / np.maximum(abs(p), 1e-14))[abs(p) > 1e-10].min(
                initial=1
            ),
        )
        z2 = (z + alpha * p).clip(-r, r)
        s["leak"] = np.linalg.norm(active @ (z2 - z))
        s["shift"] = np.linalg.norm(z2 - z)
        z = z2
    delta = np.einsum("kij,kj->ki", R, z.clip(-r, r).reshape(-1, 3)) / scale.reshape(
        -1, 3
    )
    d = l.add(st.c, delta)
    s["generate"] += elapsed(tic)
    return d, l


def attempt(st, action, s, deadline=np.inf, steps=4, trace=None):
    gate = Gate(st, s, 5)
    if isinstance(action, (int, np.integer)) or not vio(st.a):
        return rollout(
            st,
            [action if isinstance(action, (int, np.integer)) else -1],
            gate,
            s,
            steps,
            deadline,
            trace,
        )
    d, l = step(st, *action[:1], s, *action[1:])
    nxt = advance(st, d, l, s)
    if trace is not None:
        trace.append((st, "continuous", nxt))
    end, w, _ = rollout(nxt, [], gate, s, steps - 1, deadline, trace)
    return end, w, len(danger(nxt.a) - danger(st.a))


def search(job):
    sp, num, K, alg = job
    sc, m, _ = scene7(sp, num)
    st = begin(sc, Counter())
    seed = m["seed"]
    rng = np.random.default_rng(seed)
    seq = qmc.Sobol(9, seed=seed).random_base2(int(np.ceil(np.log2(K))))
    if alg == "random":
        seq = rng.random((K, 9))
    if alg == "latin":
        seq = qmc.LatinHypercube(9, seed=seed).random(K)
    rows = []
    best = center
    cost = np.inf
    for h in range(K):
        a = seq[h]
        if alg in ["local", "cem", "prior"]:
            if alg == "cem" and h and h % 8 == 0:
                elite = np.argsort([r["score"] for r in rows])[:3]
                best = np.mean([seq[x] for x in elite], 0)
            if alg == "prior":
                best = center.copy()
                best[2] = h % 2
                best[3] = 0.25 + 0.5 * (h // 2 % 2)
                best[4] = 0.7
            a = seq[h] = (best + rng.normal(size=9) * (0.3 / (1 + h / 32))).clip(0, 1)
        s = Counter()
        tic = now()
        end, w, new = attempt(st, (a, "P9", 1 if h % 4 == 3 else 3), s)
        ms = elapsed(tic)
        success = int(w == "ok")
        if success:
            assert reason(evaluate5(sc, end.c, Counter())) == "ok"
        score = vio(end.a) + (not success) * 1.0
        if alg == "local" and score < cost:
            best = a
            cost = score
        rows.append(
            dict(
                **m,
                alg=alg,
                h=h,
                ms=ms,
                success=success,
                score=score,
                new=new,
                queries=s["sdf"] + s["extra"] + s["calls"],
                reason=w,
                **dict(zip(["a" + str(j) for j in range(9)], a))
            )
        )
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        jobs = [("train", i, 4, "sobol") for i in range(6)]
    elif mode == "oracle":
        jobs = [
            (sp, int(k), 128, alg)
            for sp in ["hard", "ID"]
            for k in np.where(~mat(sp, "success").any(1))[0][:24]
            for alg in ["sobol", "random", "latin", "cem", "local", "prior"]
        ]
    else:
        jobs = [("train", k, 8, "sobol") for k in range(int(sys.argv[2]))]
    rows = [r for group in runbatch(mode, jobs, search) for r in group]
    write(mode if mode != "smoke" else "pilot", rows)
    print(Counter((r["split"], r["alg"]) for r in rows if r["success"]))
