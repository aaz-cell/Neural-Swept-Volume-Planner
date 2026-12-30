from learn10 import *


@lru_cache(None)
def model(name, seed):
    return dict(np.load(ROOT / f"{name}-{seed}.npz"))


def warm():
    for name in configs:
        model(name, 1001)


def forecast(st, name, seed, s, mask=""):
    kind, k, _ = configs[name]
    start = now()
    x, h, w, fr, cost = pack(st, kind == 2, mask == "world")
    if mask == "noGeo":
        h[:, 7:10] = 0
    if mask == "noJac":
        x[:, 10:12] = 0
        h[:, 10:14] = 0
        w[:] = 1 / len(x)
        x[:, 14:] = 0
    s["conflict_ms"] += cost
    s["features"] += elapsed(start) - cost
    start = now()
    net = model(name, seed)

    def dense(x, p, act=True):
        y = x @ net[p + ".weight"].T + net[p + ".bias"]
        return y / (1 + np.exp(-y.clip(-50, 50))) if act else y

    z = np.c_[h, w @ (dense(x, "event.0") if kind else x)]
    z = dense(dense(dense(z, "out.0"), "out.2"), "out.4", False).reshape(len(h), k, 4)
    d = np.tanh(z[:, :, :3].astype(float)) * st.lin[2][::3, None, None]
    # Rotation-invariant translation ball inside the world box.
    d[:, :, :2] /= np.maximum(
        1, np.linalg.norm(d[:, :, :2], axis=2) / st.lin[2][::3, None]
    )[:, :, None]
    d[:, :, :2] = d[:, :, :2] @ fr.T
    if mask == "xy":
        d[:, :, 2] = 0
    if mask == "yaw":
        d[:, :, :2] = 0
    score = z[:, :, 3].mean(0)
    s["inference"] += elapsed(start)
    return d[:, np.argsort(-score), :].transpose(1, 0, 2).reshape(k, -1)


def prior(st, method, seed, s):
    g, b, r, scale = st.lin
    if method == "C0":
        return np.zeros_like(r)
    if method in ["C1", "C2"]:
        a = 0 if method == "C1" else pick(st, 7, s, 801)[0]
        d, l = st.move(a, s)
        return ((d - st.c)[st.l.ids, 0].ravel() * scale).clip(-r, r)
    key = method if method in configs else "C5"
    v = forecast(st, key, seed, s, method)
    if len(v) > 1:
        s["diversity"] = np.linalg.norm(v[1] - v[0])
    return v[0]


def repair(sc, method, cap=35, k=8, limit=np.inf, seed=1001, trace=None):
    if method.startswith("B"):
        return baseline(sc, int(method[1]), cap, limit, k)
    start = now()
    s = Counter()
    st = begin(sc, s)
    gate = Gate(st, s, 5)
    mode = method if method in ["P1", "P2"] else "P3"
    scale = st.lin[3]
    ids = st.l.ids
    c0 = st.c
    trust = 1.0
    j = 0
    u = None
    while True:
        if elapsed(start) > cap:
            w = "timeout"
            break
        if queries(s) > limit:
            w = "query"
            break
        if not vio(st.a) or j == k:
            w = verify(st, gate, s)
            if w == "ok" or not len(st.a) or j == k:
                break
        if u is None:
            u = prior(st, method, seed, s)
            if not np.isfinite(u).all():
                u = np.zeros_like(scale)
                s["fallback"] = 1
            s["prior_norm"] = np.linalg.norm(u)
        if elapsed(start) > cap:
            w = "timeout"
            break
        t = now()
        delta = (st.c - c0)[ids, 0].ravel() * scale
        ref = u - delta if mode != "P1" or not j else np.zeros_like(u)
        if method == "C0":
            ref = np.zeros_like(u)
        s["model_ms"] += elapsed(t)
        t = now()
        d = joint(st, ref, mode, j, trust)
        s["qp_ms"] += elapsed(t)
        nxt = advance(st, d, st.l, s)
        old = vio(st.a)
        new = vio(nxt.a)
        pred = np.linalg.norm((0.09 - descriptor(st, d)[1]).clip(0))
        if new > 1.1 * old + 1e-5 and pred < old:
            trust = max(0.25, trust * 0.5)
            s["shrink"] += 1
        else:
            trust = min(1.0, trust * 1.4)
        if trace is not None:
            trace.append((st, nxt, u, old, new, pred))
        if j == 0:
            s["gain"] = old - new
        st = nxt
        j += 1
    ms = elapsed(start)
    if ms > cap:
        w = "timeout"
    if queries(s) > limit:
        w = "query"
    row = dict(
        steps=j,
        success=int(w == "ok"),
        reason=w,
        ms=ms,
        over=max(0, ms - cap),
        queries=queries(s),
        **{
            key: s[key]
            for key in "features conflict_ms inference events generate model_ms qp_ms verify prior_norm shrink gain diversity".split()
        },
    )
    audit10(sc, row, st.c)
    return row, st.c if row["success"] else None


if __name__ == "__main__":
    warm()
    for i in range(4):
        sc, _ = sample("dev", i)
        st = begin(sc, Counter())
        if not vio(st.a):
            continue
        for key, (kind, k, target) in configs.items():
            x, h, w, *_ = pack(st, kind == 2)
            net = build(kind, k)
            net.load_state_dict(
                {a: torch.from_numpy(v) for a, v in model(key, 1001).items()}
            )
            with torch.no_grad():
                x = torch.Tensor(x)
                z = (
                    net["out"](
                        torch.cat(
                            [
                                torch.Tensor(h),
                                torch.Tensor(w) @ (net["event"](x) if kind else x),
                            ],
                            1,
                        )
                    )
                    .numpy()
                    .reshape(len(h), k, 4)
                )
            v = forecast(st, key, 1001, Counter())
            assert np.all(abs(v) <= st.lin[2] + 1e-7)
            yaw = np.tanh(z[:, z[:, :, 3].mean(0).argmax(), 2]) * st.lin[2][::3]
            assert np.allclose(yaw, v[0, 2::3], atol=1e-6)
            print(i, key, repair(sc, key)[0]["reason"])
