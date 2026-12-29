from feedback8 import *


def closed(sc, seed):
    tic = now()
    s = Counter()
    st = begin(sc, s)
    a, b = plan(st, "M8", s, seed, 35) if vio(st.a) else [0, 8]
    trace = []
    z, w, _ = attempt(st, a, s, tic + 0.035, trace=trace)
    first = w == "ok"
    choice = -1
    if not first and now() < tic + 0.035:
        x = failure(st, z, trace, a, b)
        mu, sd, W, c, V, d = policy[seed]
        h = W @ ((x - mu) / sd).clip(-6, 6) + c
        choice = int(np.argmax(V @ (h / (1 + np.exp(-h.clip(-50, 50)))) + d))
        src = State(sc, z.c, z.a) if choice else st
        z, w, _ = attempt(src, b, s, tic + 0.035)
    ms = elapsed(tic)
    result = dict(
        success=int(w == "ok" and ms <= 35),
        first=int(first),
        choice=choice,
        method="F4",
        ms=ms,
        queries=s["calls"] + s["extra"] + s["sdf"],
    )
    audit(sc, result, z.c)
    return result


def job(args):
    sp, k = args
    sc, m, _ = scene8(sp, 60000 + k)
    methods = list(it.product(seeds, ["M9", "F4"]))
    methods += [(801, "B7"), (801, "Geo"), (801, "F2"), (801, "M8")]
    np.random.default_rng(k).shuffle(methods)
    rows = []
    for seed, key in methods:
        r = closed(sc, seed) if key == "F4" else solve8(sc, key, seed, 35)[0]
        rows.append(dict(**m, net_seed=seed, **r))
    return rows


if __name__ == "__main__":
    policy = {}
    for seed in seeds:
        weights8(seed)
        mu, sd, w = torch.load(M / f"feedback{seed}.pt", weights_only=True)
        policy[seed] = [x.numpy() for x in (mu, sd, *w.values())]
    jobs = list(it.product(["hard", "ID", "Topology", "Combined"], range(200)))
    write("learned", [r for v in runbatch("learned", jobs, job) for r in v])
