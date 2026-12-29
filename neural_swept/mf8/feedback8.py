"""Learn restart vs continuation from actual failed rollouts, with the first ranker frozen."""

from online8 import *


def failure(st, z, trace, a, b):
    old = vio(st.a)
    v = vio(z.a)
    residual = [vio(r.a) for _, _, r in trace]
    err = [
        abs(descriptor(p, n.c)[1].min() - n.a[:, 8].min(initial=0.108))
        for p, _, n in trace
        if len(p.a)
    ]
    return np.r_[
        old,
        v,
        v / max(old, 0.001),
        min(residual, default=old),
        max(err, default=0),
        len(danger(z.a) - danger(st.a)),
        len(danger(st.a) - danger(z.a)),
        len(st.l.ids),
        len(z.a),
        len(st.sc[2]),
        np.eye(12)[a],
        np.eye(12)[b],
    ]


def task(job):
    sp, k = job
    sc, m, _ = scene7("train", k) if sp == "train" else scene8(sp, 50000 + k)
    s = Counter()
    start = now()
    st = begin(sc, s)
    a, b = plan(st, "M8", s, 801, 35) if vio(st.a) else [0, 8]
    trace = []
    z, w, _ = attempt(st, a, s, trace=trace)
    if w == "ok":
        base = elapsed(start)
        assert reason(evaluate5(sc, z.c, Counter())) == "ok"
        return dict(**m, failed=0, retry=1, cont=1, retry_ms=base, cont_ms=base)
    x = failure(st, z, trace, a, b)
    base = elapsed(start)
    row = dict(**m, failed=1, **{f"x{i}": v for i, v in enumerate(x)})
    for key in ["retry", "cont"]:
        tic = now()
        src = st if key == "retry" else State(sc, z.c, z.a)
        end, w, _ = attempt(src, b, Counter())
        row[key + "_ms"] = base + elapsed(tic)
        row[key] = int(w == "ok")
        if w == "ok":
            assert reason(evaluate5(sc, end.c, Counter())) == "ok"
    return row


if __name__ == "__main__":
    weights8(801)
    jobs = [("train", k) for k in range(2000)] + list(
        it.product(["ID", "hard", "Combined", "Topology"], range(150))
    )
    rows = runbatch("fb", jobs, task)
    write("fb", rows)
    failed = [r for r in rows if r["failed"]]
    X = torch.Tensor([[r[f"x{h}"] for h in range(34)] for r in failed])
    Y = torch.Tensor([[r["retry"], r["cont"]] for r in failed])
    n = sum(r["split"] == "train" for r in failed)
    mu = X[:n].mean(0)
    sd = X[:n].std(0).clamp(min=0.01)
    X = ((X - mu) / sd).clamp(-6, 6)
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for epoch in range(80):
            loss = functional.binary_cross_entropy_with_logits(net(X[:n]), Y[:n])
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save((mu, sd, net.state_dict()), M / f"feedback{seed}.pt")
        pred = net(X).argmax(1).tolist()
        for v, r in zip(pred, failed):
            if r["split"] == "train":
                continue
            results.append(
                dict(
                    seed=seed,
                    split=r["split"],
                    id=r["id"],
                    choice=v,
                    hit=r["cont" if v else "retry"],
                    retry=r["retry"],
                    cont=r["cont"],
                )
            )
    write("feedback", results)
