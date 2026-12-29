"""Cheap sequential half-space projection and policy over online actions."""

from online import *

choices = ["zero", "norm", "row", "qp", "left", "right", "greedy"]


def sequential(scene, lift, a, s):
    t = scene[2]
    G, b, r, scale = linear(
        a, lift, t, np.linalg.norm(partition(scene[0])[0], axis=1).max(), s
    )
    x = np.zeros_like(r)
    den = (G * G).sum(1) + 0.0001
    order = np.argsort(-b)
    for _ in range(2):
        for j in order:
            v = b[j] - G[j] @ x
            if v > 0:
                x = (x + v / den[j] * G[j]).clip(-r, r)
    return (x / scale).reshape(-1, 3)


def runaction(scene, key, net=None, deadline=3000):
    tic = clock()
    s = Counter()
    c, a = initial(scene, s)
    t = scene[2]
    n = len(t)
    l = Lift(t, windows(a, t, 1))
    active = set(l.ids)
    if key.startswith("Policy"):
        start = clock()
        f = encode(scene, c, a, l, context(scene, c, a), False)
        s["features5_ms"] += 1000 * (clock() - start)
        start = clock()
        with torch.no_grad():
            v = net(tensor(f)).reshape(-1, 2)
        score = v[:, 1].expm1() + 18 * (1 - v[:, 0].sigmoid())
        k = choices[int(score.argmin())]
        s["network_ms"] += 1000 * (clock() - start)
    else:
        k = "greedy"
    x = sequential(scene, l, a, s) if k == "greedy" else None
    m, z, dx, tr = project(scene, c, a, l, s, k, x)
    recover = (
        key.endswith("Plus") and reason(m) != "ok" and (clock() - tic) * 1000 < deadline
    )
    if recover:
        start = clock()
        active.update(range(1, n))
        m2, z2, _, tr2 = project(scene, c, a, Lift(t, [[0, n]]), s, "norm")
        tr += tr2
        if reason(m2) == "ok" or m2["lower"] > m["lower"]:
            m, z = m2, z2
        s["repair_ms"] += 1000 * (clock() - start)
    r = metrics(m, s, tic)
    if r["ms"] > deadline:
        r.update(success=0, reason="timeout")
    r.update(
        action=k,
        active=3 * len(active),
        repair=int(recover),
        global_used=int(len(active) == n - 1),
    )
    return r, z, tr


def label(job):
    id, split, i = job
    scene, meta = make5(split, i)
    rows = []
    for j in range(2):
        for k in np.random.default_rng(meta["seed"] + j).permutation(choices):
            if k == "greedy":
                r = runaction(scene, k)[0]
            else:
                from oracle import trial

                r = trial(scene, "W1_" + k)[0]
            rows.append(dict(r, action=str(k), id=id, rep=j))
    return id, rows


def net5():
    return mlp(25, 2 * len(choices), 48)


def action_model():
    m = net5()
    m.load_state_dict(torch.load(M5 / "policy.pt", weights_only=True))
    return m.eval()


def trainaction():
    data = []
    for split, n in [("train", 640), ("val", 96)]:
        rows = batch("action_" + split, dataset(split, n), label)
        save5("action_" + split, [r for a in rows for r in a])
        X = []
        Y = []
        for i, rs in enumerate(rows):
            d = sample(O / split / f"{split}_{i}.json")
            X.append(d["X"][1])
            Y.append(
                [
                    np.mean(
                        [
                            [r["success"], np.log1p(r["ms"])]
                            for r in rs
                            if r["action"] == k
                        ],
                        0,
                    )
                    for k in choices
                ]
            )
        data.append((tensor(np.array(X)), tensor(np.array(Y))))
    torch.manual_seed(774)
    model = net5()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)

    def loss(x, y):
        z = model(x).reshape(y.shape)
        return F.binary_cross_entropy_with_logits(
            z[:, :, 0], y[:, :, 0]
        ) + F.smooth_l1_loss(z[:, :, 1], y[:, :, 1])

    best = np.inf
    for i in range(100):
        for ix in torch.randperm(len(data[0][0])).split(48):
            opt.zero_grad()
            v = loss(*(x[ix] for x in data[0]))
            v.backward()
            opt.step()
        with torch.no_grad():
            score = loss(*data[1]).item()
        if score < best:
            best = score
            torch.save(model.state_dict(), M5 / "policy.pt")
    np.savez(
        M5 / "policy.npz",
        **{k: v.numpy() for k, v in action_model().state_dict().items()},
    )
    print("policy", best)


if __name__ == "__main__":
    trainaction()
