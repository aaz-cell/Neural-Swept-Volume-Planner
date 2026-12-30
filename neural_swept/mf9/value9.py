from oracle9 import *
from scipy.stats import rankdata


def data(tag):
    f = np.load(O / (tag + ".npz"))
    return f["X"], f["Y"]


def targets(Y):
    return (Y[:, :, 0, None] * (Y[:, :, 1, None] <= np.array([1, 2, 4, 8]))).astype(
        float
    )


def rule9(p, mode, threshold=(0.02, 0.01, -0.3)):
    a, b, c = threshold
    if mode == "R2":
        return 3 if p["rel"] < a else 0
    if mode == "R3":
        return 5 if p["valid"] and p["rho"] < 0.2 else 0
    if mode == "R4":
        return 2 if p["deficit"] > b else 0
    if mode == "R5":
        return 1 if p["added"] else 3 if p["cos"] < c else 0
    if p["deficit"] > b:
        return 2
    if p["added"] and p["rel"] > a:
        return 1
    if p["rel"] < a and (p["cos"] < c or p["mean2"] < 0):
        return 3
    if p["valid"] and p["rho"] < -0.3:
        return 5
    return 0


def stump(X, Y, depth):
    base = Y.mean(0)
    if depth == 0 or len(X) < 36:
        return base
    best = 0
    cut = None
    for k in range(23):
        for v in np.unique(np.quantile(X[:, k], [0.15, 0.35, 0.5, 0.7, 0.9])):
            ix = X[:, k] <= v
            n = ix.sum()
            if min(n, len(ix) - n) < 12:
                continue
            gain = (
                np.sum((Y[ix].sum(0) - n * base) ** 2) * len(ix) / (n * (len(ix) - n))
            )
            if gain > best:
                best = gain
                cut = k, v, ix
    if cut is None:
        return base
    k, v, ix = cut
    return k, v, stump(X[ix], Y[ix], depth - 1), stump(X[~ix], Y[~ix], depth - 1)


def tree(model, x):
    while isinstance(model, tuple):
        k, v, left, right = model
        model = left if x[k] <= v else right
    return model


def tune():
    x, y = data("train9")
    v, z = data("val9")
    rows = table("val9")[::6]
    ps = [
        {
            k: float(r[k])
            for k in ["rel", "deficit", "cos", "added", "rho", "valid", "mean2"]
        }
        for r in rows
    ]
    best = (-1, None)
    results = []
    for params in it.product(
        [-0.5, -0.1, 0, 0.05, 0.2], [0.001, 0.03, 0.1, 1], [-1, -0.5, 0, 0.5]
    ):
        act = [rule9(p, "R7", params) for p in ps]
        score = targets(z)[np.arange(len(z)), act, 2].sum()
        results.append(dict(params=str(params), hits=score))
        if score > best[0]:
            best = score, params
    write("tuning", results)
    Y = targets(y)[:, :, 2]
    models = [Y.mean(0)]
    pred = Y * 0 + models[0]
    for _ in range(12):
        h = stump(x, Y - pred, 2)
        pred += 0.25 * np.stack([tree(h, r) for r in x])
        models.append(h)
    (M / "rules.pkl").write_bytes(pickle.dumps((best[1], stump(x, Y, 4), models)))
    print("rule", best)


@lru_cache(None)
def rules():
    return pickle.loads((M / "rules.pkl").read_bytes())


def fit(seed, aug=False):
    torch.manual_seed(seed)
    X, Y = data("train9")
    if aug:
        x, y = data("aug")
        X = np.vstack([X, x])
        Y = np.vstack([Y, y])
    mu = X.mean(0)
    sd = X.std(0).clip(0.001)
    x = torch.Tensor(((X - mu) / sd).clip(-5, 5))
    y = torch.Tensor(Y)
    hit = torch.Tensor(targets(Y))
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 48),
        nn.SiLU(),
        nn.Linear(48, 6 * 10),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    logs = []
    for epoch in range(35):
        losses = []
        for b in torch.randperm(len(x)).split(96):
            pred = net(x[b]).view(-1, 6, 10)
            logits = pred[:, :, :4].clone()
            logits = torch.cat(
                [
                    logits[:, :, :1],
                    logits[:, :, :1] + functional.softplus(logits[:, :, 1:]).cumsum(2),
                ],
                2,
            )
            h = hit[b]
            t = y[b]
            weight = 1 + 3 * (h.max(1).values - h.min(1).values)
            loss = (
                functional.binary_cross_entropy_with_logits(logits, h, reduction="none")
                * weight[:, None]
            ).mean()
            diff = logits[:, :, None] - logits[:, None, :]
            loss += (
                0.6
                * (functional.softplus(-diff) * (h[:, :, None] > h[:, None, :])).mean()
            )
            loss += 0.2 * functional.smooth_l1_loss(
                pred[:, :, 4:7], torch.log1p(t[:, :, [2, 3, 4]])
            )
            loss += (
                0.3 * ((pred[:, :, 7] - t[:, :, 1] / 8).square() * t[:, :, 0]).mean()
            )
            loss += 0.2 * (pred[:, :, 8] - (h[:, :, 2] - h[:, 0:1, 2])).square().mean()
            loss += 0.2 * functional.binary_cross_entropy_with_logits(
                pred[:, :, 9],
                h[:, :, 2] * (t[:, :, 2] <= x.new_tensor(X[b, -2])[:, None]),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        logs.append(dict(seed=seed, epoch=epoch, aug=int(aug), loss=np.mean(losses)))
    np.savez(M / f"{seed}_{int(aug)}.npz", mu=mu, sd=sd, **weights(net))
    return logs


@lru_cache(None)
def params(seed, aug=0):
    return dict(np.load(M / f"{seed}_{aug}.npz"))


def predict(x, seed, aug=0):
    w = params(seed, aug)
    a = ((x - w["mu"]) / w["sd"]).clip(-5, 5).astype("f")
    for k in ["0", "2", "4"]:
        a = w[k + ".weight"] @ a + w[k + ".bias"]
        if k != "4":
            a = a / (1 + np.exp(-a.clip(-60, 60)))
    a = a.reshape(6, 10)
    a[:, 1:4] = a[:, :1] + np.logaddexp(0, a[:, 1:4]).cumsum(1)
    a[:, :4] = 1 / (1 + np.exp(-a[:, :4].clip(-60, 60)))
    return a


def calibration():
    X, Y = data("hold9")
    rows = []
    for seed in seeds:
        p = np.stack([predict(x, seed) for x in X])
        for h, k in enumerate([1, 2, 4, 8]):
            y = targets(Y)[:, :, h].ravel()
            s = p[:, :, h].ravel()
            auc = (rankdata(s)[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (
                y.sum() * (len(y) - y.sum())
            )
            for j in range(10):
                ix = np.minimum((10 * s).astype(int), 9) == j
                if ix.any():
                    rows.append(
                        dict(
                            seed=seed,
                            k=k,
                            bin=j,
                            n=ix.sum(),
                            obs=y[ix].mean(),
                            prob=s[ix].mean(),
                            brier=np.mean((s - y) ** 2),
                            auc=auc,
                        )
                    )
    write("calibration", rows)


if __name__ == "__main__":
    aug = len(sys.argv) > 1
    if not aug:
        tune()
    write("fit_aug" if aug else "fit", [r for seed in seeds for r in fit(seed, aug)])
    calibration()
