from value7 import *


def dataset(split):
    xs = []
    ys = []
    ids = []
    for a in samples(split):
        for j, (r, v) in enumerate(zip(a["rows"], a["records"])):
            if v is None or r["alias"] != j:
                continue
            desc, truth, change = v
            xs.append(np.c_[a["X"], desc])
            ys.append(
                np.c_[
                    truth - desc[:, 3:4],
                    np.full(len(desc), r["new"] > 0),
                    np.full(len(desc), change),
                ]
            )
            ids.append((r["seed"], j, len(desc)))
    return torch.Tensor(np.concatenate(xs)), torch.Tensor(np.concatenate(ys)), ids


class Resid(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(31, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 5)
        )
        self.register_buffer("mu", torch.zeros(31))
        self.register_buffer("sd", torch.ones(31))

    def forward(self, x):
        return self.f(((x - self.mu) / self.sd).clip(-5, 5))


def objective(v, y):
    return F.smooth_l1_loss(
        v[:, [0, 1, 2, 4]], 10 * y[:, [0, 1, 2, 4]]
    ) + F.binary_cross_entropy_with_logits(
        v[:, 3], y[:, 3], pos_weight=torch.tensor(5.0)
    )


def train():
    x, y, _ = dataset("train")
    a, b, _ = dataset("val")
    for seed in [701, 702, 703]:
        torch.manual_seed(seed)
        net = Resid()
        net.mu.copy_(x.mean(0))
        net.sd.copy_(x.std(0).clip(0.01))
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        best = np.inf
        for epoch in range(12):
            for ids in torch.randperm(len(x)).split(4096):
                loss = objective(net(x[ids]), y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                score = float(objective(net(a), b))
            if score < best:
                best = score
                torch.save(net.state_dict(), MODEL / f"R-{seed}.pt")
        print("residual", seed, len(x), best)


def getR(seed=701):
    net = Resid()
    net.load_state_dict(torch.load(MODEL / f"R-{seed}.pt", weights_only=True))
    return net.eval()


@torch.no_grad()
def evaluate(split):
    x, y, ids = dataset(split)
    rows = []
    for seed in [701, 702, 703]:
        pred = getR(seed)(x)
        t = y.numpy()
        v = pred.numpy()
        start = 0
        for i, k, n in ids:
            sl = slice(start, start + n)
            start += n
            r = dict(
                seed=seed,
                scene=i,
                action=k,
                n=n,
                added=int(t[sl, 3].max()),
                risk=float(v[sl, 3].max() > 0),
                change=t[sl, 4].mean(),
                pred_change=v[sl, 4].mean() / 10,
            )
            for j, method in enumerate(["fixed", "segment", "obstacle"]):
                for label, w in [
                    ("linear", 0),
                    ("second", (x[sl, 30] - x[sl, 29]).numpy()),
                    ("trial", t[sl, 0]),
                    ("mlp", v[sl, j] * 0.1),
                ]:
                    e = w - t[sl, j]
                    r[method + "_" + label] = abs(e).mean()
                    r[method + "_" + label + "_max"] = abs(e).max()
                    r[method + "_" + label + "_over"] = e.max()
            rows.append(r)
    save("residual_" + split, rows)


if __name__ == "__main__":
    train()
    for sp in ["ID", "hard"]:
        evaluate(sp)
