from branch7 import *
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def samples(tag):
    return [pickle.loads(p.read_bytes()) for p in sorted((OUT / tag).glob("*.pkl"))]


def pack(data):
    x = [torch.Tensor(a["X"]) for a in data]
    mask = nn.utils.rnn.pad_sequence([torch.ones(len(z)) for z in x], batch_first=True)
    aux = torch.Tensor(np.stack([a["aux"] for a in data]))
    target = torch.Tensor(
        [
            [
                [
                    r["success"],
                    np.log1p(r["ms"]),
                    r["violation"] * 10,
                    r["new"],
                    np.log1p(r["jerk"]),
                    r["success"] and r["ms"] <= a["aux"][-1] * 35,
                ]
                for r in a["rows"]
            ]
            for a in data
        ]
    )
    return nn.utils.rnn.pad_sequence(x, batch_first=True), mask, aux, target


def pool(x, mask):
    return torch.cat(
        [
            (x * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True),
            x.masked_fill(~mask.bool().unsqueeze(2), -1e6).amax(1),
        ],
        1,
    )


class Net(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.register_buffer("mu", torch.zeros(40))
        self.register_buffer("sd", torch.ones(40))
        self.node = (
            nn.Sequential(nn.Linear(26, 24), nn.SiLU())
            if k in ["N5", "Aug"]
            else nn.Identity()
        )
        self.enc = nn.Sequential(
            nn.Linear(62 if k in ["N5", "Aug"] else 66, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        # Separate action weights provide a one-hot action interaction at the output.
        self.head = nn.Linear(48, A * 7)

    def forward(self, x, mask, aux):
        h = self.node(((x - self.mu[:26]) / self.sd[:26]).clip(-6, 6))
        context = self.enc(
            torch.cat(
                [pool(h, mask), ((aux - self.mu[26:]) / self.sd[26:]).clip(-6, 6)], 1
            )
        )
        return self.head(context).view(-1, A, 7)


def utility(y):
    return (
        5 * y[:, :, 0]
        + 2 * y[:, :, 5]
        - 0.12 * y[:, :, 1] * y[:, :, 0]
        - y[:, :, 2].clip(0, 3)
        - 0.015 * y[:, :, 4]
        - 0.02 * y[:, :, 3]
    )


def objective(model, b):
    x, m, h, y = b
    v = model(x, m, h)
    target = utility(y)
    score = v[:, :, 6]
    if model.k == "N3":
        return F.cross_entropy(score, target.argmax(1))
    main = F.binary_cross_entropy_with_logits(
        v[:, :, [0, 5]], y[:, :, [0, 5]]
    ) + F.smooth_l1_loss(v[:, :, 1:5], y[:, :, 1:5])
    if model.k == "N6":
        win = target[:, :, None] > target[:, None, :] + 0.05
        return main + (F.softplus(score[:, None, :] - score[:, :, None]) * win).mean()
    if model.k == "N7":
        return main + F.cross_entropy(score, (target * 2).softmax(1))
    return main + 0.35 * F.smooth_l1_loss(score, target)


def fit(k, seed, train, val, epochs):
    torch.manual_seed(seed)
    model = Net(k)
    x, m, h, _ = train
    for data, j in [(x[m.bool()], 0), (h, 26)]:
        model.mu[j : j + data.shape[1]] = data.mean(0)
        model.sd[j : j + data.shape[1]] = data.std(0).clamp_min(0.02)
    if k == "Aug":
        model.load_state_dict(torch.load(MODEL / f"N5-{seed}.pt", weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025 if k != "Aug" else 0.001)
    best = np.inf
    hist = []
    dest = MODEL / f"{k}-{seed}.pt"
    for epoch in range(epochs):
        for ix in torch.randperm(len(x)).split(96):
            opt.zero_grad()
            loss = objective(model, [a[ix] for a in train])
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = float(objective(model, val))
        hist.append(v)
        if v < best:
            best = v
            torch.save(model.state_dict(), dest)
    print(k, seed, best, flush=True)
    dest.with_suffix(".json").write_text(json.dumps(hist))


def treefit(train):
    x, m, h, y = train
    features = torch.cat([pool(x, m), h], 1).numpy()
    u = utility(y).numpy()

    def split(ids, depth):
        if depth == 0 or len(ids) < 32:
            return u[ids].mean(0)
        best = 0
        rule = None
        vals = u[ids]
        vals = vals - vals.mean(1, keepdims=True)
        for j, col in enumerate(features[ids].T):
            for thr in np.percentile(col, [25, 50, 75]):
                left = col <= thr
                w = left.mean()
                if w <= 0.1 or w >= 0.9:
                    continue
                gain = (
                    w
                    * (1 - w)
                    * np.sum((vals[left].mean(0) - vals[~left].mean(0)) ** 2)
                )
                if gain > best:
                    best = gain
                    rule = j, thr, left
        if rule is None:
            return u[ids].mean(0)
        j, t, l = rule
        return j, t, split(ids[l], depth - 1), split(ids[~l], depth - 1)

    (MODEL / "tree.pkl").write_bytes(pickle.dumps(split(np.arange(len(x)), 6)))


def load(seed=701, keys=("N3", "N4", "N5", "N6", "N7", "Aug")):
    nets = {}
    for k in keys:
        net = Net(k)
        net.load_state_dict(torch.load(MODEL / f"{k}-{seed}.pt", weights_only=True))
        nets[k] = net.eval()
    nets["tree"] = pickle.loads((MODEL / "tree.pkl").read_bytes())
    return nets


@torch.no_grad()
def score7(nets, key, X, h):
    if key == "N2":
        a = np.r_[X.mean(0), X.max(0), h]
        n = nets["tree"]
        while isinstance(n, tuple):
            n = n[2 if a[n[0]] <= n[1] else 3]
        return n
    v = nets[key](
        torch.Tensor(X[None]), torch.ones((1, len(X))), torch.Tensor(h[None])
    )[0]
    if key in ["N3", "N6", "N7"]:
        return v[:, 6].numpy()
    return (v[:, 6] + v[:, 0].sigmoid() + v[:, 5].sigmoid() - 0.08 * v[:, 1]).numpy()


if __name__ == "__main__":
    mode = sys.argv[1]
    data = samples("train")
    val = pack(samples("val"))
    if mode == "Aug":
        data += samples("feedback")
    train = pack(data)
    if mode == "base":
        treefit(train)
    for seed in [701, 702, 703]:
        for k in (["Aug"] if mode == "Aug" else ["N5", "N4", "N3", "N6", "N7"]):
            fit(k, seed, train, val, int(sys.argv[2]))
