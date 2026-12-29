from features import *
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def mlp(a, b, h=64):
    return nn.Sequential(
        nn.Linear(a, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, b)
    )


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(25, 6, 96)

    def forward(self, x):
        return self.net(x)


def stack(gs, mode):
    # Flatten ragged bipartite graphs without padding. Keep temporal edges within each block.
    us = []
    vs = []
    edges = []
    I = []
    J = []
    groups = []
    prev = []
    n = m = 0
    for i, g in enumerate(gs):
        h = len(g["u"])
        us.append(g["u"])
        vs.append(g["v"])
        e = g["e"]
        mask = np.ones(e.shape[:2], bool)
        if mode == "cut":
            mask = e[:, :, 3] > 0.02
        if mode == "near":
            mask = np.abs(e[:, :, 4]) < 0.5
        ii, jj = np.where(mask)
        I.extend(ii + m)
        J.extend(jj + n)
        edges.append(e[ii, jj])
        groups.extend([i] * h)
        prev.extend(
            np.where(
                np.diff(g["ids"], prepend=-100) == 1, np.arange(h) - 1, np.arange(h)
            )
            + n
        )
        n += h
        m += len(g["v"])
    u, v, e = map(lambda x: tensor(np.concatenate(x)), (us, vs, edges))
    if mode == "blind":
        e[:, :4] = 0
        u[:, 16:24] = 0
        v[:, 9] = 0
    return u, v, e, *[torch.tensor(a, dtype=torch.long) for a in [I, J, groups, prev]]


def pool(z, idx, n):
    return (
        z.new_zeros((n, z.shape[1])).index_add_(0, idx, z)
        / z.new_zeros(n).index_add_(0, idx, z.new_ones(len(idx))).clamp_min(1)[:, None]
    )


class How(nn.Module):
    def __init__(self, k=1, mode="mlp"):
        super().__init__()
        self.k = k
        self.graph = mode != "mlp"
        self.support = mlp(40, 48)
        self.contact = nn.Linear(10, 48)
        self.msg = nn.ModuleList([mlp(101, 48) for _ in range(2)])
        self.update = nn.ModuleList([mlp(144, 48) for _ in range(2)])
        self.out = nn.Linear(48, 3 * k + 1)
        self.score = mlp(48, k + 2)

    def forward(self, u, v, e, I, J, groups, prev):
        h = self.support(u)
        if self.graph:
            a = self.contact(v)
            for msg, upd in zip(self.msg, self.update):
                r = msg(torch.cat([a[I], h[J], e], 1))
                a = a + pool(r, I, len(v))
                h = h + upd(torch.cat([h, pool(r, J, len(h)), h[prev]], 1))
        y = self.out(h)
        return (
            0.16 * torch.tanh(y[:, :-1].reshape(-1, self.k, 3)),
            y[:, -1],
            self.score(pool(h, groups, int(groups[-1]) + 1)),
        )


def objective(model, key, gs):
    if key == "rank":
        y = tensor(np.stack([g["Y"] for g in gs]))
        z = model(tensor(np.stack([g["X"] for g in gs])))
        cost = y[:, :, 1] + 3 * (1 - y[:, :, 0]) + 0.03 * y[:, :, 2]
        return (
            F.binary_cross_entropy_with_logits(z[:, :, [0, 4]], y[:, :, [0, 4]])
            + F.smooth_l1_loss(z[:, :, 1:4], y[:, :, 1:4])
            + F.cross_entropy(z[:, :, 5], (-cost * 3).softmax(1))
        )
    x, p, v = model(*stack(gs, key))
    loss = F.binary_cross_entropy_with_logits(
        v[:, 0], tensor([g["Y"][1, 0] for g in gs])
    ) + 0.1 * F.smooth_l1_loss(v[:, 1], tensor([g["Y"][1, 1] for g in gs]))
    n = 0
    for j, g in enumerate(gs):
        h = len(g["u"])
        z = x[n : n + h]
        u = p[n : n + h]
        n += h
        if not g["labels"]:
            continue
        y = tensor(np.stack(g["labels"]))
        err = ((z.permute(1, 0, 2)[:, None] - y[None]) * 10).abs().mean((2, 3))
        # A feasible teacher can supervise several hypotheses but never a failed repair.
        val = err.amin(0).mean() + 0.2 * err.amin(1).mean()
        val += 0.1 * F.binary_cross_entropy_with_logits(
            u, (y.norm(dim=2).amax(0) > 0.012).float()
        )
        val += 0.1 * F.cross_entropy(v[j, 2:], (-err.detach().amin(1) * 10).softmax(0))
        if key != "imit" and len(g["b"]):
            G = tensor(g["e"][:, :, :3]).flatten(1)
            b = tensor(g["b"])[:, None]
            residual = (b - G @ z.permute(1, 0, 2).flatten(1).T).relu()
            val += (
                3 * residual.mean()
                + 5
                * (residual.square().mean(0) - 0.8 * b.relu().square().mean())
                .relu()
                .mean()
                + 0.03 * z.square().mean()
            )
            if h > 2:
                val += 0.03 * torch.diff(z, n=2, dim=0).abs().mean()
        loss = loss + val / len(gs)
    return loss


def create(key):
    return (
        Rank()
        if key == "rank"
        else How(
            {"two": 2, "three": 3}.get(key, 1),
            key if key in ("graph", "blind", "cut", "near") else "mlp",
        )
    )


def fit(key, N, tr, va):
    torch.manual_seed(511)
    model = create(key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    path = M5 / (key + ".ckpt")
    best = 1e12
    history = []
    if path.exists():
        state = torch.load(path, weights_only=True)
        model.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history = state["curve"]
        best = state["best"]
    for e in range(len(history), N):
        ids = np.random.default_rng(661 + e).permutation(len(tr))
        for batchids in np.array_split(ids, max(1, len(ids) // 24)):
            opt.zero_grad()
            loss = objective(model, key, [tr[i] for i in batchids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
        with torch.no_grad():
            score = objective(model, key, va).item()
        history.append(score)
        if score < best:
            best = score
            torch.save(model.state_dict(), M5 / (key + ".pt"))
        torch.save(
            dict(
                net=model.state_dict(), opt=opt.state_dict(), curve=history, best=best
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)
    model.load_state_dict(torch.load(M5 / (key + ".pt"), weights_only=True))
    np.savez(
        M5 / (key + ".npz"), **{k: v.numpy() for k, v in model.state_dict().items()}
    )
    print(key, len(history), best, flush=True)


def load5(key):
    net = create(key)
    net.load_state_dict(torch.load(M5 / (key + ".pt"), weights_only=True))
    return net.eval()


def boost(tr):
    # Logistic gradient boosting with quantile stumps, no optional sklearn dependency.
    x = np.vstack([g["X"] for g in tr])
    y = np.concatenate([g["Y"][:, 0] for g in tr])
    f = np.zeros(len(y))
    tests = []
    for j, col in enumerate(x.T):
        tests.extend(
            (j, v)
            for v in np.unique(np.quantile(col, np.arange(1, 9) / 9))
            if col.min() < v < col.max()
        )
    A = np.array([x[:, j] > v for j, v in tests], float)
    right = A.sum(1)
    left = len(y) - right
    tree = []
    for _ in range(80):
        err = y - 1 / (1 + np.exp(-f))
        b = A @ err
        a = err.sum() - b
        k = np.argmax(a * a / left + b * b / right)
        l, r = a[k] / left[k], b[k] / right[k]
        tree.append([*tests[k], l, r])
        f += np.where(A[k], r, l)
    np.save(M5 / "tree.npy", tree)


if __name__ == "__main__":
    tr, va, ca = map(samples, ["train", "val", "cal"])
    boost(tr)
    for key in sys.argv[2:]:
        fit(key, int(sys.argv[1]), tr, va)
    if "rank" in sys.argv:
        with torch.no_grad():
            logits = load5("rank")(tensor(np.stack([g["X"] for g in ca])))[:, :, 0]
            y = tensor(np.stack([g["Y"][:, 0] for g in ca]))
            T = min(
                np.arange(0.5, 4, 0.1),
                key=lambda t: F.binary_cross_entropy_with_logits(logits / t, y).item(),
            )
            (M5 / "temperature.txt").write_text(str(T))
