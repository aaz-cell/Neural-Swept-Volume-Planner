from policy8 import *
import torch.nn.functional as functional
from torch import nn

fixed8 = json.loads((M / "fixed.json").read_text())
legacy = dict(np.load(MODEL / "N4-fast.npz"))
seeds = [801, 802, 803]


def encode(x, h):
    # Invariant norms replace Cartesian component sums and axis-aligned box capacity.
    x = x.copy()
    R = max(0.01, h[0], h[1])
    x[:, [0, 1, 4, 5, 8, 15, 16, 17, 18, 19, 20, 21]] /= R
    x[:, 11] = x[:, 9] * h[4] / R
    x[:, 22:24] = 0
    h = h.copy()
    h[[0, 1, 4, 7]] /= R
    return np.r_[x.mean(0), x.max(0), h[:9]].astype("f")


def features(sp):
    p = O / (sp + ".npz")
    if not p.exists():
        rows = []
        for k in range(len(mat(sp, "success"))):
            f = next((OUT / sp).glob(f"{sp}_{k}_*.pkl"), None)
            if f is not None:
                d = pickle.loads(f.read_bytes())
                x, h = d["X"], d["aux"]
            else:
                st = begin(scene7(sp, k)[0], Counter())
                x, h = features7(st)
            rows.append(encode(x, h))
        np.savez(p, x=rows)
    return np.load(p)["x"]


def train(seed):
    torch.manual_seed(seed)
    X = features("train")
    mu = X.mean(0)
    sd = X.std(0).clip(0.001)
    x = torch.Tensor(((X - mu) / sd).clip(-5, 5))
    y = torch.Tensor(mat("train", "success"))
    t = torch.Tensor(mat("train", "ms"))
    fail = 1 - y[:, i]
    union = y[:, i] + fail * y[:, j]
    budgets = [10, 20, 35, 50, 100]
    target = torch.cat(
        [y, y[:, j], union]
        + [
            y[:, i] * (t[:, i] <= cap) + fail * y[:, j] * (t[:, i] + t[:, j] <= cap)
            for cap in budgets
        ],
        1,
    )
    mask = torch.ones_like(target)
    mask[:, 12:144] = fail * 4
    mask[:, 144:276] *= 2
    # Oversample informative states by loss weighting, retain all-failure states.
    mask *= 1 + 3 * ((y.sum(1) > 0) & (y.sum(1) < 12))[:, None]
    teacher = table("teacher")
    u = torch.Tensor(
        [[float(row["a" + str(h)]) for h in range(9)] for row in teacher]
    ).view(-1, 8, 9)
    ok = torch.Tensor(
        [int(row["success"]) and int(row["h"]) % 4 != 3 for row in teacher]
    ).view(-1, 8)
    logs = []
    out = {}
    for name, dim in [("pair", target.size(1)), ("single", 9), ("multi", 36)]:
        net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, dim),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        idx = torch.arange(len(x)) if name == "pair" else torch.where(ok.sum(1) > 0)[0]
        for epoch in range(32):
            losses = []
            for b in idx[torch.randperm(len(idx))].split(96):
                pred = net(x[b])
                if name == "pair":
                    loss = (
                        functional.binary_cross_entropy_with_logits(
                            pred, target[b], reduction="none"
                        )
                        * mask[b]
                    ).mean()
                else:
                    p = pred.sigmoid().view(len(b), -1, 1, 9)
                    e = (p - u[b, None]).abs()
                    e = torch.cat(
                        (
                            e[..., :3],
                            torch.minimum(e[..., 3:4], 1 - e[..., 3:4]),
                            e[..., 4:],
                        ),
                        -1,
                    )
                    dist = e.square().mean(-1)
                    if name == "single":
                        loss = dist[torch.arange(len(b)), 0, ok[b].argmax(1)].mean()
                    else:
                        loss = (dist.min(1).values * ok[b]).sum() / ok[
                            b
                        ].sum() + 0.5 * (dist + 1 - ok[b, None]).min(2).values.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            logs.append(
                dict(
                    seed=seed, head=name, epoch=epoch, n=len(idx), loss=np.mean(losses)
                )
            )
        out.update({name + k: v.detach().numpy() for k, v in net.state_dict().items()})
    np.savez(M / f"net{seed}.npz", mu=mu, sd=sd, **out)
    return logs


@lru_cache(None)
def weights8(seed):
    return dict(np.load(M / f"net{seed}.npz"))


def infer(w, x, name="pair", cap=35, head=5):
    a = ((x - w["mu"]) / w["sd"]).clip(-5, 5)
    for k in ["0", "2", "4"]:
        key = name + k + "."
        W, B = w[key + "weight"], w[key + "bias"]
        if name == "pair" and k == "4":
            off = 12 + 132 * (head - 1)
            W, B = W[: off + 132], B[: off + 132]
        a = W @ a + B
        if k != "4":
            a = a / (1 + np.exp(-a.clip(-50, 50)))
    return 1 / (1 + np.exp(-a.clip(-50, 50)))


def select(p, method="CP5", cap=35):
    first = p[i]
    union = first + (1 - first) * p[12:144]
    if method == "CP6":
        union = p[144:276]
    if method == "CP7":
        start = 276 + 132 * np.argmin(abs(np.array([10, 20, 35, 50, 100]) - cap))
        union = p[start : start + 132]
    return pairs[np.argmax(union + 0.04 * first)].tolist()


def validate():
    rows = []
    for sp in ["val", "ID", "hard"]:
        y = mat(sp, "success")
        for seed in seeds:
            for h, x in enumerate(features(sp)):
                p = infer(weights8(seed), x, head=7)
                for key in ["CP5", "CP6", "CP7"]:
                    a, b = select(p, key)
                    rows.append(
                        dict(
                            split=sp,
                            seed=seed,
                            id=h,
                            key=key,
                            a=a,
                            b=b,
                            first=y[h, a],
                            second=y[h, b],
                            success=max(y[h, a], y[h, b]),
                            conditional=p[12 + np.flatnonzero((i == a) & (j == b))[0]],
                        )
                    )
            print(
                sp,
                seed,
                [
                    sum(
                        r["success"]
                        for r in rows
                        if r["split"] == sp and r["seed"] == seed and r["key"] == key
                    )
                    for key in ["CP5", "CP6", "CP7"]
                ],
            )
    write("validation", rows)


if __name__ == "__main__":
    write("fit", [r for seed in seeds for r in train(seed)])
    validate()
