"""Small three-seed counterfactual predictors. Training and tuning use synthetic maps only."""

from terminal11 import *
import torch
from torch import nn
from torch.nn import functional as loss

torch.set_num_threads(1)


def matrix(split):
    if split not in ("train", "validation"):
        raise ValueError("no public or final observations")
    rows = read(ROOT / f"labels_{split}.csv")
    core = [r for r in rows if int(r["decision"])]
    x = np.asarray([[float(r[k]) for k in FIELDS] for r in core])
    y = np.asarray([[int(r[k + "_ok"]) for k in CAND] for r in core])
    q = np.asarray([[int(r[k + "_pairs"]) for k in CAND] for r in core])
    print(split, len(rows), len(x), y.sum(0), y.max(1).sum(), flush=True)
    return len(rows), x, y, q


def train(seed, x, y, q, test):
    p, b, c = test
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(len(FIELDS), 48),
        nn.ReLU(),
        nn.Linear(48, 32),
        nn.ReLU(),
        nn.Linear(32, 6),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.006)
    z = torch.Tensor(x)
    target = torch.Tensor(y)
    counts = torch.Tensor(np.log1p(q))
    u = torch.Tensor(p)
    t = torch.Tensor(b)
    pairs = torch.Tensor(np.log1p(c))
    mean = z.mean(0)
    inv = 1.0 / z.std(0).clamp(min=0.02)
    z = (z - mean) * inv
    u = (u - mean) * inv
    check = MODEL / f"sel{seed}.last.pt"
    export = MODEL / f"sel{seed}.npz"
    signature = [sha(ROOT / f"labels_{k}.csv") for k in ("train", "validation")]
    if check.exists():
        state = torch.load(check, map_location="cpu", weights_only=True)
        assert state["signature"] == signature
        opt.load_state_dict(state["opt"])
        net.load_state_dict(state["net"])
        best = state["best"]
        history = state["history"]
        torch.set_rng_state(state["rng"])
    else:
        history = []
        best = 1.0e30

    def score(pred, label, cost):
        return loss.binary_cross_entropy_with_logits(
            pred[:, :3], label
        ) + 0.09 * loss.smooth_l1_loss(pred[:, 3:], cost)

    for epoch in range(len(history), 60):
        for idx in torch.randperm(len(z)).split(64):
            e = score(net(z[idx]), target[idx], counts[idx])
            opt.zero_grad()
            e.backward()
            opt.step()
        with torch.no_grad():
            pred = net(u)
            v = score(pred, t, pairs).item()
            history.append(
                dict(
                    seed=seed,
                    epoch=epoch,
                    train_loss=score(net(z), target, counts).item(),
                    val_loss=v,
                    brier=float(((pred[:, :3].sigmoid() - t) ** 2).mean()),
                    log_mae=float(abs(pred[:, 3:] - pairs).mean()),
                )
            )
            if v < best:
                best = v
                model = dict(
                    epoch=epoch,
                    mean=mean.numpy().astype(float),
                    inv=inv.numpy().astype(float),
                )
                for j in range(3):
                    model[f"w{j}"] = net[2 * j].weight.numpy().T.astype(float)
                    model[f"b{j}"] = net[2 * j].bias.numpy().astype(float)
                assert np.max(np.abs(forward(p, model) - pred.numpy())) < 0.0002
                bfr = io.BytesIO()
                np.savez(bfr, **model)
                atomic(export, bfr.getvalue())
            buf = io.BytesIO()
            torch.save(
                dict(
                    signature=signature,
                    opt=opt.state_dict(),
                    net=net.state_dict(),
                    best=best,
                    history=history,
                    rng=torch.get_rng_state(),
                ),
                buf,
            )
            atomic(check, buf.getvalue())
        write(ROOT / f"fit_{seed}.csv", history)
    return params(seed)


def calibrate(s, idx, y, q, req):
    a = np.arange(len(s))
    ok = y[a, idx]
    calls = q[a, idx]
    order = np.argsort(-s)
    r = s[order]
    valid = (np.cumsum(ok[order]) >= req) & np.r_[r[1:] != r[:-1], True]
    if not valid.any():
        return None
    i = np.flatnonzero(valid)[0]
    keep = s >= r[i]
    assert ok[keep].sum() >= req
    return dict(
        threshold=float(r[i]),
        n=len(s),
        success=int(ok[keep].sum()),
        used=int(keep.sum()),
        extra=int(calls[keep].sum()),
    )


def fit():
    n, x, y, q = matrix("train")
    m, p, b, c = matrix("validation")
    tol = int(0.003 * m)
    j = min(range(3), key=lambda j: (-b[:, j].sum(), c[:, j].sum()))
    req = int(b[:, j].sum() - tol)
    fixed = {
        k: dict(success=int(b[:, i].sum()), extra=int(c[:, i].sum()))
        for i, k in enumerate(CAND)
    }
    cfg = dict(
        fixed=CAND[j],
        validation=fixed,
        required=req,
        features=FIELDS,
        labels={k: sha(ROOT / f"labels_{k}.csv") for k in ("train", "validation")},
    )
    print("Target", req, "fixed", cfg["fixed"], fixed)
    # A fairly tuned single-feature rule. Every eligible action and sign is allowed.
    g = []
    for i, k in enumerate(FIELDS):
        for sign in (-1, 1):
            for z, mode in enumerate(CAND):
                a = calibrate(p[:, i] * sign, np.full(len(p), z), b, c, req)
                if a:
                    g.append(dict(index=i, key=k, sign=sign, mode=mode, **a))
    write(ROOT / "rule_thresholds.csv", g)

    def best(ls):
        return min(ls, key=lambda a: (a["extra"], -a["success"]))

    cfg["heuristic"] = best(g)
    print("rule", cfg["heuristic"])
    for seed in PREF["seeds"]:
        model = train(seed, x, y, q, (p, b, c))
        pred = forward(p, model)
        t = []
        for u in (0.0, 0.05, 0.15, 0.3):
            conf, idx = neural_decide(pred, dict(tradeoff=u))
            fit = calibrate(conf, idx, b, c, req)
            if fit:
                t.append(dict(tradeoff=u, **fit))
        if not t:
            raise ValueError(
                "No acceptable model on validation. Do not touch test labels."
            )
        cfg[f"sel{seed}"] = dict(epoch=int(model["epoch"]), **best(t))
        print(seed, cfg[f"sel{seed}"], flush=True)
    cfg["rate"] = cfg["sel1101"]["used"] / len(p)
    p = MODEL / "terminal.json"
    if p.exists():
        assert cfg == json.loads(p.read_text())
    else:
        dump(p, cfg)


if __name__ == "__main__":
    fit()
