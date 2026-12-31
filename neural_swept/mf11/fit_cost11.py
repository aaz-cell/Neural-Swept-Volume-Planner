"""Supervise the probability of exhausting the remaining updates; labels use no public map."""

from decision11 import *
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def rejection_policy(score, y, budget):
    # Stop iff score EXCEEDS a calibration score on would-be successes.
    # Ties do not cause extra losses. This empirical calibration is not a guarantee.
    good = score[y == 0]
    assert len(good) > budget
    threshold = float(np.sort(good)[-budget - 1])
    reject = score > threshold
    loss = int((reject & (y == 0)).sum())
    assert loss <= budget
    return dict(
        threshold=threshold,
        dropped=loss,
        recovered_cost_cases=int((reject & (y == 1)).sum()),
        eligible=len(y),
        rejected=int(reject.sum()),
    )


def matrix(k):
    data = read(OUT / "risk_data" / (k + ".csv"))
    a = [e for e in data if e["eligible"] == "1"]
    x = np.array([[float(e[x]) for x in FEATURES] for e in a])
    h = np.array([[float(e[f"h{i}"]) for i in range(9)] for e in a])
    assert np.isfinite(x).all() and np.isfinite(h).all()
    return len(data), x, h, np.array([1 - int(e["success"]) for e in a])


def fit(seed, x, y, q, t, budget):
    torch.manual_seed(seed)
    epochs = 40
    z = torch.tensor(x, dtype=torch.float32)
    u = torch.tensor(q, dtype=torch.float32)
    a = torch.Tensor(y)
    b = torch.Tensor(t)
    norm = z.mean(0)
    inv = z.std(0).clamp(min=0.04).reciprocal()
    z = (z - norm) * inv
    u = (u - norm) * inv
    net = nn.Sequential(
        nn.Linear(len(FEATURES), 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
    # Use ReLU to keep the exported online implementation free of approximations.
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.004)
    best = 1e20
    log = []
    path = MODEL / f"net{seed}_risk.last.pt"
    export = MODEL / f"net{seed}_risk.npz"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        best = state["best"]
        log = state["log"]
        torch.set_rng_state(state["rng"])
    for i in range(len(log), epochs):
        for idx in torch.randperm(len(z)).split(96):
            loss = F.binary_cross_entropy_with_logits(net(z[idx]).flatten(), a[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            s = net(u).flatten()
            val = F.binary_cross_entropy_with_logits(s, b).item()
            tr = F.binary_cross_entropy_with_logits(net(z).flatten(), a).item()
            config = rejection_policy(s.numpy(), t, budget)
            log.append(
                dict(
                    seed=seed,
                    epoch=i,
                    train=tr,
                    val=val,
                    brier=float(((s.sigmoid() - b) ** 2).mean()),
                    **config,
                )
            )
            if val < best:
                best = val
                data = dict(
                    mean=norm.numpy().astype(float),
                    inv=inv.numpy().astype(float),
                    epoch=i,
                )
                for j in (0, 2, 4):
                    data[str(j) + "w"] = net[j].weight.numpy().T.astype(float)
                    data[str(j) + "b"] = net[j].bias.numpy().astype(float)
                assert (
                    np.max(abs(np.array([fwd(w, data) for w in q]) - s.numpy())) < 1e-4
                )
                fp = io.BytesIO()
                np.savez(fp, **data)
                atomic(export, fp.getvalue())
            buf = io.BytesIO()
            torch.save(
                dict(
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    best=best,
                    log=log,
                    rng=torch.get_rng_state(),
                ),
                buf,
            )
            atomic(path, buf.getvalue())
        write(OUT / "risk_data" / f"fit_{seed}.csv", log)
    with np.load(export, allow_pickle=False) as enc:
        z = {k: enc[k] for k in enc.files}
        s = np.array([fwd(w, z) for w in q])
        return dict(
            seed=seed, epoch=int(z["epoch"]), val=best, **rejection_policy(s, t, budget)
        )


def main():
    groups = []
    for k in ["train", "val", "holdout", "transfer"]:
        a = read(OUT / "solids" / (k + ".csv"))
        seen = set(v["sha"] for v in a)
        assert len(seen) == len(a) and not any(seen & prev for prev in groups)
        groups.append(seen)
    n, x, h, y = matrix("train")
    m, q, g, t = matrix("val")
    budget = int(0.003 * m)
    print(
        "Training",
        n,
        len(x),
        int(y.sum()),
        "Val",
        m,
        len(t),
        int(t.sum()),
        "Max losses",
        budget,
    )
    MODEL.mkdir(parents=True, exist_ok=True)
    rules = [
        dict(idx=j, **rejection_policy(g[:, j], t, budget)) for j in range(g.shape[1])
    ]
    write(OUT / "risk_data" / "rules.csv", rules)
    settings = {
        "depth": rules[0],
        "rule": max(rules, key=lambda a: (a["recovered_cost_cases"], -a["dropped"])),
    }
    settings["random"] = {"threshold": 1 - settings["rule"]["rejected"] / len(t)}
    for seed in [1101, 1102, 1103]:
        settings["net" + str(seed)] = fit(seed, x, y, q, t, budget)
    print(settings)
    settings.update(
        columns=FEATURES,
        source_hashes={
            k: sha(OUT / "risk_data" / (k + ".csv")) for k in ("train", "val")
        },
    )
    dump(MODEL / "decision.json", settings)


if __name__ == "__main__":
    main()
