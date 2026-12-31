"""Pilot on independent point scenes only. CPU training and NumPy inference parity check."""

from synthetic11 import synth
from predict11 import *
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def record(job):
    split, i = job
    sc, m = synth(split, i)
    name, q, t, o = sc
    s = Solid(partition(name)[0], dots=o, gate=1)
    v = normals(q)
    mask = np.zeros(2 * len(t), np.uint8)
    seed, info = project(s, q, v, mask, 4, 9)
    y = np.rint(
        9 * ((seed[:, :2] - q[:, :2]) * v).sum(1) / (s.radius * 2 + 0.52)
    ).astype(np.int64)
    x = observe(s, q, t, v)
    assert y[0] == y[-1] == 0 and abs(y).max() <= 9
    # Teacher always labels search bands, not safe trajectories.
    c = coeff(seed, t)
    code = s.check(c, t)[0]
    success = code == 1 and valid_dynamics(c, t)
    if success:
        from repair11 import audit

        success = audit(None, sc, c)[0] == "ok"
    return (
        dict(
            split=split,
            idx=i,
            kind=m["split"],
            seed=m["seed"],
            name=name,
            objective=info[0],
            chosen=int(mask.sum()),
            valid=int(success),
            unique=hashlib.sha256(
                q.tobytes() + o.tobytes() + name.encode()
            ).hexdigest(),
        ),
        x,
        y,
    )


def make(split, n):
    path = OUT / "band_data" / split
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for j in range(0, n, 100):
        p = path / f"part_{j}.pkl"
        if not p.exists():
            data = parallel(
                record,
                [(split, i) for i in range(j, min(n, j + 100))],
                int(os.getenv("WORKERS", 4)),
            )
            atomic(p, pickle.dumps(data, protocol=5))
        rows.extend(pickle.loads(p.read_bytes()))
        if j % 400 == 0:
            print(split, len(rows), flush=True)
    assert len(rows) == n
    write(OUT / "band_data" / (split + ".csv"), [r[0] for r in rows])
    return rows


def training(seed, data, val, epochs=22):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def examples(a):
        x = np.concatenate([flatten(z)[1:-1] for _, z, _ in a])
        y = np.concatenate([j[1:-1] + 9 for _, _, j in a])
        return torch.from_numpy(x), torch.from_numpy(y)

    x, y = examples(data)
    z, r = examples(val)
    mean = x.mean(0)
    inv = x.std(0).clamp(min=0.08).reciprocal()
    x = (x - mean) * inv
    z = (z - mean) * inv
    net = nn.Sequential(
        nn.Linear(126, 64), nn.ReLU(), nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 19)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    hist = []
    best = -1
    MODEL.mkdir(parents=True, exist_ok=True)
    resume = MODEL / f"band_{seed}.last.pt"
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        hist = state["hist"]
        best = state["best"]
        torch.set_rng_state(state["rng"])
    axis = torch.arange(19)
    for ep in range(len(hist), epochs):
        loss = []
        net.train()
        for b in torch.randperm(len(y)).split(512):
            logits = net(x[b])
            target = y[b]
            reach = (axis[None] - target[:, None]).abs() <= 1
            # Mix calibrated choice with the probability of covering the teacher
            # in the finite band. Underweight the many unchanged supports.
            ce = F.cross_entropy(logits, target, reduction="none")
            mass = (logits.softmax(1) * reach).sum(1)
            l = (
                (0.55 * ce - 0.45 * mass.clamp(min=1e-7).log())
                * torch.where(target == 9, 0.32, 1.0)
            ).mean()
            opt.zero_grad()
            l.backward()
            opt.step()
            loss.append(l.item())
        with torch.no_grad():
            pred = net(z).argmax(1)
            miss = abs(pred - r)
            reach = (miss <= 1).float().mean().item()
            off = miss[r != 9]
            active = (off <= 1).float().mean().item()
            score = 0.5 * (reach + active)
            hist.append(
                dict(
                    seed=seed,
                    epoch=ep,
                    loss=float(np.mean(loss)),
                    coverage=reach,
                    active=active,
                    mean_offset=miss.float().mean().item(),
                )
            )
            if score > best:
                best = score
                obj = dict(mean=mean.numpy(), inv=inv.numpy())
                for j in [0, 2, 4]:
                    obj[str(j) + "w"] = net[j].weight.numpy().T
                    obj[str(j) + "b"] = net[j].bias.numpy()
                data_out = io.BytesIO()
                np.savez(data_out, **obj, epoch=ep)
                atomic(MODEL / f"band_{seed}.npz", data_out.getvalue())
                params.cache_clear()
                sample = flatten(val[0][1])
                ref = net((torch.from_numpy(sample) - mean) * inv).numpy()
                assert np.max(abs(ref - forecast(sample, seed))) < 1e-4
        write(OUT / "band_data" / f"log_{seed}.csv", hist)
        buf = io.BytesIO()
        torch.save(
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                hist=hist,
                best=best,
                rng=torch.get_rng_state(),
            ),
            buf,
        )
        atomic(resume, buf.getvalue())
    print("band model", seed, "best validation score", best, flush=True)


if __name__ == "__main__":
    train = make("train", 1200)
    val = make("val", 240)
    assert not {r["unique"] for r, _, _ in train} & {r["unique"] for r, _, _ in val}
    for seed in [1101, 1102, 1103]:
        training(seed, train, val)
