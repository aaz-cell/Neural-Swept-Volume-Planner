"""Conditional one-sided calibration of a frozen Top-2 on real MINCO windows."""

import json, sys, hashlib
from pathlib import Path
import torch, numpy as np, yaml
from topk import Regional, Direct, polys, nearest, candidates, select
from geometry import root


@torch.no_grad()
def predict(x):
    z = torch.as_tensor(x["z"], dtype=torch.float32)
    shape = torch.as_tensor(x["shape"], dtype=torch.long)
    ids = nearest(model, z, shape)
    p = torch.cat(
        [candidates(model, a, b) for a, b in zip(z.split(4096), ids.split(4096))]
    )
    d = select(p)[:, 0].numpy().astype(float)
    gap = (p[:, 0, 0] - p[:, 1, 0]).abs().numpy()
    return (
        d,
        2 * np.searchsorted([0.03, 0.15], abs(d), side="right") + (gap > 0.005),
        gap,
    )


def fit(x):
    d, b, g = predict(x)
    e = np.maximum(0, d - x["y"][:, 0] + x["bound"])
    assert (x["shape"] == 2).all() and np.isfinite(e).all()

    def high(a):
        return float(np.quantile(a, 0.99, method="higher"))

    margins = []
    for j in range(6):
        a = e[b == j]
        if len(a) < 100:
            a = e[b // 2 == j // 2]
            if len(a) < 100:
                a = e
        margins.append(high(a))
    return dict(
        version="mf1",
        model=str(weights.resolve()),
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        margin=margins,
        counts=np.bincount(b, minlength=6).tolist(),
    )


def evaluate(x):
    d, b, g = predict(x)
    y = x["y"][:, 0]
    result = {}
    for method, m in [
        ("raw", np.zeros_like(d)),
        ("fixed", np.full_like(d, 0.004)),
        ("mf1", np.maximum(0.004, np.take(policy["margin"], b))),
    ]:
        lower = d - m
        fallback = g > 0.03
        report = dict(
            n=len(y), coverage=float(np.mean(lower <= y)), collision=int((y < 0).sum())
        )
        for k, h in [
            ("point", 0.0),
            ("cell", 0.05 / np.sqrt(2)),
            ("safe", 0.05 / np.sqrt(2) + 0.09),
        ]:
            report[k] = dict(
                miss=int(((lower >= h) & (y < h)).sum()),
                false_alarm=int(((lower < h) & (y >= h)).sum()),
            )
            if method == "mf1":
                fallback |= (d >= h) & (lower <= h)
        report["fallback"] = int(fallback.sum())
        result[method] = report
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    out = Path(sys.argv[1])
    weights = root / "results/top2/shared.txt"
    model = Regional(Direct(), polys)
    model.load_state_dict(
        torch.load(weights.with_name("best.pt"), map_location="cpu", weights_only=True)
    )
    model.eval()
    model.export(out / "verified.txt", polys, topk=True)

    def values(file):
        tokens = file.read_text().split()
        assert tokens[0] == "NS_TOP2_10_48_v1" and tokens[-1] == "END"
        return np.array(tokens[1:-1], float)

    np.testing.assert_allclose(
        values(out / "verified.txt"), values(weights), atol=2e-6, rtol=0
    )
    x = np.load(out / "hard.npz")
    policy = fit(x)
    (out / "policy.yaml").write_text(yaml.safe_dump(policy))
    test = np.load(root / "results/minco-data/minco.npz")
    mask = (test["split"] == 2) & test["grid"] & (test["shape"] == 2)
    report = dict(
        calibration=evaluate(x),
        heldout=evaluate({k: test[k][mask] for k in ["z", "y", "shape"]}),
    )
    (out / "coverage.json").write_text(json.dumps(report, indent=2))
    print(policy, report["heldout"])
