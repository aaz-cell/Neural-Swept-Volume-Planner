from base5 import *


def rot(u):
    return np.stack(
        [np.stack([np.cos(u), -np.sin(u)], -1), np.stack([np.sin(u), np.cos(u)], -1)],
        -2,
    )


def make5(split, i):
    seed = (
        980000
        + 10000 * ["bank", "oracle", "train", "val", "cal", "test", "ood"].index(split)
        + i
    )
    rng = np.random.default_rng(seed)
    novel = split == "ood"
    name = rng.choice(names[6:] if novel else names[:6])
    n = int(rng.choice([50, 100] if novel else [5, 10, 20, 50]))
    density = float(rng.choice([0.35, 0.7] if novel else [0.04, 0.12, 0.25, 0.45]))
    kind = rng.choice(
        ["corner", "weave", "pinch", "turn", "deep"]
        if novel
        else [
            "straight",
            "curve",
            "sparse",
            "pinch",
            "turn",
            "corridor",
            "deep",
            "bend",
            "witness",
            "witness",
            "witness",
        ]
    )
    x = np.arange(n + 1)
    yaw = rng.uniform(-np.pi, np.pi) + np.zeros(n + 1)
    if kind in ["curve", "weave", "witness"]:
        yaw += rng.uniform(0.12, 0.55) * np.sin(0.54 * x)
    if kind in ["corner", "bend"]:
        yaw += np.tanh((x - n // 2) / 1.6) * (0.8 if novel else 0.56)
    step = 0.64 * np.c_[np.cos(yaw), np.sin(yaw)]
    t = np.full(n, rng.uniform(1.7, 2.1))
    if kind == "turn":
        yaw[n // 2 :] += 1.45
        step[n // 2 - 1 : n // 2 + 1] = 0
        t[:] = 2.65
    q = np.c_[np.vstack([np.zeros(2), step[:-1].cumsum(0)]), yaw]
    poly = partition(name)[0]
    c = spline(t, bc0(q), q[1:-1], False)[0]
    ids = rng.choice(np.arange(1, n - 1), max(1, round(n * density)), replace=False)
    if kind == "turn":
        ids = np.array([n // 2 - 1])
    if kind == "witness":
        ids = np.array([rng.integers(2, n - 1)])
    obs = []
    for j in ids:
        p = basis(t[j] * rng.uniform(0.28, 0.72)) @ c[j]
        side = rng.choice([-1, 1])
        gap = rng.uniform(-0.09, 0.075)
        if kind == "deep":
            gap = -0.22
        if kind == "witness":
            gap = 0.13
        for sign in ([side, -side] if kind in ["pinch", "corridor"] else [side]):
            h = (poly[:, 1] * sign).max()
            off = gap if sign == side else (0.16 if kind == "corridor" else 0.041)
            obs.append(p[:2] + rot(p[2]) @ np.array([0.0, sign * (h + off)]))
    o = np.array(obs)
    ref = None
    if kind == "witness":
        # The reference is never passed to features or a solver.
        m = stats4(c, t, gate5(name, c, t, o))
        if reason(m) == "ok":
            ref = q.copy()
            q[1:-1, :2] += (
                np.exp(-(((x[1:-1] - ids[0] - 0.5) / 1.3) ** 2))[:, None]
                * side
                * rng.uniform(0.14, 0.29)
                * rot(p[2])[:, 1]
            )
    return (name, q, t, o), dict(
        seed=seed, kind=str(kind), density=density, reference=ref
    )


def dataset(split, n):
    return [(f"{split}_{i}", split, i) for i in range(n)]
