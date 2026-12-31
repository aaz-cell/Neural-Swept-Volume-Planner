"""Short angular/lateral chain for a stalled area repair. Discrete seed only."""

from strip11 import *


def lattice(s, q, mode):
    v = normals(q, "local")
    # Tied to the grid frame on occupancy maps and to the first body frame otherwise.
    a = s.origin[2] if hasattr(s, "mask") else q[0, 2]
    da = np.pi * 0.5
    theta = (a - q[:, 2] + da * 0.5) % da - da * 0.5
    angle = np.stack(
        [np.zeros_like(theta), theta, theta - da, theta + da, theta * 0.5], 1
    )
    w = min(0.25, s.radius * 0.5)
    offsets = (
        np.zeros((len(q), 1, 2))
        if mode == "posepivot"
        else np.stack([np.zeros_like(v), w * v, -w * v], 1)
    )
    if mode == "posepath":
        along = np.c_[v[:, 1], -v[:, 0]] * w
        offsets = np.concatenate((offsets, along[:, None], -along[:, None]), axis=1)
    y = np.zeros((len(q), len(offsets[0]), angle.shape[1], 3))
    y[:, :, :, :2] = offsets[:, :, None, :]
    y[:, :, :, 2] = angle[:, None, :]
    y[[0, -1]] = 0
    return y.reshape(len(q), -1, 3)


def costs(s, q, z, t):
    n, m = z.shape[:2]
    p = q[:, None] + z

    # Fixed unwrapped end poses; only index 0 can be used there.
    def gap(points):
        a = 0.125
        d = s.query(points, a)[:, 0].reshape(points.shape[:-1])
        x = np.maximum(a - d, 0)
        return 18 * x + 1800 * x * x

    unit = np.array([1.0, 1.0, s.radius])
    unary = gap(p) + 0.45 * np.sum((z * unit) ** 2, axis=-1)
    unary[[0, -1], 1:] = np.inf
    a = p[:-1, :, None]
    b = p[1:, None, :]
    delta = (z[1:, None] - z[:-1, :, None]) * unit
    weight = 2.0 * np.sum(delta * delta, axis=-1)
    # Transition feasibility is a soft model; dynamics are independently checked.
    overload = np.maximum(
        np.linalg.norm((b - a)[..., :2], axis=-1) - 0.79 * t[:, None, None], 0.0
    )
    spin = np.maximum(abs((b - a)[..., 2]) - 1.15 * t[:, None, None], 0.0)
    edge = gap((a + b) * 0.5) + weight + 8 * (overload**2 + spin**2)
    return unary, edge


def shortest(unary, edge):
    ids = np.zeros(len(unary), int)
    cost = unary[0]
    history = []
    for node, m in zip(unary[1:], edge):
        x = cost[:, None] + m
        history.append(x.argmin(axis=0))
        cost = node + x.min(axis=0)
    ids[-1] = cost.argmin()
    for j in range(len(history) - 1, -1, -1):
        ids[j] = history[j][ids[j + 1]]
    return ids, cost[ids[-1]]


def propose(s, q, t, method, stat, trace=None):
    z = lattice(s, q, method)
    ids, val = shortest(*costs(s, q, z, t))
    if trace is not None:
        trace[-1].update(ids=ids, value=val)
    stat["touched"] += len(q)
    return q + z[np.arange(len(q)), ids]


def test():
    import itertools

    rng = np.random.default_rng(119201)
    for n in [2, 3, 4, 6]:
        for m in [1, 2, 4]:
            a = rng.uniform(size=(n, m))
            e = rng.uniform(size=(n - 1, m, m))
            ids, score = shortest(a, e)

            def val(ix):
                return sum(a[i, k] for i, k in enumerate(ix)) + sum(
                    e[i, x, y] for i, (x, y) in enumerate(zip(ix, ix[1:]))
                )

            best = min(val(ix) for ix in itertools.product(range(m), repeat=n))
            assert abs(best - score) + abs(val(ids) - score) < 1e-9
    q = np.array([[0.0, 0.0, 5.9], [1.0, 0.0, 6.1], [2.0, 1.0, 6.7], [2.5, 2.0, 7.0]])
    s = Solid(partition("L")[0], dots=[[1.12, 0.23], [2.4, -0.55]])
    for mode in ["posepath", "posepivot", "posecross"]:
        x = propose(s, q, np.ones(3), mode, collections.Counter())
        assert np.array_equal(x[[0, -1]], q[[0, -1]])
    print("exhaustive finite-chain score and endpoints OK")


if __name__ == "__main__":
    test()
