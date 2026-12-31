from mixed11 import *


def turn(p, a, b):
    q = p.copy()
    q[:, :2] = q[:, :2] @ old.rot(a).T + b
    q[:, 2] += a
    return q


def test():
    rng = np.random.default_rng(1128008)
    rows = []
    for name in ["rect", "long", "U", "jackal", "hook", "L"]:
        body = partition(name)[0]
        boxes = np.array(
            [
                [0.2, 0.1, 0.2, 0.12, 0.47],
                [0.3, -0.2, 1.61, 0.1, 0.09],
                [-1.0, -0.4, 2.4, 0.46, 0.204],
            ]
        )
        disks = np.array([[-1.0, 0.7, 0.11], [0.2, 0.0, 0.03]])
        env = Entities(body, boxes, disks)
        q = rng.uniform([-1.5, -1.5, -4.2], [1.5, 1.5, 4.2], size=(2000, 3))
        h = env.query(q)
        diff = np.max(abs(env.reference(q) - np.maximum(0, h[:, :, 0])))
        assert diff < 1.0e-8
        a = rng.uniform(-3, 3)
        b = rng.normal(size=2)
        moved = turn(disks, a, b)
        moved[:, 2] = disks[:, 2]
        twin = Entities(np.roll(body, 2, axis=0), turn(boxes, a, b), moved)
        equiv = abs(twin.query(turn(q, a, b))[:, :, 0] - h[:, :, 0]).max()
        assert equiv < 1.0e-8
        dx = rng.normal(size=q.shape)
        v = np.einsum("ijk,ik->ij", h[:, :, [NX, NY, YAW]], dx)
        check = (
            env.query(q + dx * 1.0e-6)[:, :, 0] - env.query(q - dx * 1.0e-6)[:, :, 0]
        ) / 2.0e-6
        err = abs(check - v).max()
        assert err < 3e-6, (name, err)
        pen = h[:, :, 0] < -1.0e-6
        for k in range(3):
            p = q[pen[:, k]].copy()
            z = h[pen[:, k], k]
            p[:, :2] += (1.0e-5 - z[:, 0, None]) * z[:, 2:4]
            assert env.reference(p)[:, k].min() > 9.99e-6
        rows.append(
            dict(
                name=name,
                n=h.shape[0] * h.shape[1],
                penetrations=int(pen.sum()),
                gap=diff,
                derivative=err,
                equivariance=equiv,
            )
        )
    print(
        "combined OBB/disc cases",
        sum(x["n"] for x in rows),
        "max errors",
        *[max(x[k] for x in rows) for k in ("gap", "derivative", "equivariance")]
    )
    write(OUT / "mixed_checks.csv", rows)
    q = np.array([[-2.0, 0, 0], [-1, 0, 0], [0.0, 0.0, 0], [1, 0, 0], [2.0, 0, 0]])
    t = np.full(4, 2.8)
    trials = []
    for i in range(60):
        body = partition(["rect", "L", "U", "jackal"][i % 4])[0]
        boxes = [[0.0, rng.uniform(0.25, 0.48), rng.uniform(-0.65, 0.65), 0.25, 0.18]]
        env = Entities(body, boxes, [[1.0, -0.53, 0.1]])
        result, c = env.repair(q, t)
        assert bool(result["success"]) == (c is not None)
        assert not result["reason"].startswith("audit")
        trials.append(dict(i=i, **result))
    assert sum(r["success"] for r in trials) > 0
    print(
        "mixed simulation",
        sum(r["success"] for r in trials),
        "first pose trace",
        trials[0],
    )
    write(OUT / "mixed_repair.csv", trials)
    t = np.ones(1)
    c = np.zeros((1, 6, 3))
    c[0, 0] = [-1.0, 0, 0]
    c[0, 1] = [4.0, 0, 0]
    env = Entities(partition("rect")[0], [[0.0, 0.0, 1.18, 0.005, 0.4]])
    assert env.prove(c, t, depth=0)[0] == "unresolved"
    assert (
        env.prove(c, t)[0] == "witness"
        and env.prove(c, t, independent=True)[0] == "witness"
    )


if __name__ == "__main__":
    test()
