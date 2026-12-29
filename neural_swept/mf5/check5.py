from online import *


def tests():
    init_models()
    t = np.array([1.0])
    c = np.zeros((1, 6, 3))
    c[0, 1, 0] = 1
    # Middle of a flat face, 0.4 mm beyond threshold. Coarse lower bound straddles.
    for delta in (0.0, 0.09):
        for off, expected in ((-0.0004, "violation"), (0.0004, "ok"), (0, "edge")):
            o = np.array([[0.5, 0.3 + delta + off]])
            v = gate5("rect", c, t, o, delta)
            if expected == "ok":
                assert (
                    v[0, 1] > delta and gate5("rect", c, t, o, delta, 128)[0, 1] < delta
                )
            if expected == "violation":
                assert v[0, 0] < delta
            if expected == "edge":
                assert v[0, 1] < delta
    name, q, t, o = make5("val", 2)[0]
    q = q.copy()
    q[:, 2] = np.unwrap(np.angle(np.exp(1j * np.linspace(3, 3.28, len(q)))))
    c = spline(t, bc0(q), q[1:-1], False)[0]
    l = Lift(t, [[1, 4]])
    x = np.array([[0.03, 0.04, 0.02], [0.01, -0.025, -0.02]])
    z = l.add(c, x)
    b = joints(z, t)
    gap = abs(b[0, :-1] - b[1, 1:]).max()
    assert gap < 1e-9 and np.array_equal(z[:1], c[:1]) and np.array_equal(z[4:], c[4:])
    ld = Lift(t, l.ranges, True)
    assert np.allclose(ld.add(c, x), z)
    a = np.zeros((1, 23))
    a[0, 22] = 2
    a[0, 7] = 0.36
    u = basis(0.36) @ c[2]
    p = u[:2] + rot(u[2]) @ np.array([0.08, 0.38])
    normal = rot(u[2])[:, 1]
    a[0, 13:16] = np.r_[-normal, -0.08]
    poly = sh.Polygon(partition("rect")[0])

    def f(y):
        v = basis(0.36) @ l.add(c, y.reshape(2, 3))[2]
        return poly.distance(sh.Point(rot(-v[2]) @ (p - v[:2])))

    eps = 1e-6
    fd = np.array([(f(h) - f(-h)) / (2 * eps) for h in eps * np.eye(6)])
    err = abs(fd - l.grad(a)[0]).max()
    assert err < 1e-7
    X = torch.zeros((2, 3), dtype=torch.float64, requires_grad=True)
    pose = torch.tensor(basis(0.36) @ ld.mat[2]) @ X
    (pose @ torch.tensor(a[0, 13:16])).backward()
    assert np.allclose(X.grad.numpy().ravel(), fd)
    seen = set()
    for split in ("train", "val", "cal", "test", "ood", "oracle"):
        for path in (O / split).glob("*.json"):
            d = json.loads(path.read_text())
            seed = d["meta"]["seed"]
            assert seed not in seen
            seen.add(seed)
            assert all(r["success"] == int(r["reason"] == "ok") for r in d["rows"])
            if d["meta"]["reference"]:
                ref = np.array(d["meta"]["reference"])
                t = np.array(d["t"])
                refc = spline(t, bc0(ref), ref[1:-1], False)[0]
                assert (
                    reason(
                        evaluate5(
                            (d["name"], ref, t, np.array(d["o"])), refc, Counter()
                        )
                    )
                    == "ok"
                )
    scene, _ = make5("val", 1)
    name, q, t, o = scene
    c, a = initial(scene, Counter())
    lift = Lift(t, windows(a, t, 1))

    def features(scene):
        c, a = initial(scene, Counter())
        return encode(scene, c, a, lift, context(scene, c, a))

    g = features(scene)
    delta = 0.42
    q2 = q.copy()
    q2[:, :2] = q[:, :2] @ rot(-delta) + 1
    q2[:, 2] += delta
    g2 = features((name, q2, t, o @ rot(-delta) + 1))
    invariant = max(np.max(abs(g[k] - g2[k])) for k in ["u", "v", "e", "f"])
    assert invariant < 1e-4, invariant
    rec = dict(
        gradient=err,
        join=gap,
        outside=0,
        feature_se2=invariant,
        distinct_seeds=len(seen),
    )
    dump(O / "checks.json", rec)
    print(rec)


if __name__ == "__main__":
    tests()
