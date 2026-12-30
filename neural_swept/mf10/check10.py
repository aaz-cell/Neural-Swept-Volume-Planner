from public10 import *
from net10 import forecast, repair, sample
import tempfile


def test():
    geometry()
    a = np.zeros((12, 12), bool)
    a[6, 6] = 1
    grid = Grid(a, 1).setup()
    body = partition("hook")[0]
    q = np.array([[6.5, 6.5, 0], [0.1, 5, 0], [3, 4, 0]])
    assert np.array_equal(grid.index(grid.world([[0, 1], [2, 4]])), [[0, 1], [2, 4]])
    assert np.all(grid.distances(body, q)[:2] <= 0)
    assert grid.distances(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]), q[:1])[0] == 0
    c = np.zeros((1, 6, 3))
    t = np.ones(1)
    c[0, 0] = [3, 4, 0]
    assert certify(grid, body, c, t)[0] == "ok"
    c[0, 0] = [4, 6.5, 0]
    c[0, 1, 0] = 6
    assert certify(grid, body, c, t)[0] == "witness"
    bar = np.array([[-2, -0.1], [2, -0.1], [2, 0.1], [-2, 0.1]])
    c[0, 0] = [4.5, 6.5, np.pi / 2]
    c[0, 1] = [0, 0, np.pi * 2]
    assert (
        certify(grid, bar, c, t, 0)[0] == "unresolved"
        and certify(grid, bar, c, t)[0] == "witness"
    )
    assert occupancy([[-1, 0, 100]], 0.1, [0, 0, 0]).a.tolist() == [[True, False, True]]
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        for fmt in ["png", "pgm"]:
            Image.fromarray(np.array([[254, 205, 0]], np.uint8)).save(
                root / ("im." + fmt)
            )
            (root / "map.yaml").write_text(
                yaml.safe_dump(
                    dict(
                        image="im." + fmt,
                        resolution=0.1,
                        negate=0,
                        origin=[1, 2, 0.7],
                        occupied_thresh=0.65,
                        free_thresh=0.196,
                    )
                )
            )
            for flag in [True, False]:
                b = ros(root / "map.yaml", flag)
                assert b.a.tolist() == [[False, flag, True]]
                assert np.all(b.index(b.world([[0, 1]])) == [[0, 1]])
    # First-step QP parity and fixed boundary invariants.
    for i in range(8):
        sc, _ = sample("test", i)
        st = begin(sc, Counter())
        G, b, r, scale = st.lin
        d = st.move(-1, Counter())[0]
        from oracle10 import joint

        assert np.allclose(joint(st, r * 0), d, atol=1e-9, rtol=1e-9)
        change = d - st.c
        outside = np.ones(len(d), bool)
        for l, h in st.l.ranges:
            outside[l:h] = False
            for j in range(3):
                assert np.max(abs(basis(np.array([0.0]), j) @ change[l])) < 1e-8
                assert np.max(abs(basis(sc[2][h - 1 : h], j) @ change[h - 1])) < 1e-8
        assert np.array_equal(d[outside], st.c[outside])
    rows = []
    for i in range(30):
        sc, _ = sample("test", i)
        name, q, t, o = sc
        st = begin(sc, Counter())
        if not vio(st.a):
            continue
        ang = 0.73
        R = rot(ang)
        z = forecast(st, "C5", 1001, Counter())[0].reshape(-1, 3)
        p = partition(name)[0]
        if not sh.Polygon(p).exterior.is_ccw:
            p = p[::-1].copy()
        for typ in ["rotate", "translate", "permute", "roll", "dense"]:
            a = ang if typ == "rotate" else 0.0
            A = rot(a)
            v = np.array([3.0, 2.0]) if typ == "translate" else np.zeros(2)
            nm = name
            if typ in ["roll", "dense"]:
                nm = typ + name
                SHAPES[nm] = (
                    (
                        np.roll(p, 1, 0)
                        if typ == "roll"
                        else np.stack([p, (p + np.roll(p, -1, 0)) / 2], 1).reshape(
                            -1, 2
                        )
                    ),
                    SHAPES[name][1].copy(),
                )
            y = (
                nm,
                np.c_[q[:, :2] @ A.T + v, q[:, 2] + a],
                t,
                np.ascontiguousarray((o[::-1] if typ == "permute" else o) @ A.T + v),
            )
            new = begin(y, Counter())
            w = forecast(new, "C5", 1001, Counter())[0].reshape(-1, 3)
            w[:, :2] = w[:, :2] @ A
            rows.append(
                dict(
                    id=i,
                    test=typ,
                    error=(
                        abs(w - z).max()
                        if np.array_equal(st.l.ids, new.l.ids)
                        else np.nan
                    ),
                    match=int(
                        repair(y, "C5", np.inf)[0]["success"]
                        == repair(sc, "C5", np.inf)[0]["success"]
                    ),
                )
            )
    write("invariance", rows)
    print("PASS", len(rows))


def recheck(job):
    data = prepare(job, True)
    d, f, n = job
    prev = pickle.loads((O / "inputs" / f"{d}_{f}_{n}.pkl").read_bytes())
    for (x, _), (y, _) in zip(data, prev):
        assert (x["id"], x["front"], x["rest"]) == (y["id"], y["front"], y["rest"])
    return dict(dataset=d, map=f, tasks=len(data), ok=1)


if __name__ == "__main__":
    test()
    if "--audit" in sys.argv:
        write("front_audit", runbatch("recheck_join", list(spec()), recheck))
