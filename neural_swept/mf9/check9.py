from diagnose9 import *
from online9 import *


def check():
    rng = np.random.default_rng(888)
    for k in range(29):
        sc, _, _ = scene7("hard", k)
        n, q, t, o = sc
        x = begin(sc, Counter())
        a = rng.random(9)
        l, g, b, r, scale, R, H, u = system(x, a)
        rng.normal(size=len(r))
        rng.normal(size=len(r))
        rng.permutation(x.a)
        angle = rng.uniform(-5, 5)
        trans = rng.normal(size=2)
    y = begin((n, q + np.r_[trans, 0], t, o + trans), Counter())
    ix = np.argsort(np.linalg.norm(x.a[:, 11:13] - y.a[:, 11:13], axis=1))
    print(n, trans, x.a.shape)
    for i in ix[-3:]:
        print(x.a[i, :17], y.a[i, :17])
    print("max", abs(x.a - y.a).max(0))
    assert np.allclose(canon(sc)[1], canon(y.sc)[1])
    for k in range(5):
        sc = scene("hard", k, 8200000)[0]
        s = Counter()
        st = begin(sc, s)
        hist = [st]
        follow(hist, -1, 0, s, 2)
        if len(hist) < 2 or not len(hist[-1].a):
            continue
        before = hist[-1]
        snapshot = before.c.copy()
        for d in range(8):
            branch = hist.copy()
            w = follow(branch, d, 8, Counter(), 1)
            assert np.array_equal(before.c, snapshot)
            if d >= 6:
                assert len(branch) == len(hist) and w != "ok"
            if d == 0 and len(branch) > len(hist):
                assert branch[-1].l is before.l
            if d in (1, 2) and len(branch) > len(hist):
                assert branch[-1].l is not before.l
            for lo, hi in branch[-1].l.ranges:
                if d in (3, 4) or len(branch) == len(hist):
                    continue
                dc = branch[-1].c - before.c
                for j in range(3):
                    assert abs(basis(np.array([0.0]), j) @ dc[lo]).max() < 1e-7
                    assert (
                        abs(basis(np.array([sc[2][hi - 1]]), j) @ dc[hi - 1]).max()
                        < 1e-7
                    )
            if w == "ok":
                replay(sc, branch[-1])
    for tag in ["val9", "hold9", "main"]:
        assert not (
            {r["seed"] for r in table("train9")} & {r["seed"] for r in table(tag)}
        )
    for seed in seeds:
        for row in data("hold9")[0][:32]:
            assert (np.diff(predict(row, seed)[:, :4], axis=1) >= -1e-6).all()
    print("passed")


if __name__ == "__main__":
    check()
