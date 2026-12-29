from solve6 import *
from train6 import loadall, LCDE, torch


def check():
    rng = np.random.default_rng(1729)
    for i in range(40):
        scene, meta, _ = make6("case", i)
        n, q, t, o = scene
        c, a = initial(scene, Counter())
        cache = Cache(scene, c, Counter(), "inc")
        for j in range(3):
            dc = rng.normal(size=c.shape) * 0.0003
            dc[:, 0, 2] += rng.uniform(-0.3, 0.3)
            u = basis(t[:, None] * np.linspace(0, 1, 101)) @ dc
            assert np.all(
                (np.linalg.norm(u[:, :, :2], axis=2) + cache.R * abs(u[:, :, 2])).max(1)
                <= motion(dc, t, cache.R) + 1e-10
            )
            c = c + dc
            v = cache.verify(c)
            w = gate5(n, c, t, o)
            assert (v[:, 1] <= w[:, 0] + 1e-7).all()
            assert not ((v[:, 1] >= 0.09) & (w[:, 0] < 0.09)).any()
        if len(a):
            G = rng.normal(size=(len(a), 6))
            p = rng.permutation(len(a))
            h, links = match(
                a[p],
                G[p],
                t,
                (a, G, np.ones(len(a)), 0.096 - a[:, 8], np.zeros(6), np.zeros(len(a))),
            )
            assert np.array_equal(links, p)
            bad = a.copy()
            bad[:, 0] += 1000
            assert (match(bad, G, t, (a, G, None, None, None, None))[1] < 0).all()
    fn = loadall()
    for i in range(3):
        scene, _, _ = make6("case", i)
        a, c, _ = run6(scene)
        b, d, tr = run6(
            scene,
            "M4",
            predict=lambda k, x, *args: np.full(len(x), np.nan),
            record=True,
        )
        assert np.array_equal(c, d) and b["fallback"] == len(tr)
        for x in tr:
            for key in ["N1", "N2", "N3", "N4"]:
                model = LCDE(key)
                model.load_state_dict(
                    torch.load(models6 / (key + ".pt"), weights_only=True)
                )
                X = x["X"]
                an = X[:, 27]
                warm = 0.85 * X[:, 24] * X[:, 19] + (1 - X[:, 24]) * an
                result = (
                    model(
                        torch.tensor(X[None], dtype=torch.float32),
                        torch.ones(1, len(X)),
                    )
                    .detach()
                    .numpy()[0]
                )
                assert np.allclose(fn(key, X, x["G"], an, warm), result, atol=2e-5)
    seeds = set()
    for tag in ["train", "val", "test", "smoke", "augment"]:
        for p in (out / tag).glob("*.pkl"):
            d = pickle.loads(p.read_bytes())
            prev = None
            seed = d["meta"]["seed"]
            if tag == "augment":
                assert seed in seeds and seed < 6200000
            else:
                assert seed not in seeds
                seeds.add(seed)
            for row in d["trace"]:
                if prev is not None:
                    assert np.array_equal(row["previous_step"], prev)
                if row["accepted"]:
                    prev = row["z"]
    print(
        "PASS 120 transfers, matching, NaN fallback, exported LCDE, splits, history",
        len(seeds),
    )


if __name__ == "__main__":
    check()
