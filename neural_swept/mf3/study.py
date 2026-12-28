"""Paired experiment, one restartable file per scene."""

from opt3 import *


def fixtures():
    for f in inputs():
        yield f.stem, "clear", scene(f)
    for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
        name = f"v{n}"
        extra(name, n, np.full(n, 0.43))
        SHAPES[name][1][:, :2] *= 1 - 1e-7 * np.arange(8)[:, None]
        for i in range(2):
            _, q, t, _ = make("single", 88911 + i)
            yield f"scale_{n}_{i}", "scale", (
                name,
                q,
                t,
                np.array([[0, 0.45], [0.28, -0.5]]),
            )
    for name in ["star", "wave", "comb"]:
        for i in range(12):
            rng = np.random.default_rng(90321 + i)
            _, q, t, _ = make("coupled", 88920 + i)
            x = np.linspace(-0.5, 0.5, 6)
            o = np.c_[
                x,
                (-1.0) ** np.arange(6)
                * (0.52 + 0.12 * np.sin(6 * x + i) + rng.normal(0, 0.01, 6)),
            ]
            if i % 4 == 0:
                o[0] = q[0, :2]  # provably blocked fixed endpoint
            yield f"new_{name}_{i}", "new", (name, q, t, o)


def work(job):
    id, suite, s = job
    path = OUT / "study" / (id + ".json")
    if path.exists():
        return
    name, q, t, o = s
    p = sh.Polygon(partition(name)[0])
    ends = []
    for x, y, a in q[[0, -1]]:
        z = (o - [x, y]) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        ends.append(sh.distance(p, sh.points(z)).min())
    ok, m, _ = verify(s, q, CONFIG)
    rows = []
    trace = {}
    rng = np.random.default_rng(int(hashlib.sha256(id.encode()).hexdigest()[:8], 16))
    for b in rng.permutation(
        ["long", "medium", "fixed"] if suite == "clear" else ["long"]
    ):
        keys = (
            BASE + list(METHODS)
            if b == "long"
            else BASE + "M1 M2 M3 M4 M5 M6 M7 M8 Local Grid QGeom SQP".split()
        )
        if suite == "scale":
            keys = "E0 E8 M2 Local M5 M8 QGeom".split()
        for k in rng.permutation(keys):
            r, tr = (
                solve(s, k, b, CONFIG | dict(long_ms=100 if b == "medium" else 3000))
                if k in BASE
                else plan(s, k, b)
            )
            assert not r["success"] or not (
                r["collision"] or r["timeout"] or r["dynamics"]
            )
            rows.append(
                dict(
                    id=id,
                    suite=suite,
                    case=id.split("_")[0],
                    vertices=len(partition(name)[0]),
                    end_clear=min(ends),
                    reference=int(ok and m["lower_clearance"] >= 0.09),
                    **r,
                )
            )
            trace[b + k] = tr
    tmp = path.with_suffix(".tmp")
    dump(tmp, dict(rows=rows, trace=trace, name=name, q=q, dt=t, obs=o))
    tmp.replace(path)


if __name__ == "__main__":
    (OUT / "study").mkdir(exist_ok=True)
    jobs = list(fixtures())
    assert len(jobs) == 474
    np.random.default_rng(113).shuffle(jobs)
    pre = {}
    for name in sorted(set(s[0] for _, _, s in jobs)):
        start = perf_counter()
        geo(name)
        pre[name] = perf_counter() - start
    print(pre, flush=True)
    with mp.Pool(int(os.getenv("WORKERS", 16))) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, jobs)):
            if i % 10 == 0:
                print(i, flush=True)
