"""Follow-up after pilot. Different seeds, known alternative path for transfer."""

from study import *
from report import groups, summary, save, arr
from scipy.stats import binomtest


def tasks():
    for name in ["star", "comb", "wave"] + [f"v{2**n}" for n in range(2, 11)]:
        for i in range(30):
            seed = 602111 + i
            rng = np.random.default_rng(seed)
            complex_shape = name in ("star", "comb", "wave")
            q = np.c_[np.linspace(-0.82, 0.82, 4), np.zeros((4, 2))]
            ref = q.copy()
            q[1:3, 1:] = rng.normal([0.085, 0], [0.047, 0.19], (2, 2))
            t = np.full(3, 1.5)
            x = rng.uniform(-0.38, 0.38, 2)
            if complex_shape:
                p = partition(name)[0]
                o = np.array(
                    [
                        [x[0], p[:, 1].max() + 0.101],
                        [x[1], p[:, 1].min() - 0.101],
                        [0, p[:, 1].max() + 0.12],
                    ]
                )
            else:
                o = np.array(
                    [
                        [x[0], 0.43 + rng.uniform(0.012, 0.075)],
                        [x[1], -0.43 - rng.uniform(0.045, 0.13)],
                    ]
                )
            yield name + "_" + str(seed), "witness" if complex_shape else "size", (
                name,
                q,
                t,
                o,
            ), ref


def work2(job):
    id, suite, s, ref = job
    path = OUT / "transfer" / (id + ".json")
    if path.exists():
        return
    name, q, t, o = s
    ok, m, _ = verify(s, ref, CONFIG)
    if suite == "witness":
        assert ok and m["lower_clearance"] >= 0.09
    rows = []
    trace = {}
    rng = np.random.default_rng(int(hashlib.sha256(id.encode()).hexdigest()[:8], 16))
    keys = "E0 E8 M2 Grid Local M2cap Gridcap Localcap".split()
    if suite == "witness":
        keys += "M8 SQP QGeom".split()
    for key in rng.permutation(keys):
        if key in BASE:
            r, tr = solve(s, key, "long", CONFIG)
        else:
            r, tr = plan(
                s, key.removesuffix("cap"), "long", 8 if key.endswith("cap") else 60
            )
        r["method"] = key
        assert not r["success"] or r["lower_clearance"] > 0 and not r["dynamics"]
        rows.append(
            dict(
                id=id,
                suite=suite,
                vertices=len(partition(name)[0]),
                reference=m["lower_clearance"],
                **r,
            )
        )
        trace[key] = tr
    tmp = path.with_suffix(".tmp")
    dump(tmp, dict(rows=rows, trace=trace, ref=ref, q=q, dt=t, obs=o))
    tmp.replace(path)


if __name__ == "__main__":
    list(fixtures())
    jobs = list(tasks())
    np.random.default_rng(941).shuffle(jobs)
    folder = OUT / "transfer"
    folder.mkdir(exist_ok=True)
    for name in sorted(set(s[0] for _, _, s, _ in jobs)):
        geo(name)
    with mp.Pool(12) as pool:
        for i, _ in enumerate(pool.imap_unordered(work2, jobs)):
            if i % 50 == 0:
                print(i, flush=True)
    raw = [
        r
        for id, *_ in jobs
        for r in json.loads((folder / (id + ".json")).read_text())["rows"]
    ]
    save("transfer_raw", raw)
    sums = []
    pairs = []
    rng = np.random.default_rng(677)
    for k, v in groups(raw, "suite shape"):
        methods = {}
        for j, w in groups(v, "method"):
            methods[j["method"]] = sorted(w, key=lambda r: r["id"])
            sums.append(k | j | summary(w))
        idx = rng.integers(30, size=(5000, 30))
        for a, b in [
            ("M2", "Local"),
            ("M2", "E8"),
            ("M2", "Grid"),
            ("M2cap", "Localcap"),
            ("M2cap", "Gridcap"),
            ("M2cap", "M2"),
        ]:
            l, r = methods[a], methods[b]
            d = arr(l, "success") - arr(r, "success")
            diff = arr(l, "total_ms") - arr(r, "total_ms")
            lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
            pairs.append(
                dict(
                    **k,
                    pair=a + ":" + b,
                    delta_ms=diff.mean(),
                    lo=lo,
                    hi=hi,
                    wins=sum(d > 0),
                    losses=sum(d < 0),
                    fraction_saved=-diff.mean() / arr(r, "total_ms").mean(),
                    sign_p=binomtest(sum(diff < 0), 30).pvalue,
                )
            )
    save("transfer_summary", sums)
    save("transfer_paired", pairs)
