"""Fixed protocol on fresh seeds. Identical solver wrapper for every source."""

from opt3 import *
from report import groups, summary, save, arr
from scenarios import clear_ends
from scipy.stats import binomtest


def work(job):
    case, i = job
    id = f"{case}_{i}"
    path = OUT / "holdout" / (id + ".json")
    if path.exists():
        return
    seed = 731810 + i
    name, q, dt, o = s = clear_ends(make(case, seed))
    rng = np.random.default_rng(seed + 1000 * CASES.index(case))
    rows = []
    tr = {}
    keys = "E0 E8 E0cap E8cap Localcap Gridcap M2cap".split()
    for b in rng.permutation(["long", "fixed"]):
        for k in rng.permutation(keys):
            r, t = plan(s, k.removesuffix("cap"), b, 8 if k.endswith("cap") else 60)
            r.update(id=id, method=k, seed=seed)
            assert not r["success"] or r["lower_clearance"] > 0 and not r["dynamics"]
            rows.append(r)
            tr[b + k] = t
    tmp = path.with_suffix(".tmp")
    dump(tmp, dict(rows=rows, trace=tr, q=q, dt=dt, obs=o, name=name))
    tmp.replace(path)


if __name__ == "__main__":
    folder = OUT / "holdout"
    folder.mkdir(exist_ok=True)
    for name in NAMES[:7]:
        geo(name)
    jobs = [(case, i) for case in CASES for i in range(30)]
    np.random.default_rng(105).shuffle(jobs)
    with mp.Pool(16) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, jobs)):
            if i % 50 == 0:
                print(i, flush=True)
    raw = [
        r
        for f in sorted(folder.glob("*.json"))
        for r in json.loads(f.read_text())["rows"]
    ]
    assert len(raw) == 5880
    save("holdout_raw", raw)
    sums = []
    pairs = []
    rng = np.random.default_rng(421)
    for k, v in groups(raw, "budget"):
        m = {}
        for j, w in groups(v, "method"):
            m[j["method"]] = sorted(w, key=lambda r: r["id"])
            sums.append(k | j | summary(w))
        # Resample whole seeds, keeping 14 tasks together.
        idx = rng.integers(30, size=(3000, 30))
        for a, b in [
            ("M2cap", "Localcap"),
            ("M2cap", "E8cap"),
            ("M2cap", "Gridcap"),
            ("M2cap", "E0cap"),
            ("E8cap", "E8"),
        ]:
            l, r = m[a], m[b]
            d = arr(l, "success") - arr(r, "success")
            diff = arr(l, "total_ms") - arr(r, "total_ms")

            def ci(z):
                block = [np.mean(z[arr(l, "seed") == s]) for s in range(731810, 731840)]
                return np.percentile(np.array(block)[idx].mean(1), [2.5, 97.5])

            lo, hi = ci(diff)
            sl, shigh = ci(d)
            pairs.append(
                dict(
                    **k,
                    pair=a + ":" + b,
                    delta_ms=diff.mean(),
                    lo=lo,
                    hi=hi,
                    success_lo=sl,
                    success_hi=shigh,
                    wins=sum(d > 0),
                    losses=sum(d < 0),
                    fraction_saved=-diff.mean() / arr(r, "total_ms").mean(),
                    p=binomtest(sum(d > 0), sum(d != 0)).pvalue if d.any() else 1,
                )
            )
    save("holdout_summary", sums)
    save("holdout_paired", pairs)
