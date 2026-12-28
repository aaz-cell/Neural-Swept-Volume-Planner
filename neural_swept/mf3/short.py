"""Exploratory follow-up only. Limit smooth optimizer work equally on three sources."""

from opt3 import *
from report import groups, summary, save, arr
from scipy.stats import binomtest

METHODS["SQPnet"] = cfg(2, True, True, how="cluster", qp=8)


def runone(file):
    path = OUT / "short" / file.name
    if path.exists():
        return
    s = scene(file)
    rng = np.random.default_rng(
        int(hashlib.sha256(file.name.encode()).hexdigest()[:8], 16)
    )
    rows = []
    tr = {}
    for b in ["fixed", "long"]:
        for k in rng.permutation(
            "E0 E8 M2cap Gridcap Localcap M2 Local SQPnet SQP".split()
        ):
            if k in BASE:
                r, t = solve(s, k, b, CONFIG)
            else:
                r, t = plan(s, k.removesuffix("cap"), b, 8 if k.endswith("cap") else 60)
            r.update(id=file.stem, method=k)
            assert not r["success"] or r["lower_clearance"] > 0 and not r["dynamics"]
            rows.append(r)
            tr[b + k] = t
    tmp = path.with_suffix(".tmp")
    dump(tmp, dict(rows=rows, trace=tr))
    tmp.replace(path)


if __name__ == "__main__":
    folder = OUT / "short"
    folder.mkdir(exist_ok=True)
    for name in NAMES[:7]:
        geo(name)
    files = inputs()
    with mp.Pool(16) as pool:
        for i, _ in enumerate(pool.imap_unordered(runone, files)):
            if i % 50 == 0:
                print(i, flush=True)
    raw = [r for f in files for r in json.loads((folder / f.name).read_text())["rows"]]
    save("short_raw", raw)
    sums = []
    pairs = []
    rng = np.random.default_rng(421)
    for k, v in groups(raw, "budget"):
        m = {}
        for j, w in groups(v, "method"):
            m[j["method"]] = sorted(w, key=lambda r: r["id"])
            sums.append(k | j | summary(w))
        idx = rng.integers(len(files), size=(3000, len(files)))
        for a, b in [
            ("M2cap", "Localcap"),
            ("M2cap", "E8"),
            ("M2cap", "Gridcap"),
            ("M2cap", "M2"),
            ("Localcap", "Local"),
            ("SQPnet", "SQP"),
        ]:
            l, r = m[a], m[b]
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
                    p=binomtest(sum(d > 0), sum(d != 0)).pvalue if d.any() else 1
                )
            )
    save("short_summary", sums)
    save("short_paired", pairs)
