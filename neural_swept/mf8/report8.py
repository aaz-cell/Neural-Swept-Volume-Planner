from base8 import *
from collections import defaultdict
import hashlib, platform, subprocess


def report():
    results = []
    tests = []
    rng = np.random.default_rng(8809)
    for tag in ["learned", "final", "control", "longtest"]:
        groups = defaultdict(dict)
        for r in table(tag):
            k = r["method"] + {"802": "b", "803": "c"}.get(r.get("net_seed"), "")
            for sp in ("ALL", r["split"]):
                groups[sp, k][r["seed"]] = r
        for (sp, k), rows in groups.items():
            times = np.array([float(r["ms"]) for r in rows.values()])
            y = np.array([int(r["success"]) for r in rows.values()])
            results.append(
                dict(
                    tag=tag,
                    split=sp,
                    key=k,
                    n=len(rows),
                    hits=y.sum(),
                    ms=times.mean(),
                    p95=np.percentile(times, 95),
                    queries=np.mean([float(r["queries"]) for r in rows.values()]),
                )
            )
            refs = {
                "F4": ["B7", "F2", "M9", "Geo"],
                "Long": ["M9", "G8", "Row8", "B7"],
                "F4b": ["M9b"],
                "F4c": ["M9c"],
            }
            for ref in refs.get(k, []):
                if (sp, ref) not in groups:
                    continue
                d = y - [int(groups[sp, ref][s]["success"]) for s in rows]
                a = (d > 0).sum()
                b = (d < 0).sum()
                v = rng.choice(d, (3000, len(d))).mean(1) * 100
                tests.append(
                    dict(
                        tag=tag,
                        split=sp,
                        key=k,
                        ref=ref,
                        w=a,
                        l=b,
                        pp=d.mean() * 100,
                        lo=np.percentile(v, 2.5),
                        hi=np.percentile(v, 97.5),
                        p=binomtest(a, a + b).pvalue if a + b else 1,
                    )
                )
    high = 0
    for h, r in enumerate(sorted(tests, key=lambda x: x["p"])):
        high = max(high, min(1, (len(tests) - h) * r["p"]))
        r["holm"] = high
    write("followups", results)
    write("followup_pairs", tests)
    counts = {}
    for (
        tag
    ) in "main full extra seed clock repeat confirm learned control final longtest".split():
        x = table(tag)
        counts[tag] = [
            len(x),
            sum(int(r["success"]) for r in x),
            sum(int(r["wrong"]) for r in x),
        ]
    manifest = dict(
        cpu=platform.machine(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        base=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        counts=counts,
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                *Path(__file__).parent.glob("*.py"),
                *M.glob("*"),
                *O.glob("*.csv"),
            ]
            if p.is_file()
        },
    )
    (O / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    report()
