from online9 import *
import hashlib, platform, subprocess, scipy


def report():
    summary = []
    for seed, k in it.product(seeds, [1, 2, 4, 8]):
        r = [
            v
            for v in table("calibration")
            if int(v["seed"]) == seed and int(v["k"]) == k
        ]
        count = sum(int(v["n"]) for v in r)
        summary.append(
            dict(
                seed=seed,
                k=k,
                brier=r[0]["brier"],
                auc=r[0]["auc"],
                n=count,
                ece=sum(
                    int(v["n"]) * abs(float(v["obs"]) - float(v["prob"])) for v in r
                )
                / count,
            )
        )
    write("scores", summary)
    rows = table("main")
    out = []
    for key in ["Long", "Value", "R7", "Trigger"]:
        d = [r for r in rows if r["sel"] == "7" and r["key"] == key]
        for a in set(x["decisions"] for x in d):
            subset = [r for r in d if r["decisions"] == a]
            out.append(
                dict(
                    key=key,
                    actions=a,
                    n=len(subset),
                    hits=sum(int(r["success"]) for r in subset),
                    **Counter(r["reason"] for r in subset)
                )
            )
    write("decisions", out)
    r = table("confirm")
    fixed_sel = next(x["sel"] for x in r if x["sel"] != "7")
    pairs = []
    rng = np.random.default_rng(921)
    for l in ["Long", "R7", "Value"]:
        for k in ["Long", "R7", "Value"]:
            group = lambda sel, key: {
                x["seed"]: x for x in r if x["key"] == key and x["sel"] == sel
            }
            a = group("7", l)
            b = group(fixed_sel, k)
            y = np.array([int(x["success"]) for x in a.values()])
            z = np.array([int(b[i]["success"]) for i in a])
            diff = y - z
            win = sum(diff > 0)
            loss = sum(diff < 0)
            lo, hi = np.percentile(
                rng.choice(diff, (4000, len(a))).mean(1) * 100, [2.5, 97.5]
            )
            pairs.append(
                dict(
                    first=fixed_sel,
                    net=l,
                    fixed=k,
                    win=win,
                    loss=loss,
                    net_hits=y.sum(),
                    fixed_hits=z.sum(),
                    lo=lo,
                    hi=hi,
                    p=binomtest(int(win), int(win + loss)).pvalue if win + loss else 1,
                )
            )
    adj = 0
    for h, v in enumerate(sorted(pairs, key=lambda v: v["p"])):
        adj = max(adj, min(1, v["p"] * (len(pairs) - h)))
        v["holm"] = adj
    write("confirmation", pairs)
    split = []
    for offset in (2, 4, 6):
        d = [x for x in table("hold9")[::6] if int(x["h"]) == offset]
        rem = 8 - offset
        Y = data("hold9")[1][[int(r["h"]) == offset for r in table("hold9")[::6]]]
        y = (Y[:, :, 0] > 0) & (Y[:, :, 1] <= rem)
        split.append(
            dict(
                h=offset,
                n=len(y),
                oracle=y.any(1).sum(),
                continue_ok=y[:, 0].sum(),
                rescued=(y.any(1) & ~y[:, 0]).sum(),
                restart_loses=(y[:, 0] & ~y[:, 3]).sum(),
                enum_ms=Y[:, :, 2].sum(),
                **{"d" + str(i): y[:, i].sum() for i in range(6)}
            )
        )
    write("equal8", split)
    files = (
        list(Path(__file__).parent.rglob("*.py"))
        + list(O.glob("*.csv"))
        + list(Path(__file__).parent.glob("*.cpp"))
        + [Path(__file__).parent / "run.sh"]
        + list(M.glob("*.*"))
        + list(O.glob("*.pgm"))
    )
    manifest = dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        platform=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=torch.__version__,
        workers=os.getenv("WORKERS"),
        seeds=seeds,
        counts=counts,
        sha256={str(x): hashlib.sha256(x.read_bytes()).hexdigest() for x in files},
    )
    (O / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    report()
