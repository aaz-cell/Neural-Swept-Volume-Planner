from repair11 import *
from frozen_base import baseline


def summary(rows):
    for (d, method), a in sorted(group(rows, "dataset", "method").items()):
        t = [float(r["ms"]) for r in a]
        print(
            d,
            method,
            len(a),
            sum(int(r["success"]) for r in a),
            round(np.mean(t), 2),
            round(np.percentile(t, 95), 2),
            int(np.mean([float(r["queries"]) for r in a])),
            collections.Counter(r["reason"] for r in a).most_common(7),
            flush=True,
        )


def public(tag, methods, split="dev", **kw):
    cpu = pin()
    if set(methods) & set(BASES):
        legacy.warm()
        legacy.pin()
    jobs = list(old.spec())
    manifest = {m["uid"]: m for m in read(OUT / "frozen.csv") if m["front"] == "repair"}
    table = OUT / tag
    table.mkdir(exist_ok=True, parents=True)
    confs = {m: cfg(m, **kw) for m in methods if m not in BASES}
    settings = dict(
        cpu=cpu,
        methods=list(methods),
        split=split,
        configs={k: asdict(v) for k, v in confs.items()},
        arguments=kw,
    )
    path = table / "config.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("run ID already used with different config")
    dump(path, settings)
    rows = []
    warm = False
    for idx, job in enumerate(jobs):
        if split == "smoke" and idx not in [2, 7, 12, 300, 310, 320, 330, 335]:
            continue
        if split == "dev" and job[0] == "barn" and job[1] % 5 != 2:
            continue
        dest = table / f"map_{idx}.csv"
        if not dest.exists():
            g, data = load(job)
            result = []
            for i, (m, sc) in enumerate(data):
                if sc is None or (
                    split in ("smoke", "dev") and not int(manifest[key(m)]["dev"])
                ):
                    continue
                if not warm:
                    for cf in confs.values():
                        repair(g, sc, cf)
                    warm = True
                for method in np.random.default_rng(i + idx * 1000 + 1111).permutation(
                    methods
                ):
                    if method in BASES:
                        r, _ = baseline(
                            g,
                            sc,
                            str(method),
                            kw.get("cap", 35),
                            kw.get("steps", 8),
                            kw.get("quota", np.inf),
                        )
                    else:
                        r, _ = repair(g, sc, confs[method])
                    result.append(
                        dict(
                            uid=key(m),
                            dataset=m["dataset"],
                            map=m["map"],
                            name=m["name"],
                            method=str(method),
                            **r,
                        )
                    )
            write(dest, result)
        rows.extend(read(dest))
        if idx % 50 == 2 or idx >= 300 and idx % 5 == 0:
            print(idx, len(rows), flush=True)
    if split != "smoke":
        assert len(rows) == len(methods) * sum(
            split != "dev" or int(m["dev"]) for m in manifest.values()
        )
    write(OUT / (tag + ".csv"), rows)
    summary(rows)
    return rows


if __name__ == "__main__":
    public(sys.argv[1], sys.argv[3:], sys.argv[2])
