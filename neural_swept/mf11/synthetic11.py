"""Point-scene regression retained separately from grid and real-object transfer."""

from run11 import *

SPLITS = ["ID", "hard", "hard", "Conflict", "Density", "Length", "Topology", "Combined"]
OFFSETS = dict(
    dev=70000000,
    oracle=72000000,
    train=74000000,
    val=76000000,
    independent=78000000,
    shapes=81000000,
    quality=85000000,
)


def synth(split, i):
    if split == "test":
        return legacy.sample("test", i)
    sp = SPLITS[i % len(SPLITS)] if split != "shapes" else ["Scale", "Polygon"][i % 2]
    return legacy.scene(sp, i, OFFSETS[split])


def run(tag, methods, split="dev", count=200, *, provider=None, **kw):
    cpu = pin()
    if set(methods) & set(BASES):
        legacy.warm()
        legacy.pin()
    table = OUT / tag
    table.mkdir(exist_ok=True, parents=True)
    confs = {m: cfg(m, **kw) for m in methods if m not in BASES}
    settings = dict(
        cpu=cpu,
        methods=list(methods),
        split=split,
        configs={k: asdict(v) for k, v in confs.items()},
        arguments=kw,
        count=count,
    )
    path = table / "config.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("settings changed")
    dump(path, settings)
    rows = []
    warm = False
    for j in range(0, count, 20):
        dest = table / f"batch_{j}.csv"
        if not dest.exists():
            result = []
            for i in range(j, min(j + 20, count)):
                sc, m = synth(split, i) if provider is None else provider(i)
                if not warm:
                    for cf in confs.values():
                        repair(None, sc, cf)
                    warm = True
                for meth in np.random.default_rng(i + 24110).permutation(methods):
                    if meth in BASES:
                        r, c = baseline(
                            None,
                            sc,
                            str(meth),
                            kw.get("cap", 35),
                            kw.get("steps", 8),
                            kw.get("quota", np.inf),
                        )
                    else:
                        r, c = repair(None, sc, confs[meth])
                    if provider is not None:
                        assert (c is not None) == bool(r["success"])
                        if c is not None:
                            assert (
                                r.get("audit_ms", 0.0) > 0.0
                                and not r.get("wrong")
                                and r["ms"] <= kw.get("cap", 35.0)
                            )
                            assert (
                                c.shape == (len(sc[2]), 6, 3) and np.isfinite(c).all()
                            )
                            r.update(
                                coef_sha=hashlib.sha256(
                                    c.tobytes() + sc[2].tobytes()
                                ).hexdigest()
                            )
                    result.append(
                        dict(
                            uid=f"{split}.{i}",
                            dataset=m["split"],
                            map=i,
                            name=sc[0],
                            seed=m["seed"],
                            method=str(meth),
                            **r,
                        )
                    )
            write(dest, result)
        rows.extend(read(dest))
        if j % 100 == 0:
            print(j, len(rows), flush=True)
    assert len(rows) == len(methods) * count
    write(OUT / (tag + ".csv"), rows)
    summary(rows)
    for (method,), a in group(rows, "method").items():
        print(
            method,
            sum(int(r["success"]) for r in a),
            np.mean([float(r["ms"]) for r in a]),
        )
    return rows


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[4:], sys.argv[2], int(sys.argv[3]))
