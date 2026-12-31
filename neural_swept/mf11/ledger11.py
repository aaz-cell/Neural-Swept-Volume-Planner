"""Time both C++ and independent GEOS online. Keep the old full replay as a third veto."""

from exchange11 import plan
from run11 import *


def both(tag, split="all", methods=("fast_bridge", "fast_base")):
    cpu = pin()
    directory = OUT / tag
    directory.mkdir(exist_ok=True, parents=True)
    config = dict(
        cpu=cpu,
        methods=list(methods),
        split=split,
        cap=35,
        steps=8,
        checks=["casteljau", "hull_geos", "legacy_external"],
    )
    f = directory / "config.json"
    if f.exists():
        assert json.loads(f.read_text()) == config
    dump(f, config)
    ids = {
        x["uid"]
        for x in read(OUT / "frozen.csv")
        if x["front"] == "repair" and (split == "all" or int(x["dev"]))
    }
    out = []
    for idx, job in enumerate(old.spec()):
        if split == "dev" and job[0] == "barn" and job[1] % 5 != 2:
            continue
        path = directory / f"job_{idx}.csv"
        arrays = directory / f"accepted_{idx}.npz"
        if not path.exists() or not arrays.exists():
            g, entries = load(job)
            ok = {}
            v = []
            for m, sc in entries:
                if key(m) not in ids:
                    continue
                for method in np.random.default_rng(
                    idx * 100000 + int(m["id"]) + 11612
                ).permutation(methods):
                    z = {}
                    r, c = plan(g, sc, cfg(method), solution=z, second=True)
                    assert bool(z) == bool(r["success"])
                    if z:
                        label = f'{method}_{m["id"]}'
                        ok[label + "_c"] = z["coefficients"]
                        ok[label + "_t"] = z["durations"]
                        assert abs(z["durations"].sum() - sc[2].sum()) < 1e-8
                        assert (
                            r["dual_queries"] > 0
                            and r["audit_ms"] > 0
                            and r["lower"] >= SAFE
                            and r["area_lower"] >= SAFE
                        )
                        r.update(
                            record=label,
                            archive=arrays.name,
                            coef_sha=hashlib.sha256(
                                c.tobytes() + z["durations"].tobytes()
                            ).hexdigest(),
                        )
                    v.append(
                        dict(
                            method=method,
                            uid=key(m),
                            dataset=job[0],
                            map=job[1],
                            name=job[2],
                            **r,
                        )
                    )
            stream = io.BytesIO()
            np.savez_compressed(stream, **ok)
            atomic(arrays, stream.getvalue())
            write(path, v)
        out.extend(read(path))
        if idx % 50 == 0 or idx >= 300:
            print(idx, len(out), flush=True)
    assert len(out) == len(methods) * len(ids)
    write(OUT / (tag + ".csv"), out)
    summary(out)


def replay(tag):
    directory = OUT / tag
    rows = read(OUT / (tag + ".csv"))
    byfile = group([r for r in rows if int(r["success"])], "archive")
    passed = 0
    for (file,), v in byfile.items():
        with np.load(directory / file, allow_pickle=False) as values:
            assert len(values.files) == len(v) * 2
            for r in v:
                c = values[r["record"] + "_c"]
                t = values[r["record"] + "_t"]
                assert (
                    hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                    == r["coef_sha"]
                )
                assert c.shape == (len(t), 6, 3) and valid_dynamics(c, t)
                passed += 1
    print("archive integrity and dynamic consistency", tag, passed)


if __name__ == "__main__":
    both(sys.argv[1], sys.argv[2])
    replay(sys.argv[1])
