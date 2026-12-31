"""Frozen local fallback test. Every method has its own, single 35 ms clock."""

from terminal11 import *
from terminal_data11 import public_jobs, public_job, setup, register
from frozen_base import baseline
from trial11 import startup, check_lock


def stream(split):
    if split == "test":
        for k, seed, n in PREF["test"]:
            a = ds.collection(k, n, False)
            for j in range(0, len(a), 24):

                def samples_(v):
                    for m, sc in v:
                        if sc is not None:
                            yield ds.arena(k, m["map"])[0], m, sc

                yield j // 24, samples_(a[j : j + 24])
    elif split == "public":
        for i, job in enumerate(public_jobs()):
            g, _ = setup(job)
            yield i, ((g, m, sc) for m, sc in public_job(job) if sc is not None)
    elif split == "pilot":
        a = ds.collection(split, 300, False)
        for j in range(0, len(a), 24):

            def pilot_(v):
                for m, sc in v:
                    if sc is not None:
                        yield ds.arena("pilot", m["map"])[0], m, sc

            yield j // 24, pilot_(a[j : j + 24])
    else:
        raise KeyError(split)


def run(split):
    set_seeds()
    check_lock()
    register()
    for p, h in json.loads((ROOT / "lock.json").read_text()).items():
        assert sha(p) == h
    methods = list(PREF["methods"])
    if split == "public":
        methods += ["B2", "B5", "C6"]
    expected = (
        None
        if split == "pilot"
        else {
            r["uid"]: r for r in read(ROOT / (split + ".csv")) if r["front"] == "repair"
        }
    )
    cpu = startup(methods)
    for seed in PREF["seeds"]:
        params(seed)
    tuning()
    tag = "late_" + split
    root = OUT / tag
    f = root / "config.json"
    opts = dict(
        cap=35.0, cpu=cpu, split=split, locked=sha(ROOT / "lock.json"), methods=methods
    )
    if f.exists():
        assert json.loads(f.read_text()) == opts
    dump(f, opts)
    rows = []
    count = 0
    warmup = False
    for i, batch in stream(split):
        path = root / f"{i}.csv"
        if not path.exists():
            out = []
            for j, (g, m, sc) in enumerate(batch):
                if expected is not None:
                    assert scene_hash(sc) == expected[m["uid"]]["input_sha"]
                if not warmup:
                    for k in methods:
                        if k not in BASES:
                            execute(g, sc, k)
                    warmup = True
                for k0 in np.random.default_rng(17114 + i * 100 + j).permutation(
                    methods
                ):
                    k = str(k0)
                    if k in BASES:
                        r, c = baseline(g, sc, k)
                    else:
                        r, c = execute(g, sc, k)
                    assert (c is not None) == bool(r["success"])
                    if c is not None:
                        assert r["audit_ms"] > 0 and r["ms"] <= 35.0
                        if k not in BASES:
                            assert min(r["area_lower"], r["lower"]) >= SAFE
                        r["coef_sha"] = hashlib.sha256(c.tobytes()).hexdigest()
                    out.append(
                        dict(
                            uid=m["uid"],
                            name=m["name"],
                            dataset=m["dataset"],
                            map=m["map"],
                            method=k,
                            **r,
                        )
                    )
            write(path, out)
        rows += read(path)
        if i % 5 == 0:
            print(i, len(rows), flush=True)
    by = group(rows, "uid")
    if expected is not None:
        assert set(k[0] for k in by) == set(expected)
    for uid, v in by.items():
        assert len(v) == len(set(r["method"] for r in v)) == len(methods)
        # Shared successful decisions must return the same trajectory.
        for _, grp in group(
            [r for r in v if int(r["success"]) and r["method"] not in BASES], "choice"
        ).items():
            assert len({e["coef_sha"] for e in grp}) == 1
    write(OUT / (tag + ".csv"), rows)
    for (m,), v in group(rows, "method").items():
        print(
            m,
            len(v),
            sum(int(r["success"]) for r in v),
            np.mean([float(r["ms"]) for r in v]),
            np.mean([float(r["queries"]) for r in v]),
            collections.Counter(r.get("choice") for r in v),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1])
