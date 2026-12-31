"""Precommitted single-core independent transfer. No fitting uses these tasks."""

from slam11 import real_jobs, real_map, prepare_real
from confirm11 import shapes, jobs, generate, setup
from synthetic11 import synth
from run11 import *
from predict11 import params, MODEL
from pathlib import Path

D = Path(__file__).parent
PLAN = json.loads((D / "final11.json").read_text())


def scene_hash(sc):
    n, q, t, o = sc
    return hashlib.sha256(
        n.encode() + partition(n)[0].tobytes() + q.tobytes() + t.tobytes() + o.tobytes()
    ).hexdigest()


def prepare_scenarios(split):
    result = []
    for i in range(PLAN["split_counts"][split]):
        sc, m = synth(split, i)
        n, q, t, o = sc
        result.append(
            dict(
                uid=f"{split}.{i}",
                dataset=m["split"],
                index=i,
                seed=m["seed"],
                name=n,
                n=len(t),
                points=len(o),
                sha256=scene_hash(sc),
                unique=hashlib.sha256(
                    q.tobytes() + o.tobytes() + n.encode()
                ).hexdigest(),
                shape=hashlib.sha256(partition(n)[0].tobytes()).hexdigest(),
            )
        )
    return result


def lock():
    files = (
        [D / "final11.json", D / "experiments.json", OUT / "frozen.csv"]
        + list(MODEL.glob("band_*.npz"))
        + [OUT / (k + "_manifest.csv") for k in PLAN["public_manifest"]]
    )
    for split in PLAN["split_counts"]:
        p = OUT / (split + "_manifest.csv")
        r = prepare_scenarios(split)
        if p.exists():
            assert [x["sha256"] for x in read(p)] == [x["sha256"] for x in r]
        else:
            write(p, r)
        print(
            split,
            len(r),
            "unique initial conditions",
            len({x["unique"] for x in r}),
            flush=True,
        )
        files.append(p)
    groups = [
        {x["unique"] for x in read(p)}
        for p in [OUT / "band_data" / (k + ".csv") for k in ["train", "val"]]
        + [OUT / (s + "_manifest.csv") for s in PLAN["split_counts"]]
    ]
    for j, v in enumerate(groups):
        for prev in groups[:j]:
            assert not (v & prev)
    c = {str(p): sha(p) for p in files}
    f = OUT / "locked_inputs.json"
    if f.exists() and c != json.loads(f.read_text()):
        raise RuntimeError("Frozen weights or task lists changed")
    dump(f, c)
    print("locked", sha(f), flush=True)


def check_lock():
    for p, v in json.loads((OUT / "locked_inputs.json").read_text()).items():
        if sha(p) != v:
            raise RuntimeError("changed after freezing " + p)
    for p, v in json.loads((OUT / "frozen.json").read_text()).items():
        if sha(p) != v:
            raise RuntimeError("changed historical file " + p)


def startup(methods):
    cpu = pin()
    shapes()
    if set(methods) & set(BASES):
        legacy.warm()
        legacy.pin()
    for m in methods:
        if m.startswith("fast_policy"):
            params(int(m.split("-")[-1]))
    return cpu


def external(split, methods=None, tag=None, cap=35, steps=8, quota=np.inf):
    check_lock()
    if split not in PLAN["public_manifest"]:
        raise KeyError(split)
    if methods is None:
        methods = PLAN["independent_public" if split == "confirm" else "transfer"]
    if tag is None:
        tag = "eval_" + split
    cpu = startup(methods)
    table = OUT / tag
    table.mkdir(exist_ok=True, parents=True)
    confs = {
        m: cfg(m, steps=steps, cap=cap, quota=quota) for m in methods if m not in BASES
    }
    settings = dict(
        cpu=cpu,
        methods=list(methods),
        split=split,
        configs={k: asdict(v) for k, v in confs.items()},
        lock=sha(OUT / "locked_inputs.json"),
    )
    path = table / "config.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("incompatible configuration")
    dump(path, settings)
    manifest = {r["uid"]: r for r in read(OUT / (split + "_manifest.csv"))}
    expected = {k for k, r in manifest.items() if r["front"] == "repair"}
    rows = []
    warm = False
    for i, job in enumerate(real_jobs() if split == "ros2" else jobs(split)):
        part = table / f"job_{i}.csv"
        if not part.exists():
            d, f, n, res = job
            cases = prepare_real(job) if d == "ros2" else generate(job)
            g, _ = real_map(f) if d == "ros2" else setup(job)
            data = []
            for j, (m, sc) in enumerate(cases):
                v = manifest[m["uid"]]
                assert v["front"] == m["front"] and v["name"] == n
                if sc is None:
                    continue
                assert (
                    hashlib.sha256(
                        sc[1].tobytes() + sc[2].tobytes() + sc[3].tobytes()
                    ).hexdigest()
                    == v["sha256"]
                )
                if not warm:
                    for cf in confs.values():
                        repair(g, sc, cf)
                    warm = True
                for method in np.random.default_rng(115021 + i * 1000 + j).permutation(
                    methods
                ):
                    if method in BASES:
                        r, c = baseline(g, sc, str(method), cap, steps, quota)
                    else:
                        r, c = repair(g, sc, confs[method])
                    assert bool(r["success"]) == (c is not None)
                    if c is not None:
                        assert r["audit_ms"] > 0 and r["wrong"] == 0
                        r.update(coef_sha=hashlib.sha256(c.tobytes()).hexdigest())
                    data.append(
                        dict(
                            method=str(method),
                            dataset=d,
                            uid=m["uid"],
                            map=f,
                            name=n,
                            resolution=res,
                            **r,
                        )
                    )
            write(part, data)
        rows.extend(read(part))
        if i % 5 == 0:
            print(split, i, len(rows), flush=True)
    assert all(
        {r["uid"] for r in rows if r["method"] == m} == expected for m in methods
    )
    assert len(rows) == len(methods) * len(expected)
    write(OUT / (tag + ".csv"), rows)
    summary(rows)
    return rows


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "lock":
            lock()
        else:
            external(k)
