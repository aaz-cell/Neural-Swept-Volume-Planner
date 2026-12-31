"""Cost study. Paired, no leakage from rejected branches to online selection."""

from decision11 import *
import challenge11 as independent
from solid_data11 import arena, collection
from frozen_base import baseline
from run11 import summary
from trial11 import check_lock, scene_hash


def batches(split):
    if split in ("holdout", "transfer", "pilot", "val"):
        independent.register()
        data = collection(
            split,
            (
                CONTROL[split][1]
                if split not in ("pilot", "val")
                else (300 if split == "pilot" else 1800)
            ),
            False,
        )
        for j in range(0, len(data), 20):

            def cases(parts):
                for m, sc in parts:
                    if sc is not None:
                        g, *_ = arena(split, m["map"])
                        yield g, m, sc

            yield j, cases(data[j : j + 20])
    elif split == "challenge":
        manifest = {r["uid"]: r for r in read(OUT / "risk_data" / "challenge.csv")}
        for j, job in enumerate(independent.outline_jobs()):

            def cases(job):
                g, _ = independent.setup(job)
                for m, sc in independent.collection(job):
                    if sc is not None:
                        assert scene_hash(sc) == manifest[m["uid"]]["sha"]
                        yield g, m, sc

            yield j, cases(job)
    elif split in ("original", "dev"):
        check_lock()
        ids = {
            v["uid"]
            for v in read(OUT / "frozen.csv")
            if v["front"] == "repair" and (split == "original" or v["dev"] == "1")
        }
        for j, job in enumerate(old.spec()):
            if split == "dev" and job[0] == "barn" and job[1] % 5 != 2:
                continue

            def cases(job):
                g, parts = load(job)
                for m, sc in parts:
                    if key(m) in ids:
                        yield g, dict(m, uid=key(m)), sc

            yield j, cases(job)
    else:
        raise KeyError(split)


def run(k, split, methods=None, cap=35.0):
    cpu = pin()
    independent.register()
    path = OUT / "risk_data" / "challenge.json"
    if split not in ("pilot", "val"):
        for file, digest in json.loads(path.read_text())["hashes"].items():
            assert sha(file) == digest, file
    if methods is None:
        methods = CONTROL["methods"].copy()
        if split == "challenge":
            methods += ["B2", "B5", "C6"]
    if set(BASES) & set(methods):
        legacy.warm()
        legacy.pin()
    for kind in methods:
        if kind not in BASES:
            policy(kind)
    out = OUT / k
    out.mkdir(exist_ok=True, parents=True)
    params = dict(
        cpu=cpu,
        methods=methods,
        split=split,
        cap=cap,
        policy=sha(MODEL / "decision.json"),
    )
    if (out / "config.json").exists():
        assert json.loads((out / "config.json").read_text()) == params
    dump(out / "config.json", params)
    rows = []
    loaded = False
    for i, cases in batches(split):
        p = out / f"{i}.csv"
        if not p.exists():
            chunk = []
            for j, (g, m, sc) in enumerate(cases):
                if not loaded:
                    for method in methods:
                        if method not in BASES:
                            execute(g, sc, method, cap)
                    loaded = True
                for k0 in np.random.default_rng(11000017 + 1000 * i + j).permutation(
                    methods
                ):
                    kind = str(k0)
                    if kind in BASES:
                        r, c = baseline(g, sc, kind, cap)
                    else:
                        r, c = execute(g, sc, kind, cap)
                    assert (c is not None) == bool(r["success"])
                    if c is not None:
                        r["sha"] = hashlib.sha256(c.tobytes()).hexdigest()
                        assert r["wrong"] == 0 and r["audit_ms"] > 0
                    chunk.append(
                        dict(
                            method=kind,
                            uid=m["uid"],
                            dataset=m["dataset"],
                            map=m["map"],
                            name=m["name"],
                            **r,
                        )
                    )
            write(p, chunk)
        rows.extend(read(p))
        if i % 10 == 0:
            print(i, len(rows), flush=True)
    assert len(rows) == len({r["uid"] for r in rows}) * len(methods)
    for _, group_ in group(rows, "uid").items():
        successes = {
            r["sha"] for r in group_ if r["success"] == "1" and r["method"] not in BASES
        }
        assert len(successes) <= 1, "stopping must never change successful trajectory"
    write(OUT / (k + ".csv"), rows)
    for (m,), v in group(rows, "method").items():
        mean = lambda field: np.mean([float(r.get(field) or 0) for r in v])
        print(
            m,
            len(v),
            sum(int(r["success"]) for r in v),
            sum(int(r.get("handoff") or 0) for r in v),
            *[
                round(mean(k1), 3)
                for k1 in ["ms", "queries", "decision_ms", "nn_ms", "audit_ms"]
            ],
        )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run("risk_" + split, split)
