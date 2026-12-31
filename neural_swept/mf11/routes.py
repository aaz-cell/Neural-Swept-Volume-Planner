from route11 import *


def run(tag, methods, split="dev", cap=500):
    cpu = pin()
    rows = []
    directory = OUT / tag
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "settings.json"
    params = dict(
        methods=methods,
        split=split,
        cap=cap,
        cpu=cpu,
        audit=os.getenv("FULL_AUDIT", "hull"),
    )
    if path.exists():
        assert json.loads(path.read_text()) == params
    dump(path, params)
    for idx, job in enumerate(old.spec()):
        d, f, name = job
        if split == "dev" and d == "barn" and f % 5 != 2:
            continue
        if split == "smoke" and idx not in [2, 7, 12, 300, 310, 320, 330, 335]:
            continue
        dest = directory / f"map_{idx}.csv"
        if not dest.exists():
            g, tasks = prepare(job)
            a = original(job)
            v = []
            for i, ((m, sc), task) in enumerate(zip(a, tasks)):
                assert task[0] == m["id"]
                if (
                    split != "all"
                    and d != "barn"
                    and i % (5 if d == "nav" else 10) != 2
                ):
                    continue
                for method in np.random.default_rng(idx * 100 + i + 217).permutation(
                    methods
                ):
                    r = dict(
                        uid=key(m),
                        dataset=d,
                        map=f,
                        name=name,
                        front=m["front"],
                        method=method,
                    )
                    if m["front"] not in ["repair", "direct"]:
                        r.update(success=0, reason=m["front"])
                    elif method in ("locked", "patch", "expand"):
                        rec = {}
                        r.update(multiroute(g, task, name, method, cap, rec))
                        if sc is not None:
                            h = rec["chunks"][m["block"]]
                            assert np.array_equal(
                                sc[1], rec["q"][h[0] : h[-1] + 2]
                            ) and np.array_equal(
                                coeff(sc[1], sc[2]), rec["initial"][h]
                            ), key(
                                m
                            )
                        assert (m["front"] == "direct") == bool(r["direct"]), (
                            key(m),
                            r["direct"],
                            m["front"],
                        )
                    else:
                        from front11 import replan

                        r.update(replan(g, task, name, method, cap))
                    v.append(r)
            write(dest, v)
        rows.extend(read(dest))
        if idx % 25 == 2 or idx > 299:
            print(idx, len(rows), flush=True)
    write(OUT / (tag + ".csv"), rows)
    for (d, m), a in group(
        [r for r in rows if r["front"] in ("repair", "direct")], "dataset", "method"
    ).items():
        print(
            d,
            m,
            len(a),
            sum(int(r["success"]) for r in a),
            round(np.mean([float(r["ms"]) for r in a]), 2),
            collections.Counter(r["reason"] for r in a),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[4:], sys.argv[2], int(sys.argv[3]))
