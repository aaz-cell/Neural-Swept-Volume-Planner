"""Costed paired proposals on separate procedural solid arenas only."""

from solid_data11 import *
from run11 import *


def compute(tag, split, n, methods, cap=35, steps=8):
    cpu = pin()
    directory = OUT / tag
    directory.mkdir(parents=True, exist_ok=True)
    settings = dict(cpu=cpu, methods=methods, split=split, n=n, cap=cap, steps=steps)
    if (directory / "config.json").exists():
        assert json.loads((directory / "config.json").read_text()) == settings
    dump(directory / "config.json", settings)
    if set(methods) & set(BASES):
        legacy.warm()
        legacy.pin()
    results = []
    for g, m, sc in samples(split, n):
        f = directory / (m["uid"] + ".csv")
        if not f.exists():
            a = []
            for key_ in np.random.default_rng(m["map"] + 773).permutation(methods):
                if key_ in BASES:
                    r, c = baseline(g, sc, str(key_), cap, steps)
                elif key_.startswith("leaf_"):
                    from collector11 import exchange

                    r, c = exchange(g, sc, key_, steps, cap)
                else:
                    r, c = repair(g, sc, cfg(key_, cap=cap, steps=steps))
                a.append(
                    dict(
                        method=key_,
                        uid=m["uid"],
                        dataset=m["dataset"],
                        map=m["map"],
                        name=m["name"],
                        **r
                    )
                )
            write(f, a)
        results += read(f)
        if m["map"] % 100 == 0:
            print(m["map"], len(results), flush=True)
    write(OUT / (tag + ".csv"), results)
    summary(results)
    for (k,), v in sorted(group(results, "method").items()):
        print(
            k,
            len(v),
            sum(int(r["success"]) for r in v),
            *[
                round(np.mean([float(r[s]) for r in v]), 3)
                for s in ("ms", "queries", "steps", "audit_ms")
            ]
        )


if __name__ == "__main__":
    compute(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:])
