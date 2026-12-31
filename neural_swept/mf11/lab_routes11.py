"""Separate front-end comparison on the procedural solids, no filtering by algorithm."""

from lab11 import *
from front11 import replan
from route11 import multiroute


def full(tag, split, n, methods):
    pin()
    a = collection(split, n, False)
    shapes()
    directory = OUT / tag
    directory.mkdir(exist_ok=True)
    data = []
    for m, sc in a:
        dest = directory / (m["uid"] + ".csv")
        if not dest.exists():
            g, task, name, d = arena(split, m["map"])
            block_bad = (
                int(g.distances(partition(name)[0], sc[1][[0, -1]]).min() < SAFE)
                if sc is not None
                else 0
            )
            rows = []
            for method in np.random.default_rng(m["map"] + 980).permutation(methods):
                r = dict(
                    uid=m["uid"],
                    map=m["map"],
                    dataset=d,
                    method=method,
                    name=name,
                    front=m["front"],
                    fixed=block_bad,
                )
                if m["front"] == "endpoint":
                    r.update(reason="endpoint", success=0)
                elif method in ["locked", "expand"]:
                    r.update(multiroute(g, task, name, method, 500))
                else:
                    r.update(replan(g, task, name, method, 500))
                rows.append(r)
            write(dest, rows)
        data.extend(read(dest))
    write(OUT / (tag + ".csv"), data)
    for (k,), x in group(data, "method").items():
        good = [r for r in x if r["front"] != "endpoint"]
        b = [r for r in good if r.get("fixed") == "1"]
        print(
            k,
            len(good),
            sum(int(r["success"]) for r in good),
            "fixed",
            len(b),
            sum(int(r["success"]) for r in b),
            np.mean([float(r["ms"]) for r in good]),
            collections.Counter(r["reason"] for r in good),
        )


if __name__ == "__main__":
    full("lab_routes", "pilot", 300, ["locked", "expand", "turn"])
