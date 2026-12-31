"""New endpoints, same map families and footprint cross. No re-selection."""

import json, sys
from pathlib import Path
import junction11 as j
import boxtrial11 as trial

root = j.OUT / "junction3"
config = Path(__file__).with_suffix(".json")
spec = json.loads(config.read_text())
if j.sha(j.config) != spec["protocol"]:
    raise RuntimeError("changed junction design")


def stream():
    yield from j.stream(root, config, 3)


def freeze():
    j.freeze(root, config, 3)

    def pairs(path):
        rows = j.read(path / "tasks.csv")
        mapping = {(r["map"], *sorted([r["src"], r["dst"]])) for r in rows}
        assert len(mapping) * len(j.design["names"]) == len(rows)
        return mapping

    assert not pairs(root).intersection(pairs(j.root))
    for entry in j.maps():
        m = entry["file"]
        q = []
        for rows in (j.maps2.read_grid(m)[1], j.queries(m)[1], j.queries(m, 3)[1]):
            pairs_here = {tuple(sorted((tuple(a), tuple(b)))) for _, a, b, _ in rows}
            assert all(pairs_here.isdisjoint(old) for old in q)
            q.append(pairs_here)


def spec_for_run():
    return dict(
        spec, population=sum(r["front"] == "repair" for r in j.read(root / "tasks.csv"))
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "freeze":
            freeze()
        elif arg == "run":
            trial.run(spec_for_run(), stream, "junction3")
        elif arg == "report":
            trial.report(spec_for_run())
        else:
            raise ValueError(arg)
