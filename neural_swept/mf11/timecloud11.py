"""Compare *initial* time and spatial observability, not solver success."""

from collections import Counter
from pathlib import Path
import hashlib, json
import numpy as np
from protocol import OUT, old, key, original, read, write, group, coeff, sha, dump
from repair11 import points

T = json.loads(Path(__file__).with_name("temporal11.json").read_text())
BASE = OUT / "tables/before"


def measure():
    x = {r["uid"]: r for r in read(OUT / "portable/sampling/checks.csv")}
    fixed = {r["uid"]: r for r in read(OUT / "frozen.csv")}
    results = []
    for job in old.spec():
        for m, sc in original(job):
            uid = key(m)
            if sc is None:
                continue
            name, q, t, o = sc
            r = x.pop(uid)
            assert (
                hashlib.sha256(
                    name.encode() + q.tobytes() + t.tobytes() + o.tobytes()
                ).hexdigest()
                == fixed[uid]["init_sha"]
            )
            passed, n = points(sc, coeff(q, t))
            assert int(r["maybe"]) < 0 and (int(r["first"]) >= 0) == (
                r["origin"] != "verified"
            )
            results.append(
                dict(
                    r,
                    map=str(m["map"]),
                    name=name,
                    g5=int(passed),
                    queries=n,
                    proxy_size=len(o),
                )
            )
    assert not x and len(results) == 3050
    out = []
    for ds, m in [("all", results)] + [
        (p[0], a) for p, a in group(results, "dataset").items()
    ]:
        invalid = [r for r in m if r["origin"] != "verified"]
        for k in range(T["max_power"] + 1):
            n = len(invalid)
            ok = sum(1 for r in invalid if int(r["first"]) <= k)
            missed = sum(int(r["g5"]) for r in invalid)
            overlap = sum(int(r["g5"]) for r in invalid if int(r["first"]) > k)
            out.append(
                dict(
                    dataset=ds,
                    divisions=1 << k,
                    n=len(m),
                    violations=n,
                    sampled_witness=ok,
                    time_miss=n - ok,
                    point_pass_on_violation=missed,
                    both_miss=overlap,
                    temporal_only_miss=n - ok - overlap,
                    spatial_only_miss=missed - overlap,
                    g5_pass=sum(int(r["g5"]) for r in m),
                    point_queries=sum(r["queries"] for r in m),
                )
            )
    write(BASE / "timecloud.csv", results)
    write(BASE / "sampling.csv", out)
    dump(
        BASE / "sampling.json",
        dict(
            settings=T,
            source=sha(OUT / "portable/sampling/checks.csv"),
            pairs=sha(BASE / "timecloud.csv"),
        ),
    )
    print(Counter((a["origin"], a["g5"]) for a in results))
    print(
        [r for r in out if r["dataset"] == "all" and r["divisions"] in (1, 8, 64, 256)]
    )


if __name__ == "__main__":
    measure()
