"""Cross-check additional witnesses without editing earlier acceptance records.

Key every comparison by (task, scope). The route and window can have identical
UIDs and completely different boundary conditions.
"""

from collections import Counter
import hashlib
import numpy as np
from protocol import OUT, read, write, dump, sha, pin, group
from closure11 import check
from retrospect11 import problems, book, folder


def additions():
    for label, scope in [
        ("witness", "window"),
        ("span", None),
        ("time_witnesses", "window"),
        ("bend", None),
        ("elbow", "route"),
        ("support", "route"),
    ]:
        path = folder / (label + ".csv")
        if label in ("elbow", "support") and not path.exists():
            continue
        for r in read(path):
            if not r.get("file"):
                continue
            if label in ("witness", "span"):
                assert int(r["constructed"])
            else:
                assert r["reason"] == "verified"
            stage = label
            if label == "bend":
                stage += r["enabled"]
            if label == "span":
                stage += r["wide"]
            yield dict(
                stage=stage,
                uid=r["uid"],
                kind=scope or r["kind"],
                file=r["file"],
                checksum=r.get("archive_sha") or r.get("sha"),
                hash=r.get("hash"),
            )


def check_all():
    pin()
    files = group(list(additions()), "uid", "kind")
    prior = read(book)
    key = lambda row: (row["uid"], row["kind"])
    pending = {key(r) for r in prior if r["state"] == "unknown"}
    assert set(files) <= pending
    extra = []
    seen = {}
    for i, g, items in problems():
        for v, e, sc in items:
            z = key(v)
            pending.remove(z)
            for rec in files.pop(z, []):
                f = folder / rec["file"]
                assert f.parent == folder and sha(f) == rec["checksum"]
                with np.load(f, allow_pickle=False) as raw:
                    c, t = raw["c"], raw["t"]
                    sig = hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                    assert not rec["hash"] or sig == rec["hash"]
                    task = sc
                    wind = 0
                    if v["kind"] == "route":
                        # Route goals are SE(2) poses; windows retain the given yaw lift.
                        end = e.copy()
                        yaw = np.polyval(c[-1, ::-1, 2], t[-1])
                        wind = round((yaw - e[-1, 2]) / (2 * np.pi))
                        end[-1, 2] += wind * 2 * np.pi
                        task = (v["name"], end, t, np.empty((0, 2)))
                    ok, detail = check(g, task, c, t)
                    assert ok, (rec, detail)
                    rec.update(detail, hash=sig, winding=wind)
                rec["first"] = int(z not in seen)
                seen.setdefault(z, rec)
                extra.append(rec)
    assert not pending and not files
    write(folder / "audits.csv", extra)
    review = []
    for v in prior:
        z = key(v)
        a = seen.get(z)
        review.append(
            dict(
                **v,
                capability="constructed" if a else v["state"],
                post_stage=a["stage"] if a else "",
                post_hash=a["hash"] if a else ""
            )
        )
    assert len(prior) == len({key(row) for row in review})
    write(folder / "adjudication.csv", review)
    rows = []
    for (fresh, kind), part in group(review, "fresh", "kind").items():
        count = Counter(x["capability"] for x in part)
        rows.append(
            dict(
                fresh=fresh,
                kind=kind,
                n=len(part),
                **count,
                extra=sum(bool(x["post_stage"]) for x in part),
                initially_constructed=sum(x["state"] == "constructed" for x in part)
            )
        )
    write(folder / "ceilings.csv", rows)
    print(
        "verified",
        len(extra),
        "new",
        len(seen),
        "first",
        Counter(a["stage"] for a in seen.values()),
        rows,
    )
    dump(
        folder / "integrity.json",
        {
            "reference": sha(book),
            "additional": sha(folder / "audits.csv"),
            "combined": sha(folder / "adjudication.csv"),
            "mode": "post hoc only; never changes time or success fields",
        },
    )


if __name__ == "__main__":
    check_all()
