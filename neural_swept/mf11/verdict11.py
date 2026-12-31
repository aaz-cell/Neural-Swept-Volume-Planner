"""One row per frozen window. Offline evidence cannot change the online score."""

from protocol import *
from residual11 import negative


def maps(path):
    return read(OUT / (path + ".csv"))


def subset(tag, where):
    return {r["uid"] for r in maps(tag) if where(r)}


def classify():
    flags = {}

    def put(tag, records):
        for x in records:
            flags.setdefault(x, tag)

    fixed = subset("frozen", lambda r: r["endpoint_bad"] == "1")
    nav = subset("portal_nav", lambda r: r["portal_code"] == "0")
    neg = negative() - fixed - nav
    assert not (nav & fixed)
    for tag in ("outer_wall", "outer_refine"):
        assert neg == subset(tag, lambda r: r["local"] == "1")
    put("fixed_endpoint", fixed)
    put("nav_ball", nav)
    put("geometry_path", neg)
    # Require agreement at both cover scales for the duration refinement.
    necessary = [
        subset(t, lambda r: r["incompatible"] == "1" and r["bins"] == "6")
        for t in ["kin_bound_24_128", "kin_bound_48_256"]
    ]
    time_bad = set.intersection(*necessary)
    put("duration", time_bad)
    solutions = {}
    for source in [
        "local_original",
        "memo_original",
        "cert_original",
        "dual_full",
        "margin_original",
        "cross_original",
        "clock_original",
        "parity_original",
        "baseline",
        "regression",
        "extra_original",
    ]:
        if not (OUT / (source + ".csv")).exists():
            continue
        for r in maps(source):
            if int(r["success"]):
                assert r["uid"] not in flags, (source, r)
                solutions.setdefault(r["uid"], source + "/" + r["method"])
    for tag in ("within", "span", "ramp", "overlap"):
        for i, r in enumerate(maps(tag)):
            if r["status"] == "proved":
                assert r["uid"] not in flags, (tag, r)
                solutions.setdefault(r["uid"], f"offline/{tag}/{i}")
    for sub in ["splines", "cord"]:
        for path in (OUT / sub).glob("*.csv"):
            if path.name.endswith("_seed.csv"):
                continue
            if not any(r.get("status") == "certified" for r in read(path)):
                continue
            uid = next(
                r["uid"] for r in maps("within_summary") if r["uid"] + "_" in path.name
            )
            assert uid not in flags and path.with_suffix(".npz").is_file()
            solutions.setdefault(uid, "offline/" + path.name)
    methods = [
        ("local_original", "screen"),
        ("memo_original", "memo"),
        ("cert_original", "dual_memo"),
    ]
    online = {
        k: {r["uid"]: r for r in maps(tag) if r["method"] == k}
        for tag, k in methods
        if (OUT / (tag + ".csv")).exists()
    }
    for tag in ("clock_original", "parity_original"):
        if (OUT / (tag + ".csv")).exists():
            online[tag] = {r["uid"]: r for r in maps(tag) if r["method"] == "memo"}
    data = []
    for x in maps("frozen"):
        if x["front"] != "repair":
            continue
        u = x["uid"]
        v = dict(
            uid=u,
            dataset=x["dataset"],
            name=x["name"],
            map=x["map"],
            negative=flags.get(u, ""),
            witness=solutions.get(u, ""),
            unknown=int(u not in flags and u not in solutions),
        )
        for k, w in online.items():
            v[k] = int(w[u]["success"])
            v[k + "_reason"] = w[u]["reason"]
        data.append(v)
    assert len(data) == len({v["uid"] for v in data}) == 3050
    out = []
    for ds, rows in [("all", data)] + [
        (d[0], rows) for d, rows in group(data, "dataset").items()
    ]:
        count = collections.Counter(r["negative"] for r in rows)
        obs = sum(bool(r["witness"]) for r in rows)
        unknown = sum(int(r["unknown"]) for r in rows)
        upper = count.pop("", 0)
        assert obs + unknown == upper
        out.append(
            dict(
                dataset=ds,
                n=len(rows),
                positive=obs,
                unknown=unknown,
                outer_upper=upper + count["duration"],
                duration_upper=upper,
                **count,
                **{k: sum(r[k] for r in rows) for k in online},
            )
        )
    print("window evidence", out[0], flush=True)
    write(OUT / "window_audit.csv", data)
    write(OUT / "tables/window_bracket.csv", out)


if __name__ == "__main__":
    classify()
