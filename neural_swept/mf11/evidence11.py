"""Check published local and whole-route claims in a new output folder.

Run via python3 -I. Uses only the Python standard library, the original
upstream static maps, the documented MF10 task IDs, the supplied CSVs
and the compressed statements. Certificates never enter the planner.
"""

from collections import Counter
from pathlib import Path
import argparse, gzip, json, runpy, subprocess, sys, time, zipfile

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "evidence11.json").read_text())
S = runpy.run_path(str(HERE / "scope11.py"))
read = S["readfile"]
digest = S["digest"]
require = S["require"]


def one(table, key, kind, proof):
    require(key in table and kind in ("window", "route"), "unknown key")
    require(
        not table[key][kind],
        "duplication or inconsistent evidence for " + str((key, kind)),
    )
    table[key][kind] = proof


def tests():
    o = {"a": dict(window="", route="")}
    one(o, "a", "route", "cut")
    one(o, "a", "window", "plan")
    for data in [
        ("b", "route", "plan"),
        ("a", "window", "fixed"),
        ("a", "route", "plan"),
        ("a", "first", "plan"),
    ]:
        try:
            one(o, *data)
        except ValueError:
            continue
        raise ValueError("missing contradiction test")
    return True


def join(o):
    area = o / "portable"
    doc = json.loads(gzip.decompress((area / "capsule_full.json.gz").read_bytes()))
    frozen = read(o / "frozen.csv")
    route = {r["uid"]: r for r in read(o / "bracket_audit.csv")}
    table = {
        r["uid"]: dict(
            uid=r["uid"],
            grid=r["dataset"] + "/" + r["map"],
            body=r["name"],
            front=r["front"],
            window="",
            route="",
            plan="",
            whole="",
        )
        for r in frozen
    }
    require(len(table) == 3850 and len(route) == 3295, "trial size")
    valid = {r["uid"] for r in frozen if r["front"] != "endpoint"}
    repair = {r["uid"] for r in frozen if r["front"] == "repair"}
    require(valid == set(route) and repair == set(doc["tasks"]), "scope keys")
    for source in ("scope", "cutset", "portals"):
        summary = json.loads((area / source / "summary.json").read_text())
        require(
            summary.get("manifest", summary.get("source")) == doc["source"],
            "different source " + source,
        )
        logs = read(area / source / "checks.csv")
        for v in logs:
            uid = v["uid"]
            require(
                all(v[k] == table[uid][k] for k in ["body", "grid"]),
                "body or grid changed",
            )
            if source == "scope":
                for k in ["route", "window"]:
                    if v[k] in ("fixed", "chain"):
                        require(
                            v[k + "_src"] or v[k + "_dst"] or v[k + "_ring"],
                            "missing witness",
                        )
                        one(table, uid, k, v[k])
            if source == "cutset" and v["observed"] == "cut":
                require(v["start"] != v["goal"], "cut has connected ends")
                one(table, uid, v["part"], "cut")
            if source == "portals" and int(v["excluded"]):
                require(
                    float(v["lower_m"]) > float(v["allowance_m"]),
                    "length did not exceed allowance",
                )
                one(table, uid, "window", "duration")
    inputs = read(area / "start" / "checks.csv")
    require(
        len(inputs) == len(valid) and {u["uid"] for u in inputs} == valid,
        "incomplete before-state evidence",
    )
    for u in inputs:
        state = table[u["uid"]]
        require(
            all(u[k] == state[k] for k in ["body", "front", "grid"]),
            "before-state metadata",
        )
        require(
            (
                u["status"] == "verified"
                if state["front"] == "direct"
                else u["status"] in ("verified", "knot", "interior")
            ),
            "unresolved before-state",
        )
    seen = set()
    for v in read(area / "full" / "checks.csv"):
        uid = v["uid"]
        ident = uid, v["sha"]
        require(
            v["status"] == "verified"
            and ident not in seen
            and v["sha"] in doc["tasks"][uid]["plans"],
            "window identity",
        )
        require(all(v[k] == table[uid][k] for k in ("body", "grid")), "window body")
        seen.add(ident)
        if v["sha"] == doc["tasks"][uid]["closure"][1]:
            one(table, uid, "window", "plan")
            table[uid]["plan"] = v["sha"]
    require(len(seen) == doc["unique"], "incomplete plan audit")
    for v in read(area / "routes" / "checks.csv"):
        uid = v["uid"]
        require(
            v["status"] == "verified" and route[uid]["coef_sha"] == v["sha"],
            "route identity",
        )
        require(all(v[k] == table[uid][k] for k in ("body", "grid")), "route body")
        one(table, uid, "route", "plan")
        table[uid]["whole"] = v["sha"]
    kinds = {
        "feasible": "plan",
        "verified": "plan",
        "fixed_endpoint": "fixed",
        "geometry_path": "cut",
        "nav_ball": "chain",
        "cspace": "cut",
        "duration": "duration",
    }
    statistics = Counter()
    for uid, x in table.items():
        if uid in valid:
            require(
                x["route"] == kinds[route[uid]["certificate"]],
                "whole proof absent " + uid,
            )
        else:
            require(x["route"] == "fixed", "no invalid endpoint proof")
        if uid in repair:
            require(
                x["window"] == kinds[doc["tasks"][uid]["closure"][0]],
                "missing splice " + uid,
            )
            statistics[x["window"] + "/" + x["route"]] += 1
        else:
            require(not x["window"], "spurious repair task")
    tally = dict(
        raw=len(table),
        valid=len(valid),
        windows=len(repair),
        window=Counter(r["window"] for r in table.values() if r["window"]),
        route_valid=Counter(table[k]["route"] for k in valid),
        invalid=len(table) - len(valid),
        reported_plans=len(seen),
        intersection=statistics,
    )
    out = area / "evidence"
    S["writefile"](out / "checks.csv", list(table.values()))
    (out / "summary.json").write_text(
        json.dumps(tally, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps(tally, sort_keys=True), flush=True)
    if (area / "components/checks.csv").is_file():
        runpy.run_path(str(HERE / "bridge_history11.py"))["pair"](o)


def write_locked(p, data):
    if p.exists():
        require(
            p.is_file() and not p.is_symlink() and p.read_bytes() == data,
            "changed input, choose another review directory " + str(p),
        )
    else:
        p.parent.mkdir(exist_ok=True, parents=True)
        temp = p.with_suffix(p.suffix + ".part")
        temp.write_bytes(data)
        temp.replace(p)


def verify(root, dest, raw, points, workers):
    require(
        root.resolve() != dest.resolve() and 1 <= workers <= 64,
        "choose separate replay directory and 1 to 64 workers",
    )
    dest.mkdir(exist_ok=True, parents=True)
    lock = dest / "inputs.json"
    require(
        lock.is_file() or not any(dest.iterdir()),
        "review folder must be empty or resumable",
    )
    check = {p: digest((HERE / p).read_bytes()) for p in SPEC["programs"]}
    inputs = {p: digest((root / p).read_bytes()) for p in SPEC["source"]}
    raw_names = {
        **S["POS"]["LOCK"]["raw"],
        **S["SPEC"]["scenario_hash"],
        **S["NAV"]["SPEC"]["archive"],
    }
    if not points.exists():
        with zipfile.ZipFile(points.parent / "mf10_report.zip") as z:
            index = z.read("results/mf10/points.csv")
    else:
        index = points.read_bytes()
    for name, h in raw_names.items():
        require(
            digest(index if name == "points.csv" else (raw / name).read_bytes()) == h,
            "source mismatch " + name,
        )
    write_locked(
        lock,
        json.dumps(
            dict(implementation=check, archives=raw_names, campaign=inputs),
            sort_keys=True,
            indent=2,
        ).encode(),
    )
    for p in inputs:
        write_locked(dest / p, (root / p).read_bytes())
    write_locked(dest / "points.csv", index)
    shared = ["--root", dest, "--raw", raw, "--table", dest / "points.csv"]
    for module, key, call in [
        ("scope", "scope", shared),
        ("start", "start", shared + ["--workers", workers]),
        ("temporal", "sampling", shared + ["--workers", workers]),
        ("alias", "alias_edge", shared),
        ("after", "after", shared + ["--workers", workers]),
        ("depthband", "components", shared + ["--workers", workers, "--components"]),
        ("cutset", "cutset", shared),
        ("portcheck", "portals", shared),
        (
            "verify_capsule",
            "full",
            [
                dest / "portable/capsule_full.json.gz",
                "--raw",
                raw,
                "--workers",
                workers,
                "--out",
                dest / "portable/full",
            ],
        ),
        ("wholecase", "routes", ["verify", *shared, "--workers", workers]),
    ]:
        mark = dest / (key + ".complete")
        checks = dest / "portable" / key

        def files():
            return [
                digest((checks / f).read_bytes())
                for f in ("checks.csv", "summary.json")
            ]

        if mark.exists():
            require(
                files() == json.loads(mark.read_text()),
                "review table changed since check",
            )
            print("reuse", key, flush=True)
            continue
        start = time.monotonic()
        argv = [sys.executable, "-I", "-u", str(HERE / (module + "11.py"))] + list(
            map(str, call)
        )
        subprocess.run(argv, check=True)
        write_locked(mark, json.dumps(files()).encode())
        print(key, round(time.monotonic() - start, 3), "s", flush=True)
    join(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["check", "join", "test"], nargs="?", default="check"
    )
    parser.add_argument("--root", type=Path, default=Path("results/mf11"))
    parser.add_argument("--out", type=Path, default=Path("results/mf11-checks"))
    parser.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    parser.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    parser.add_argument("--workers", type=int, default=1)
    arg = parser.parse_args()
    tests()
    if arg.action == "check":
        verify(arg.root, arg.out, arg.raw, arg.table, arg.workers)
    elif arg.action == "join":
        join(arg.root)
    else:
        print("key, scope and contradiction controls passed")
