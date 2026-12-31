"""Fetch or check the hash-locked upstream static inputs for the proof kit.

No unpacking and no write to an already existing archive. Run from the root.
"""

from pathlib import Path
import argparse, hashlib, json, runpy, tempfile, urllib.request

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "scope11.py"))
EXPECTED = {
    **S["POS"]["LOCK"]["raw"],
    **S["SPEC"]["scenario_hash"],
    **S["NAV"]["SPEC"]["archive"],
}
require = S["require"]


def retrieve(out, entry):
    name = entry["file"]
    with tempfile.NamedTemporaryFile(dir=out, prefix=name + ".", delete=False) as f:
        temp = Path(f.name)
        try:
            with urllib.request.urlopen(entry["url"], timeout=120) as r:
                data = r.read(entry["size"] + 1)
            require(
                len(data) == entry["size"]
                and hashlib.sha256(data).hexdigest() == EXPECTED[name],
                "source changed or incomplete " + name,
            )
            f.write(data)
            f.flush()
            (out / name).hardlink_to(temp)
        finally:
            temp.unlink(missing_ok=True)


def validate(raw, table, offline):
    catalog = json.loads((HERE.parent / "mf10" / "sources.json").read_text())
    require(
        {r["file"]: r["sha256"] for r in catalog}
        == {k: v for k, v in EXPECTED.items() if k != "points.csv"},
        "source manifest changed",
    )
    require(
        hashlib.sha256(table.read_bytes()).hexdigest() == EXPECTED["points.csv"],
        "wrong frozen endpoint table",
    )
    if not offline:
        raw.mkdir(parents=True, exist_ok=True)
    problems = []
    for source in catalog:
        key = source["file"]
        p = raw / key
        try:
            if not offline and not p.exists():
                retrieve(raw, source)
            require(
                p.stat().st_size == source["size"]
                and hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED[key],
                "digest or size differs. Use another input directory for a different version",
            )
            print(key, "ok", flush=True)
        except (OSError, ValueError) as err:
            problems.append((source["url"], str(err)))
    if problems:
        raise SystemExit("\n".join(" ".join(t) for t in problems))
    print("All 11 files and the MF10 endpoint table match.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    parser.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    validate(args.raw, args.table, args.offline)
