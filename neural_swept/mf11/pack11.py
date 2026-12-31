"""Build a deterministic, source-only reader kit and separate numerical supplements.

Run from the repository root after "full" (including verify_book11.py). No maps,
third-party binaries, Python object caches, home files or ROS files are bundled.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile


def plain(root, paths):
    base = root.resolve()
    for p in sorted(paths):
        if p.is_file() and not p.is_symlink():
            relative = p.relative_to(root)
            if p.resolve() != base / relative:
                raise ValueError("symlinked directory in release")
            if any(part.startswith(".") for part in relative.parts):
                continue
            yield p, relative


def reader(o):
    yield Path("neural_swept/mf10/sources.json"), Path("neural_swept/mf10/sources.json")
    yield Path("results/mf10/points.csv"), Path(
        os.getenv("MF11_INDEX", "results/mf10")
    ) / "points.csv"
    folder = Path("neural_swept/mf11")
    publication = Path("output/pdf/mf11-report.pdf")
    if publication.is_file() and not publication.is_symlink():
        yield publication, publication
    for p, rel in plain(folder, folder.glob("*")):
        if p.suffix in (
            ".cpp",
            ".py",
            ".sh",
            ".hpp",
            ".json",
            ".txt",
            ".html",
            ".cjs",
            ".md",
        ):
            yield folder / rel, p
    for p, rel in plain(Path("docs"), Path("docs").glob("mf11*.md")):
        yield Path("docs") / rel, p
    weight = Path(os.getenv("MF11_MODEL", "models/mf11"))
    for p, rel in plain(weight, weight.glob("*")):
        if p.suffix in (".json", ".npz"):
            yield Path("models/mf11") / rel, p
    base = Path("results/mf11")
    files = [o / "mf11.html"] + list(o.glob("*.json")) + list(o.glob("tables/*.*"))
    files += list(o.glob("versions/*/manifest.json"))
    files.extend(sorted((o / "portable").glob("capsule_*.json.gz")))
    files.extend(sorted((o / "portable").glob("*/summary.json")))
    files.extend(
        [
            o / "frozen.csv",
            o / "bracket_audit.csv",
            o / "portable/evidence/checks.csv",
            o / "portable/mf10_front.csv",
            o / "portable/start/checks.csv",
            o / "portable/after/checks.csv",
            o / "portable/mf10_public.csv.gz",
            o / "portable/alias_edge/checks.csv",
            o / "portable/components/checks.csv",
            o / "portable/transition/checks.csv",
        ]
    )
    for folder in ("figures", "changes", "cases"):
        files.extend((o / folder).rglob("*.*"))
    for prefix in (
        "bins_",
        "pages_",
        "bands_",
        "cornerlinks_",
        "pull_",
        "bonn",
        "factor_",
        "guard_",
        "phase_",
        "angular_",
        "order",
        "reserve_",
        "laser",
        "provenance",
        "activegraph",
        "shellgraph",
        "ipa",
        "linkbook",
        "interior",
        "primitive",
    ):
        files += list((o / "tables").glob(prefix + "*/*.csv"))
    for sub in (
        "bins",
        "ipa",
        "bonn",
        "laserhold",
        "caliper",
        "slit",
        "strand",
        "tables/ipa",
        "tables/linkbook",
        "even5",
        "tables/before",
        "tables/exposure",
        "tables/after",
    ):
        files.extend((o / sub).glob("*.json"))
        files.extend((o / sub).glob("*.csv"))
    for key in (
        "allroute_original",
        "boundroute_original",
        "route_total",
        "oneclock_original",
        "uniform_original",
        "uniform_boxes",
        "uniform_chords",
        "historic_6100",
        "maps2_window_fresh",
        "maps2_route_fresh",
        "wave_original",
        "junction_window",
        "junction_capacity",
        "junction_boxes",
        "junction_fresh",
        "reference_original",
        "reference_nondev",
        "controlled_original",
        "reference_even4",
        "controlled_even4",
        "reference_dev",
        "controlled_dev",
        "capacity_original",
        "capacity_even4",
        "subcover_original",
        "subcover_even4",
        "subcover_dev",
        "reserve_dev",
        "reserve_even5",
        "reserve_original",
        "reserve_history",
        "referral_original",
        "referral_even4",
        "referral_dev",
        "jointcover_original",
        "jointcover_even4",
        "jointcover_dev",
        "jointcover_ros2",
        "parity_original",
        "common_original",
        "eval_independent",
        "eval_shapes",
        "cross_original",
        "risk_holdout",
        "risk_transfer",
        "risk_challenge",
        "risk_original",
        "resource_k4",
        "resource_k8",
        "resource_k16",
        "resource_q300",
        "resource_q1000",
        "resource_timed",
    ):
        files += list((o / "tables" / key).glob("*.csv"))
    for p, rel in plain(o, set(files)):
        if p.suffix in (
            ".csv",
            ".json",
            ".svg",
            ".pdf",
            ".png",
            ".gif",
            ".patch",
            ".html",
            ".gz",
        ):
            yield base / rel, p


def records(o):
    files = list(o.glob("*.csv")) + list(o.glob("*/paired.json"))
    files.extend((o / "portable").glob("*/checks.csv"))
    files.extend((o / "portable").glob("*/binding.json"))
    files.extend((o / "diagnostics" / "reference").glob("*.*"))
    for folder in (
        "bins",
        "ipa",
        "interior",
        "primitive",
        "bonn",
        "laserhold",
        "caliper",
        "yawcase",
        "slit",
        "strand",
        "weave",
        "extension",
        "tether",
        "spliceproof",
        "pulse",
        "charge",
    ):
        for pattern in ("*.csv", "*.json"):
            files.extend((o / folder).rglob(pattern))
    for folder in (
        "tables",
        "replication",
        "dyadic_axial",
        "dyadic",
        "profile",
        "logs",
        "portability",
    ):
        files.extend((o / folder).rglob("*.*"))
    for folder in (
        "bonn",
        "maps2",
        "maps2_late",
        "junction",
        "junction3",
        "junction_boxes",
        "junction_fresh",
        "even4",
        "even5",
        "sealed",
        "solids",
        "city",
        "transfer",
        "risk_data",
        "late",
        "progress",
        "band_data",
        "detours",
        "quality",
        "confirm_inputs",
        "bracket_inputs",
        "cones",
    ):
        files.extend((o / folder).glob("*.*"))
    if (o / "models").exists():
        files += list((o / "models").glob("*.csv"))
    files += list(o.glob("versions/*/manifest.json"))
    for p, rel in plain(o, set(files)):
        if p.suffix not in (".csv", ".json", ".log", ".txt", ".sha256"):
            continue
        if rel.parts[0] == "logs" and p.suffix not in (".log", ".txt"):
            continue
        if p.suffix in (".log", ".txt"):
            b = p.read_bytes().lower()
            if any(
                v in b
                for v in (
                    b"authorization:",
                    b"ghp_",
                    b"://user:",
                    b"private key-----",
                    b"password=",
                    b"cookie:",
                    b"access_token=",
                )
            ):
                raise ValueError(("sensitive content in log", p))
        yield Path("results/mf11") / rel, p


def plans(o):
    files = list(o.glob("*/accepted_*.npz"))
    for folder in (
        "closed",
        "positive_routes",
        "cases",
        "example",
        "ipa",
        "primitive",
        "maps2_late",
        "yawcase",
        "slit",
        "strand",
        "weave",
        "extension",
        "tether",
        "spliceproof",
        "pulse",
        "charge",
    ):
        files.extend((o / folder).rglob("*.npz"))
    for p, rel in plain(o, set(files)):
        if rel.as_posix() == "strand/probe.npz":
            continue
        if rel.parts[0] in {"raw", "compat", "dependencies", "mpl"}:
            raise ValueError(p)
        yield Path("results/mf11") / rel, p


def proof(o):
    folder = Path("neural_swept/mf11")
    spec = json.loads((folder / "evidence11.json").read_text())
    yield Path("README.md"), folder / "proof11.md"
    catalog = Path("neural_swept/mf10/sources.json")
    yield catalog, catalog
    for name in [*spec["programs"], "retrieve11.py"]:
        yield folder / name, folder / name
    for name in spec["source"]:
        yield Path("results/mf11") / name, o / name
    points = Path(os.getenv("MF11_INDEX", "results/mf10")) / "points.csv"
    if not points.is_file():
        points = Path("results/mf10/points.csv")
    if (
        hashlib.sha256(points.read_bytes()).hexdigest()
        != "7dc4558bfd6d4ffd54541d42bb9503b3dea87a6f8f849701492c67992e60c677"
    ):
        raise ValueError("wrong Nav2 table")
    yield Path("results/mf10/points.csv"), points


def members(o, kind):
    return {"report": reader, "tables": records, "plans": plans, "proof": proof}[kind](
        o
    )


def add(z, entry, data):
    meta = zipfile.ZipInfo(entry, (1980, 1, 1, 0, 0, 0))
    meta.external_attr = (stat.S_IFREG | 0o644) << 16
    z.writestr(
        meta,
        data,
        compress_type=(
            zipfile.ZIP_STORED
            if entry.endswith((".npz", ".gif", ".png", ".pdf"))
            else zipfile.ZIP_DEFLATED
        ),
        compresslevel=3,
    )


def build(o, dest, kind):
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / ("mf11-" + kind + ".zip")
    tmp = path.with_suffix(".part")
    if not (o / "tables/book.json").is_file():
        raise ValueError("Finish the evidence audit before creating a release")
    if kind == "report" and not (o / "mf11.html").is_file():
        raise ValueError("Build the offline report first")
    manifest = {
        "scope": kind,
        "base": "63ebcda36228725306bb231262240eb5c8279f5e",
        "format": 1,
        "entries": {},
    }
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for destfile, p in sorted(members(o, kind)):
            key = str(destfile.as_posix())
            if key in manifest["entries"]:
                raise ValueError("duplicate file")
            b = p.read_bytes()
            manifest["entries"][key] = hashlib.sha256(b).hexdigest()
            add(z, key, b)
        add(
            z,
            "CHECKSUMS-" + kind + ".json",
            json.dumps(manifest, sort_keys=True, indent=1).encode() + b"\n",
        )
    check(tmp)
    tmp.replace(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    path.with_suffix(".sha256").write_text(h.hexdigest() + "  " + path.name + "\n")
    print(
        "verified",
        path,
        len(manifest["entries"]),
        path.stat().st_size,
        h.hexdigest(),
        flush=True,
    )


def check(path):
    with zipfile.ZipFile(path) as z:
        keys = z.namelist()
        names = [k for k in keys if k.startswith("CHECKSUMS-")]
        if len(names) != 1 or len(keys) != len(set(keys)):
            raise ValueError("invalid package")
        entries = json.loads(z.read(names[0]))["entries"]
        if set(entries) | {names[0]} != set(keys):
            raise ValueError("membership")
        for key, digest in entries.items():
            name = PurePosixPath(key)
            if name.is_absolute() or ".." in name.parts or "\\" in key:
                raise ValueError(key)
            if hashlib.sha256(z.read(key)).hexdigest() != digest:
                raise ValueError((key, "digest"))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "parts", nargs="*", default=["proof", "report", "tables", "plans"]
    )
    parser.add_argument(
        "--out", type=Path, default=os.getenv("MF11_OUT", "results/mf11")
    )
    parser.add_argument("--dest", type=Path, default=Path("results/mf11-release"))
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        print("manifest and member hashes", check(args.check))
    else:
        for k in args.parts:
            build(args.out, args.dest, k)
