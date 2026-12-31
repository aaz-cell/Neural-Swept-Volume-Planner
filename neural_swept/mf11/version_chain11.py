"""Audit the saved historical source trees and derive portable git-compatible diffs."""

import csv
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import re


def checked(v):
    m = json.loads((v / "manifest.json").read_text())
    for name, h in m["files"].items():
        if (
            Path(name).name != name
            or hashlib.sha256((v / name).read_bytes()).hexdigest() != h
        ):
            raise ValueError((v, name))
    return m


def lines(v, name):
    return (
        (v / name).read_text().splitlines(keepends=True)
        if v and (v / name).is_file()
        else []
    )


def patches(root):
    versions = sorted(
        (p.parent for p in (root / "versions").glob("*/manifest.json")),
        key=lambda p: (
            [int(n) for n in re.findall("[0-9]+", p.name)],
            0 if p.name.endswith("-before") else 1,
        ),
    )
    target = root / "changes"
    target.mkdir(exist_ok=True, parents=True)
    base = None
    last = {}
    summary = []
    for version in versions:
        data = checked(version)
        current = data["files"]
        edited = [
            p for p in sorted(set(current) | set(last)) if current.get(p) != last.get(p)
        ]
        output = io.StringIO()
        for p in edited:
            a = "a/" + p if p in last else "/dev/null"
            b = "b/" + p if p in current else "/dev/null"
            for line in difflib.unified_diff(
                lines(base, p), lines(version, p), fromfile=a, tofile=b, n=3
            ):
                output.write(line)
                if not line.endswith("\n"):
                    output.write("\n\\ No newline at end of file\n")
        dest = target / (version.name + ".patch")
        dest.write_text(output.getvalue())
        summary.append(
            dict(
                version=version.name,
                previous=base.name if base else "empty",
                base=data["base"],
                total=len(current),
                changed=len(edited),
                changes=" ".join(edited),
                patch_sha=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
        )
        base = version
        last = current
    if summary:
        with (target / "index.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=summary[0])
            w.writeheader()
            w.writerows(summary)
        print("snapshots", len(versions), "final", base.name, "source files", len(last))
    else:
        print("No historical snapshots in this replica.")


if __name__ == "__main__":
    patches(Path(os.getenv("MF11_OUT", "results/mf11")))
