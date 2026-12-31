"""Rebuild any recorded flat MF11 source snapshot in a new directory.

Only plain-text files are written. Diffs are interpreted as data; nothing from
the tables is executed. No fuzzy matching, existing checkout or Git index.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

HEADER = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n")
MISSING = "\\ No newline at end of file\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def leaf(s):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", s):
        raise ValueError(("invalid filename", s))
    return s


def path_header(line, prefix, folder):
    if line == prefix + "/dev/null\n":
        return None
    if not line.startswith(prefix + folder + "/") or not line.endswith("\n"):
        raise ValueError(("path header", line))
    return leaf(line[len(prefix) + 2 : -1])


def patch(d, raw):
    lines = raw.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        src = path_header(lines[i], "--- ", "a")
        dst = path_header(lines[i + 1], "+++ ", "b")
        if (
            not src
            and not dst
            or src
            and src != dst
            and dst
            or src
            and src not in d
            or not src
            and dst in d
        ):
            raise ValueError(("invalid edit", src, dst))
        i += 2
        prior = d[src].splitlines(keepends=True) if src else []
        pos = 0
        new = []
        nh = 0
        while i < len(lines) and lines[i].startswith("@@ "):
            m = HEADER.fullmatch(lines[i])
            if not m:
                raise ValueError(("invalid hunk", lines[i]))
            a, n, b, k = (int(s or 1) for s in m.groups())
            i += 1
            nh += 1
            offset = a - int(bool(n))
            if offset < pos or offset > len(prior):
                raise ValueError(("discontinuous source", src))
            new.extend(prior[pos:offset])
            pos = offset
            if b - int(bool(k)) != len(new):
                raise ValueError(("discontinuous target", dst))
            while n > 0 or k > 0:
                op = lines[i][0]
                text = lines[i][1:]
                i += 1
                if i < len(lines) and lines[i] == MISSING:
                    text = text.removesuffix("\n")
                    i += 1
                if op not in (" ", "+", "-"):
                    raise ValueError(("invalid diff command", op))
                if op != "+":
                    if pos >= len(prior) or prior[pos] != text:
                        raise ValueError(("original text mismatch", src, pos))
                    pos += 1
                    n -= 1
                if op != "-":
                    new.append(text)
                    k -= 1
                if min(n, k) < 0:
                    raise ValueError("negative hunk length")
        if not nh:
            raise ValueError(("no edits", src, dst))
        new.extend(prior[pos:])
        if dst:
            d[dst] = "".join(new)
        elif new:
            raise ValueError(("incomplete deletion", src))
        else:
            del d[src]


def history(base, target=None):
    src = {}
    previous = "empty"
    with (base / "changes/index.csv").open() as f:
        chain = list(csv.DictReader(f))
    for row in chain:
        tag = leaf(row["version"])
        if row["previous"] != previous:
            raise ValueError(("broken version link", previous, tag))
        raw = (base / "changes" / (tag + ".patch")).read_bytes()
        if sha(raw) != row["patch_sha"]:
            raise ValueError((tag, "patch digest mismatch"))
        patch(src, raw.decode())
        m = json.loads((base / "versions" / tag / "manifest.json").read_text())
        if (
            row["base"] != m["base"]
            or {k: sha(v.encode()) for k, v in src.items()} != m["files"]
        ):
            raise ValueError((tag, "source fingerprint mismatch"))
        previous = tag
        if tag == target:
            break
    if not chain or (target and previous != target):
        raise ValueError(("unknown target", target))
    return previous, src


def save(dest, files):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new folder. Existing paths are never updated.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "mf11"
        root.mkdir()
        for k, v in files.items():
            (root / leaf(k)).write_bytes(v.encode())
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        root.rename(dest)


def test():
    import difflib

    state = {}

    def diff(a, b):
        return "".join(
            r if r.endswith("\n") else r + "\n" + MISSING
            for r in difflib.unified_diff(
                (a or "").splitlines(True),
                (b or "").splitlines(True),
                fromfile="a/demo" if a else "/dev/null",
                tofile="b/demo" if b else "/dev/null",
            )
        )

    chain = [
        None,
        "old first\nsame\nend",
        "new first\nsame\nend revised\n",
        "a\nb\nc\nd\n" * 8 + "z\n",
        "a\nb\nc\nd\n" * 7 + "v\n",
        None,
    ]
    for a, b in zip(chain, chain[1:]):
        patch(state, diff(a, b))
        if state.get("demo") != b:
            raise ValueError("diff roundtrip failed")
    for text in ("../danger", "/escape", "a/b", "a\n", "", ".."):
        try:
            leaf(text)
        except ValueError:
            continue
        raise ValueError("unsafe path")
    try:
        patch({"demo": "other\n"}, diff("hi\n", "bye\n"))
    except ValueError:
        return
    raise ValueError("wrong base contents accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=os.getenv("MF11_OUT", "results/mf11")
    )
    parser.add_argument("--to", help="Version tag from changes/index.csv")
    parser.add_argument("--dest", type=Path, help="Optional new output folder")
    a = parser.parse_args()
    test()
    tag, content = history(a.out, a.to)
    if a.dest:
        save(a.dest, content)
    print("Verified to", tag, len(content), "files", a.dest or "in memory")
