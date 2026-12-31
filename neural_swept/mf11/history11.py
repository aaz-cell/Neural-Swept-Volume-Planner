"""Read-only source and measurement inventory. No writes outside MF11."""

from pathlib import Path
import hashlib, csv, ast, json, re, sys, os

root = Path(os.getenv("MF11_OUT", "results/mf11"))


def inventory():
    rows = []
    for j in range(1, 11):
        dirs = [
            Path("neural_swept") / f"mf{j}",
            Path("results") / f"mf{j}",
            Path("models") / f"mf{j}",
        ]
        paths = [
            f
            for f in Path("docs").glob(f"neural_swept_mf{j}*.md")
            if re.match("neural_swept_mf" + str(j) + r"[_.]", f.name)
        ]
        if j == 1:
            paths.extend([p for p in Path("neural_swept").glob("*") if p.is_file()])
        for f in dirs:
            if f.exists():
                paths.extend(
                    p
                    for p in f.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts
                )
        for p in sorted(paths):
            if p.suffix not in [
                ".csv",
                ".json",
                ".log",
                ".md",
                ".txt",
                ".h",
                ".cpp",
                ".sh",
                ".py",
                ".yaml",
                ".npz",
                ".pt",
            ]:
                continue
            b = p.read_bytes()
            data = dict(
                mf=j,
                file=str(p),
                size=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                lines=b.count(b"\n"),
            )
            if p.suffix == ".csv":
                data["fields"] = (
                    b.split(b"\n", 1)[0].decode(errors="replace")[:1024].strip()
                )
            if p.suffix == ".py" and "neural_swept" in p.parts:
                data["names"] = " ".join(
                    a.name
                    for a in ast.walk(ast.parse(b))
                    if isinstance(a, (ast.FunctionDef, ast.ClassDef))
                )
            if p.suffix == ".md":
                data["topics"] = " | ".join(
                    re.findall(r"^#{1,3} (.+)", b.decode(), re.M)
                )
            rows.append(data)
        print(j, len(rows), flush=True)
    with (root / "history.csv").open("w") as f:
        w = csv.DictWriter(
            f, ["mf", "file", "size", "lines", "sha", "fields", "names", "topics"]
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    inventory()
