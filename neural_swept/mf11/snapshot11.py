"""Content-addressed source snapshots for each real experiment, outside older results."""

from protocol import *
import subprocess


def snapshot(tag):
    root = OUT / "versions" / tag
    files = sorted(
        p
        for p in Path("neural_swept/mf11").iterdir()
        if p.is_file()
        and p.suffix
        in [".py", ".sh", ".cpp", ".hpp", ".json", ".md", ".html", ".cjs", ".txt"]
    )
    metadata = dict(
        base=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        files={p.name: sha(p) for p in files},
    )
    if (root / "manifest.json").exists():
        if json.loads((root / "manifest.json").read_text()) != metadata:
            raise ValueError("choose a new snapshot tag")
        return
    for p in files:
        atomic(root / p.name, p.read_bytes())
    dump(root / "manifest.json", metadata)


if __name__ == "__main__":
    snapshot(sys.argv[1])
