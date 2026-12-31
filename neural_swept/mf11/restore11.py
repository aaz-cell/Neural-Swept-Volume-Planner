"""Materialize the immutable MF10 CSVs shipped inside its publication archive.
Do not write into results/mf10. Check against the *measured* hashes from MF11.
"""

import os
import json
import hashlib
from pathlib import Path
from zipfile import ZipFile
import shutil


def main():
    directory = Path(os.environ["MF11_OUT"]) / "mf10-index"
    folder = Path("results/mf10")
    files = json.loads(Path(__file__).with_name("index11.json").read_text())
    directory.mkdir(parents=True, exist_ok=True)
    for name, h in files.items():
        p = directory / name
        if p.exists():
            data = p.read_bytes()
        elif (folder / name).is_file():
            data = (folder / name).read_bytes()
        else:
            with ZipFile(folder / "mf10_report.zip") as archive:
                data = archive.read("results/mf10/" + name)
        if hashlib.sha256(data).hexdigest() != h:
            raise ValueError("unexpected historical result: " + name)
        if not p.exists():
            p.write_bytes(data)
    print("MF10 index verified", len(files), directory)
    if os.getenv("MF11_SLAM"):
        sources = json.loads(Path(__file__).with_name("slam_sources.json").read_text())
        for kind, entries in sources.items():
            for r in entries:
                src = Path(os.environ["MF11_SLAM"]) / kind / r["path"]
                if hashlib.sha256(src.read_bytes()).hexdigest() != r["sha256"]:
                    raise ValueError(src)
                dest = directory.parent / "raw" / kind / r["path"]
                dest.parent.mkdir(exist_ok=True, parents=True)
                if not dest.exists():
                    shutil.copyfile(src, dest)


if __name__ == "__main__":
    main()
