"""Fetch only occupancy maps and metadata. No repository code is executed."""

import json, hashlib, sys, os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote

sources = {
    "glass": "VincentasR/Glass-aware-SLAM-project",
    "warehouse": "AlexanderRex/warehouse_project",
}
root = Path(os.getenv("MF11_OUT", "results/mf11")) / "raw"
pins = Path(__file__).with_name("slam_sources.json")


def get(url):
    print(url, flush=True)
    with urlopen(
        Request(url, headers={"User-Agent": "mf11-research"}), timeout=30
    ) as f:
        data = f.read(16777217)
    if len(data) > 16777216:
        raise ValueError("not a small map")
    return data


def download(tag):
    repo = sources[tag]
    d = root / tag
    d.mkdir(parents=True, exist_ok=True)
    if pins.exists():
        records = json.loads(pins.read_text())[tag]
    else:
        raw = get(f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1")
        (d / "tree.json").write_bytes(raw)
        tree = json.loads(raw)
        files = [f["path"] for f in tree["tree"] if f["type"] == "blob"]
        maps = [x[:-4] for x in files if x.endswith(".pgm")]
        print("maps", maps, flush=True)
        records = [
            dict(repo=repo, version=tree["sha"], path=x)
            for x in files
            if x in ("README.md", "LICENSE", "LICENSE.md")
            or any(x in (m + ".pgm", m + ".yaml") for m in maps)
        ]
    for f in records:
        p = f["path"]
        local = d / p
        if local.is_symlink() or d.resolve() not in local.resolve().parents:
            raise ValueError("bad path")
        if not local.exists():
            data = get(
                "https://raw.githubusercontent.com/"
                + repo
                + "/"
                + f["version"]
                + "/"
                + quote(p)
            )
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        if "sha256" in f and digest != f["sha256"]:
            raise ValueError("unexpected map content")
        f["sha256"] = digest
    (d / "sources.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    failed = []
    for tag in sources:
        try:
            download(tag)
        except Exception as exc:
            print("unavailable", tag, str(exc))
            failed.append(tag)
    if failed:
        sys.exit(1)
