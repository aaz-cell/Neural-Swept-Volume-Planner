import hashlib, platform, subprocess, json, os, sys, importlib.metadata
from pathlib import Path

out = Path(os.getenv("MF9_OUT", "results/mf10"))


def cmd(*args):
    return subprocess.check_output(args, text=True).strip()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


f = Path(__file__).resolve().parent
files = [p for p in f.iterdir() if p.is_file()]
for d in [
    "models/mf7",
    "models/mf8",
    "models/mf9",
    os.getenv("MF10_MODEL", "models/mf10"),
]:
    files.extend(p for p in Path(d).rglob("*") if p.is_file())
cpu = next(
    l for l in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in l
)
obj = dict(
    head=cmd("git", "rev-parse", "HEAD"),
    branch=cmd("git", "branch", "--show-current"),
    processor=cpu,
    cpu=min(os.sched_getaffinity(0)),
    platform=platform.platform(),
    python=sys.version,
    compiler=cmd("g++", "--version").splitlines()[0],
    versions={
        p.split("==")[0]: importlib.metadata.version(p.split("==")[0])
        for p in (f / "requirements.txt").read_text().splitlines()
    },
    hashes={str(p): sha(p) for p in files},
)
(out / "environment.json").write_text(json.dumps(obj, indent=2))
