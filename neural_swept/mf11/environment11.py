"""Collect the reproducibility parameters without copying paths to credentials or the host environment."""

import sys
import json
import os
import subprocess
import platform
import hashlib
import importlib.metadata as md
from pathlib import Path
from datetime import datetime, timezone


def info():
    def version(package):
        try:
            return md.version(package)
        except md.PackageNotFoundError:
            return None

    def query(*args):
        try:
            return (
                subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL)
                .strip()
                .split("\n")[0]
            )
        except (OSError, subprocess.CalledProcessError):
            return None

    import shapely

    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        threadpool_info = lambda: []
    root = Path(__file__).parent
    # Workspaces unpacked from git archive have no .git. An unrelated
    # repository in a parent directory must not supply their provenance.
    repo = root.resolve().parents[1]
    top = query("git", "-C", str(repo), "rev-parse", "--show-toplevel")
    checkout = bool(top and Path(top).resolve() == repo)
    archive = repo / "MF11_BASE_COMMIT"
    inherited = archive.read_text().strip() if archive.exists() else None
    if inherited and (
        len(inherited) != 40 or any(x not in "0123456789abcdef" for x in inherited)
    ):
        raise ValueError("invalid MF11_BASE_COMMIT")
    files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.iterdir())
        if p.suffix in [".py", ".cpp", ".hpp", ".sh", ".json"]
    }
    return dict(
        recorded_at=datetime.now(timezone.utc).isoformat(),
        platform=platform.platform(),
        python=platform.python_version(),
        compiler=query("g++", "--version"),
        eigen=query("pkg-config", "--modversion", "eigen3"),
        cpu=next(
            (
                l.partition(":")[2].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if "model name" in l
            ),
            "unknown",
        ),
        cpu_count=os.cpu_count(),
        cpu_pin=int(os.getenv("MF11_CPU", 8)),
        threads={
            k: os.getenv(k)
            for k in [
                "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            ]
        },
        packages={
            p: version(p)
            for p in [
                "numpy",
                "scipy",
                "matplotlib",
                "pillow",
                "torch",
                "shapely",
                "osqp",
                "threadpoolctl",
                "pyyaml",
                "numba",
                "clarabel",
                "mpmath",
            ]
        },
        geos=shapely.geos_version_string,
        bindings=[
            {k: v for k, v in x.items() if k != "filepath"} for x in threadpool_info()
        ],
        branch=(
            query("git", "-C", str(repo), "branch", "--show-current")
            if checkout
            else None
        ),
        commit=(
            query("git", "-C", str(repo), "rev-parse", "HEAD")
            if checkout
            else inherited
        ),
        provenance=(
            "checkout" if checkout else "archive" if inherited else "unversioned"
        ),
        source=files,
        digest=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    )


if __name__ == "__main__":
    obj = info()
    p = Path(os.getenv("MF11_OUT", "results/mf11")) / (
        sys.argv[1] if sys.argv[1:] else "execution.json"
    )
    if p.exists() and json.loads(p.read_text())["digest"] != obj["digest"]:
        raise FileExistsError(
            "Specify a new metadata file for a different source snapshot."
        )
    if not p.exists():
        p.write_text(
            json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        )
    print(obj["cpu"], obj["packages"], obj["digest"])
