import os, subprocess, hashlib, concurrent.futures, json, zipfile, sys
from pathlib import Path

raw = Path(os.getenv("MF10_DATA", "results/mf10/raw"))
raw.mkdir(exist_ok=True, parents=True)
urls = {
    f"{d}-{f}.zip": f"https://www.movingai.com/benchmarks/{d}/{d}-{f}.zip"
    for d in ("room", "maze", "random", "street")
    for f in ("map", "scen")
}
urls["BARN_dataset.zip"] = "https://www.cs.utexas.edu/~xiao/BARN/BARN_dataset.zip"
for ext in ["pgm", "yaml"]:
    name = "turtlebot3_world." + ext
    urls[name] = (
        "https://raw.githubusercontent.com/ros-navigation/navigation2/humble/nav2_bringup/maps/"
        + name
    )


def get(name):
    p = raw / name
    if not p.exists() and "--offline" not in sys.argv:
        temp = p.with_suffix(p.suffix + ".part")
        for resume in [True, False]:
            if not subprocess.call(
                ["curl", "-fsSL", "--max-time", "180", "--retry", "2"]
                + (["-C", "-"] if resume else [])
                + [urls[name], "-o", str(temp)]
            ):
                temp.replace(p)
                break
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            if z.testzip():
                raise ValueError(name)
    return dict(
        file=name,
        url=urls[name],
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        size=p.stat().st_size,
    )


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        manifest = list(pool.map(get, urls))
    expected = json.loads(Path(__file__).with_name("sources.json").read_text())
    if manifest != expected:
        raise ValueError(
            "Official archive changed. Verify version before rebuilding the benchmark."
        )
    (Path(os.getenv("MF9_OUT", "results/mf10")) / "download.json").write_text(
        json.dumps(manifest, indent=2)
    )
