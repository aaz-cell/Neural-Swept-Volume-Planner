"""Independent zero-shot map transfer. Custom pairs on the authors' static map products."""

from confirm11 import *
from PIL import Image
import yaml


def real_jobs():
    for kind in ["glass", "warehouse"]:
        for name in ["rect", "chisel11", "recess11"]:
            yield "ros2", kind, name, 0.05


def real_map(kind):
    spec = json.loads(Path(__file__).with_name("slam_sources.json").read_text())[kind]
    paths = {}
    for x in spec:
        p = OUT / "raw" / kind / x["path"]
        if sha(p) != x["sha256"]:
            raise ValueError("changed external map")
        paths[p.suffix] = p
    cfg = yaml.safe_load(paths[".yaml"].read_text())
    # 23_ added by the author to all trial files. Do not edit the original YAML.
    assert paths[".pgm"].name in [cfg["image"], "23_" + cfg["image"]]
    assert cfg["mode"] == "trinary" and not cfg["negate"]
    img = np.asarray(Image.open(paths[".pgm"]))[::-1]
    assert set(np.unique(img)) == {0, 205, 254}
    # Be conservative about the exporters' 205 marker, even when p<free_thresh.
    occ = (1.0 - img / 255.0 >= cfg["free_thresh"]) | (img == 205)
    g = Grid(occ, cfg["resolution"], cfg["origin"])
    # Exact row runs. The STRtree indexes precisely the union, including holes.
    edges = np.diff(np.pad(occ.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    a = np.argwhere(edges == 1)
    b = np.argwhere(edges == -1)
    assert np.array_equal(a[:, 0], b[:, 0]) and (b[:, 1] - a[:, 1]).sum() == occ.sum()
    g.ij = a
    g.tree = sh.STRtree(
        sh.box(a[:, 1] * g.r, a[:, 0] * g.r, b[:, 1] * g.r, (a[:, 0] + 1) * g.r)
    )
    g.wall = sh.box(0, 0, *g.size)
    distance = distance_transform_edt(~g.a) * g.r
    g.front = np.ascontiguousarray(distance < 0.21, np.uint8)
    free = np.argwhere(distance > 0.56)
    rng = np.random.default_rng(115091 + int(kind == "warehouse"))
    tasks = []
    while len(tasks) < 60:
        a, b = free[rng.choice(len(free), 2, replace=False)]
        length = np.linalg.norm(a - b) * g.r
        if 1.2 <= length <= 20:
            tasks.append((len(tasks), a, b, length))
    return g, tasks


def prepare_real(job):
    shapes()
    d, f, n, res = job
    filename = OUT / "confirm_inputs" / f"{d}_{f}_{n}_{res}.pkl"
    if not filename.exists():
        g, tasks = real_map(f)
        result = []
        for t in tasks:
            m, s = old.prep(g, t, n)
            m.update(uid=uid(job, m), dataset=d, map=f, resolution=res)
            result.append((m, s))
        atomic(filename, pickle.dumps(result, protocol=5))
    return pickle.loads(filename.read_bytes())


if __name__ == "__main__":
    shapes()
    a = parallel(prepare_real, list(real_jobs()), 3)
    v = []
    for entries in a:
        for m, sc in entries:
            v.append({k: w for k, w in m.items() if k != "front_ms"})
            if sc is not None:
                v[-1]["sha256"] = hashlib.sha256(
                    sc[1].tobytes() + sc[2].tobytes() + sc[3].tobytes()
                ).hexdigest()
    write(OUT / "ros2_manifest.csv", v)
    print(len(v), sha(OUT / "ros2_manifest.csv"))
