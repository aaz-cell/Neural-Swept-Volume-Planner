"""在独立输出目录生成 ROS 地图和 planner_experiments 任务。"""

from pathlib import Path
import numpy as np, yaml, sys, hashlib

root = Path(__file__).resolve().parents[1]
for name in ["collect", "test", "blocked", "channel", "transfer"]:
    d = Path(sys.argv[1]).resolve() / name
    d.mkdir(exist_ok=False, parents=True)
    m = np.full((120, 160), 254, np.uint8)
    m[[0, -1], :] = 0
    m[:, [0, -1]] = 0
    if name == "blocked":
        m[:, 80] = 0
    if name == "test":
        m[66:69, 60:62] = 0
        m[51:54, 108:110] = 0
    if name == "collect":
        m[67:69, 45:49] = 0
    if name == "transfer":
        m[66:68, 80:82] = 0
        m[50:53, 81:83] = 0
    if name == "channel":
        m[:53, 40:120] = 0
        m[67:, 40:120] = 0
    data = b"P5\n160 120\n255\n" + m[::-1].tobytes()
    (d / "map.pgm").write_bytes(data)
    (d / "map.yaml").write_text(
        yaml.safe_dump(
            dict(
                image="map.pgm",
                resolution=0.05,
                origin=[0.0, 0.0, 0.0],
                negate=0,
                occupied_thresh=0.65,
                free_thresh=0.196,
                map_hash=hashlib.sha256(data).hexdigest(),
            )
        )
    )
    (d / "tasks.yaml").write_text(
        yaml.safe_dump(
            dict(
                map=name,
                map_yaml="map.yaml",
                robot_shape="t_shape",
                robot_yaml=str(
                    root / "planner_experiments/config/robot_shapes/t_shape.yaml"
                ),
                tasks=[dict(id=name, start=[1.0, 3.0, 0.0], goal=[7.0, 3.0, 0.0])],
            )
        )
    )
