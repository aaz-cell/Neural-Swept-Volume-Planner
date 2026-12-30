"""Local YAML/PGM/PNG offline adapter. Coordinates are in metres in the map frame."""

from public10 import *


def load_problem(path):
    grid, cfg = config(path)
    grid.setup()
    if "resolution" in cfg or "origin" in cfg:
        if not np.allclose(
            grid.origin, cfg.get("origin", grid.origin)
        ) or not np.isclose(grid.r, cfg.get("resolution", grid.r)):
            raise ValueError("map metadata mismatch")
    pose = np.array([cfg["start"], cfg["goal"]], float)
    if pose.shape != (2, 3) or not np.isfinite(pose).all():
        raise ValueError("expected two SE(2) poses")
    a, b = grid.index(pose[:, :2])
    if not np.all((np.array([a, b]) >= 0) & (np.array([a, b]) < grid.a.shape)):
        raise ValueError("pose outside map")
    grid.front = np.ascontiguousarray(
        distance_transform_edt(~grid.a) * grid.r < cfg.get("front_buffer", 0.21),
        np.uint8,
    )
    grid.poses = pose
    grid.block_size = int(cfg.get("window_segments", 12))
    if grid.block_size < 6:
        raise ValueError("window_segments >= 6 required")
    name = cfg["footprint"]
    if isinstance(name, list):
        name = "custom_" + str(hash(str(name)))
        register(name, np.array(cfg["footprint"], float))
    meta, sc = prep(grid, (0, a, b, 0.0), name, True)
    return grid, meta, sc


if __name__ == "__main__":
    geometry()
    grid, m, sc = load_problem(sys.argv[1])
    print(m)
    if sc is not None:
        from net10 import repair

        r, c = repair(sc, sys.argv[2] if len(sys.argv) > 2 else "B2", np.inf)
        if c is not None:
            p = partition(sc[0])[0]
            status = certify(grid, p, c, sc[2])[0]
            if status == "ok":
                audit_grid(grid, p, c, sc[2])
            print("local", status, "whole_route", bool(m["rest"] and status == "ok"))
        else:
            print("failed", r["reason"])
