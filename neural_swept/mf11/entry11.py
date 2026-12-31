"""Small offline API. Map rows increase in local +y, columns in local +x.
No model, cache or graph node can authorize motion. All code runs synchronously.
"""

from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
import shapely as sh
from protocol import Grid, _register_outline, SAFE
from integer11 import audit_window, audit_route, exact, Plan
from common11 import common
from flat11 import trial_flat
from traverse11 import measure as raster_route
from wave11 import evaluate as coarse_route


@dataclass(frozen=True)
class Result:
    stats: dict
    plan: Plan | None


def footprint(vertices):
    """Register a simple polygon without geometric rounding or convexification."""
    b = np.array(vertices, dtype=np.float64, order="C", copy=True)
    if (
        b.ndim != 2
        or b.shape[1] != 2
        or not 3 <= len(b) <= 2049
        or not np.isfinite(b).all()
    ):
        raise ValueError("finite open vertex list required")
    if np.array_equal(b[0], b[-1]):
        b = b[:-1].copy()
    if not 3 <= len(b) <= 2048 or abs(b).max() > 20:
        raise ValueError("expected 3-2048 distinct vertices in range")
    poly = sh.Polygon(b)
    if (
        not poly.is_valid
        or poly.area <= 1.0e-4
        or poly.interiors
        or np.linalg.norm(b - np.roll(b, 1, axis=0), axis=1).min() <= 1.0e-10
    ):
        raise ValueError("expected a simple polygon in metres")
    if not poly.exterior.is_ccw:
        b = b[::-1].copy()
    return _register_outline(b)


def _cap(value):
    ms = float(value)
    if not np.isfinite(ms) or ms <= 0:
        raise ValueError("a finite positive time allowance is required")
    return ms


def _inputs(poses, durations):
    q = np.array(poses, dtype=np.float64, order="C", copy=True)
    t = np.array(durations, dtype=np.float64, order="C", copy=True)
    if (
        t.ndim != 1
        or not 2 <= len(t) <= 256
        or q.shape != (len(t) + 1, 3)
        or not np.isfinite(q).all()
        or abs(q).max() > 1.0e6
        or not np.isfinite(t).all()
        or not (1.0e-3 <= t.min() <= t.max() <= 1000)
        or np.max(abs(np.diff(q[:, 2]))) > 16.0 * np.pi
    ):
        raise ValueError("bad time intervals or unwrapped SE(2) poses")
    return q, t


class World:
    """Copy one static map. Create a new world if the map or its pose changes."""

    def __init__(
        self,
        occupied,
        resolution,
        origin=(0.0, 0.0, 0.0),
        *,
        cylinders=False,
        merge_rows=False,
    ):
        if not __debug__:
            raise RuntimeError("keep Python assertions enabled")
        if exact.tube != "axial":
            raise RuntimeError("requires the axial interval checker")
        a = np.asarray(occupied)
        r = float(resolution)
        o = np.array(origin, dtype=np.float64, copy=True)
        if a.ndim != 2 or a.dtype != np.bool_ or min(a.shape) < 1 or a.size > 25000000:
            raise ValueError(
                "complete 2D boolean occupancy is required. Mark unknowns occupied upstream."
            )
        if (
            not 0.01 <= r <= 10.0
            or o.shape != (3,)
            or not np.isfinite(o).all()
            or abs(o).max() > 1.0e5
            or type(cylinders) not in (bool, np.bool_)
        ):
            raise ValueError("invalid resolution, origin or cylinder flag")
        if type(merge_rows) not in (bool, np.bool_) or (cylinders and merge_rows):
            raise ValueError(
                "row merging is defined only for closed square-cell obstacles"
            )
        g = Grid(a.copy(), r, o, bool(cylinders))
        if merge_rows:
            # Consecutive closed cells have exactly this rectangular union.
            # Native contact and interval kernels still receive the entire raster.
            edges = np.diff(np.pad(g.a.astype(np.int8), ((0, 0), (1, 1))), axis=1)
            start, end = np.argwhere(edges == 1), np.argwhere(edges == -1)
            if not np.array_equal(start[:, 0], end[:, 0]) or int(
                (end[:, 1] - start[:, 1]).sum()
            ) != int(g.a.sum()):
                raise RuntimeError("incomplete occupancy")
            g.ij = start
            g.tree = sh.STRtree(
                sh.box(
                    start[:, 1] * r,
                    start[:, 0] * r,
                    end[:, 1] * r,
                    (start[:, 0] + 1) * r,
                )
            )
            g.wall = sh.box(0, 0, *g.size)
        else:
            g.setup()
        self._grid = g
        for v in (self._grid.a, self._grid.origin, self._grid.ij, self._grid.size):
            v.setflags(write=False)

    def _release(self, r, p, cap, start, verify):
        r = dict(r)
        r["backend_with_adapter_ms"] = (time.perf_counter() - start) * 1000
        r["adapter_overrun_ms"] = max(0.0, r["backend_with_adapter_ms"] - cap)
        if r["adapter_overrun_ms"] > 0:
            p = None
            r.update(success=0, reason="timeout")
        if p is not None:
            if (
                not r.get("success")
                or r.get("wrong")
                or r.get("integer_code") != 1
                or not np.isfinite(r["lower"])
                or r["lower"] < SAFE
            ):
                raise RuntimeError("candidate without a valid interval certificate")
            verify(r, p)
            if (
                not r["success"]
                or r["wrong"]
                or not np.isfinite(r["lower"])
                or r["lower"] < SAFE
            ):
                p = None
                r.update(success=0)
                if r["reason"] == "ok":
                    r.update(reason="audit_veto")
            else:
                p.coefficients.setflags(write=False)
                p.durations.setflags(write=False)
        if (p is not None) != bool(r["success"]):
            raise RuntimeError("inconsistent output")
        r.update(through_return_ms=(time.perf_counter() - start) * 1000)
        return Result(r, p)

    def repair(
        self, name, poses, durations, *, cap_ms=35.0, strategy="gate", review="archive"
    ):
        """Free SE(2), continuous lifted yaw, zero endpoint velocity/acceleration.
        The time sum is fixed. Use the returned breakpoints, which can differ.
        archive repeats the full unaccelerated GEOS loop outside the cap.
        deadline includes GEOS predicates for the same schedules inside the cap.
        nested proves contiguous groups with a common GEOS time tree.
        boxes filters non-overlapping subtrees with a swept AABB enclosure.
        chords builds the exact same secondary hull without per-point objects.
        joint combines the two GEOS proofs with a stricter shared margin.
        directional adds a sufficient filter in the optimizer only.
        high and allow change only the internal geometric buffer. Use with
        review='joint'. They do not guarantee >90 mm or tracking feasibility.
        crop, pin and defer change only the order of fine-cell refusal tests.
        These controls require joint review and whole cells smaller than 0.1 m.
        """
        start = time.perf_counter()
        cap = _cap(cap_ms)
        q, t = _inputs(poses, durations)
        g = self._grid
        sc = (name, q, t, np.empty((0, 2)))
        if review in ("deadline", "nested", "boxes", "chords", "joint"):
            from oneclock11 import execute

            if strategy not in (
                "gate",
                "base",
                "batch",
                "detour",
                "directional",
                "high",
                "allow",
                "crop",
                "pin",
                "defer",
            ):
                raise ValueError("unknown local strategy")
            backend = common
            if strategy in ("crop", "pin", "defer"):
                if review != "joint" or g.discs or g.r >= 0.1:
                    raise ValueError("joint review of fine whole cells required")
                if strategy == "crop":
                    from subset_screen11 import backend
                else:
                    from ordering11 import backend
            if strategy in ("high", "allow"):
                if review != "joint":
                    raise ValueError("buffer proposals require joint review")
                from reserve_qp11 import backend
            if strategy == "directional":
                from subcover11 import backend
            row, plan = execute(
                g,
                sc,
                name,
                strategy,
                cap,
                verification={"nested": "shared", "deadline": "checked"}.get(
                    review, review
                ),
                backend=backend,
            )
            elapsed = 1000 * (time.perf_counter() - start)
            row.update(
                backend_with_adapter_ms=elapsed,
                through_return_ms=elapsed,
                adapter_overrun_ms=max(0.0, elapsed - cap),
                review=review,
            )
            if elapsed > cap:
                row.update(success=0, reason="timeout")
                plan = None
            if plan is not None and (
                not row["success"]
                or row["integer_code"] != 1
                or row["veto_code"] != "ok"
                or row["wrong"]
                or not np.isfinite(row["lower"])
                or row["lower"] < SAFE
            ):
                raise RuntimeError("unchecked trajectory")
            return Result(row, plan)
        if review != "archive":
            raise ValueError("unknown review protocol")
        if strategy in ("gate", "base", "batch"):
            r, p = common(g, sc, name, strategy, cap)
        elif strategy == "detour":
            if g.discs or g.r >= 0.1:
                raise ValueError("detour is for fine, whole-cell grids only")
            r, p = trial_flat(g, sc, name, strategy, cap)
        else:
            raise ValueError("unknown local strategy")
        return self._release(
            r,
            p,
            cap,
            start,
            lambda row, plan: audit_window(g, sc, name, "axial", row, plan),
        )

    def replan(self, name, source, target, *, cap_ms=500.0, strategy="bucket"):
        """Different protocol. Start/goal are integer (row,col) cells.
        Headings are the map orientation (BARN cylinders use world pi/2).
        compact_demand16/32 and compact_shell16/32 are for fine square
        cells only. Shortcut validation, rollback, and two checks share cap_ms.
        through_return_ms also includes the unaccelerated archival check.
        """
        start = time.perf_counter()
        g = self._grid
        cap = _cap(cap_ms)
        ij = np.asarray([source, target])
        if (
            ij.shape != (2, 2)
            or ij.dtype.kind not in "iu"
            or (ij < 0).any()
            or (ij >= g.a.shape).any()
        ):
            raise ValueError("bad start or goal cell")
        task = (
            0,
            *ij.astype(int),
            float(np.linalg.norm(ij[0].astype(float) - ij[1]) * g.r),
        )
        if strategy in ("bucket", "axial"):
            r, p = coarse_route(g, task, name, strategy, cap)
        elif strategy == "raster":
            if g.discs or g.r >= 0.1:
                raise ValueError("use raster only for fine square cells")
            r, p = raster_route(g, task, name, "hybrid", cap)
        elif strategy in (
            "compact_demand16",
            "compact_demand32",
            "compact_shell16",
            "compact_shell32",
        ):
            if g.discs or g.r >= 0.1 or max(g.a.shape) * 3 > 20000:
                raise ValueError("fine square cells required, up to 6666 per axis")
            from shellgraph11 import attempt

            remaining = cap - (time.perf_counter() - start) * 1000.0
            if remaining <= 0:
                r, p = dict(success=0, reason="timeout", ms=cap - remaining), None
            else:
                r, p = attempt(g, task, name, strategy, remaining)
            if p is not None and (
                r.get("guard_code") != "ok"
                or not float(r.get("guard_lower", -1)) >= SAFE
            ):
                raise RuntimeError("lacking complete route audit")
        else:
            raise ValueError("unknown complete path strategy")
        return self._release(
            r,
            p,
            cap,
            start,
            lambda row, plan: audit_route(g, task, name, "axial", row, plan),
        )
