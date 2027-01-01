"""Materialize MF13's new maps without running the repair solver.

The dev and confirmation seeds never overlap with tasks12. Each physical
world gets one input and one offline witness. Keep all generated inputs,
including direct successes or failed reference proofs. No outcome filtering.
"""
from collections import Counter
from io import BytesIO
import json
import sys

import numpy as np

from block import joints
from inputs13 import STORE, _digest, _register, load, prepare
from protocol import Grid, atomic, coeff, dump, partition, sha
from solid11 import Solid

KINDS = ("edge", "opposing", "deep", "return", "turn")
SEEDS = {"dev": 1310000, "confirm": 1330000}
PITCHES = (.05, .08, .15, .25, 1.)
PIECES = (6, 8, 10, 12, 14)


def store_npz(file, **arrays):
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    if file.exists():
        if file.read_bytes() != stream.getvalue():
            raise ValueError(f"existing input differs: {file}")
    else:
        atomic(file, stream.getvalue())
    return sha(file)


def grid_fields(g):
    return dict(a=g.a, r=g.r, origin=g.origin, discs=g.discs)


def task_record(fields, g, sc, slot, **extra):
    name, q, t, o = sc
    c, body = coeff(q, t), partition(name)[0]
    e = joints(c, t)
    fields.update({f"{slot}_{k}": a for k, a in zip("qto", (q, t, o))})
    return dict(slot=slot, n=len(t), name=name, seconds=float(t.sum()),
                curve_sha=_digest(c, t), body_sha=_digest(body),
                pva=[e[1, 0].tolist(), e[0, -1].tolist()],
                initial_code=int(Solid(body, g).check(c, t)[0]), **extra)


def scene(split, kind, i):
    seed = SEEDS[split] + KINDS.index(kind)*1000 + i
    rng = np.random.default_rng(seed)
    n, r = PIECES[(i//5) % 5], PITCHES[i % 5]
    # Independent pitches avoid identical physical wall spacing at a given
    # discretisation. Same pitch bands and complexity bins for both splits.
    r = r*rng.uniform(.98, 1.02)
    # An odd grid has a central cell at x=y=0. Construct full closed cells,
    # not center samples; use their outer faces to set the reference offset.
    side = 2*int(np.ceil(5./r)) + 1
    x, y = np.meshgrid((np.arange(side)-side//2)*r, (np.arange(side)-side//2)*r)
    u = np.linspace(0, 1, n+1)
    bump = np.sin(np.pi*u)**2
    offset, sign = rng.uniform(-.20, .20), rng.choice([-1., 1.])
    span = rng.uniform(2.45, 3.25)
    ref = np.column_stack(((2*u-1)*span, np.zeros((n+1, 2))))
    name = "rect"
    # Vary wall lengths, contact spacing, turn radii and support density.
    # Unlike the older challenge, contour rotation is signed and durations
    # vary between scenes. The terminal PVA are shared between q and ref.
    if kind in ("edge", "deep"):
        width = rng.uniform(.24, .65)
        a = (abs(x-offset) < width) & (y >= 0) & (y <= rng.uniform(.45, 1.70))
        margin = rng.uniform(.104, .244)
        ref[:, 1] = -r/2 - .30 - margin
        q = ref.copy()
        size = margin - .09 + rng.uniform(.018, .08) if kind == "edge" else rng.uniform(.72, 1.35)
        q[:, 1] += size*bump
        q[:, 2] += sign*bump*(.03 if kind == "edge" else rng.uniform(.31, .95))
    elif kind == "opposing":
        name = "long"
        band = (.25 + .108) + r/2
        a = (abs(y) >= band) & (abs(x-offset) <= rng.uniform(1.25, 2.95))
        q = ref.copy()
        size = rng.uniform(.33, .65) + max(0., r/2-.13)
        q[:, 1] += sign*size*bump*np.sin(u*4*np.pi+.95+offset)
        q[:, 2] += size*bump*np.cos(u*4*np.pi-offset)
    elif kind == "return":
        # Travel around an island. Interior poses on both passes move toward
        # its centre, preserving end conditions and continuous heading.
        a = (abs(x-offset) < rng.uniform(.25, .55)) & (abs(y) < rng.uniform(.18, .33))
        offset_y = np.max(y[a]) + r/2 + .78
        ref[:, 0] = -span*np.cos(2*np.pi*u)
        ref[:, 1] = offset_y*np.tanh(5*(u-.5))
        q = ref.copy()
        size = rng.uniform(.96, 1.09)
        pull = np.sin(2*np.pi*u)**2
        q[:, 1] *= (1-size*pull)
        q[:, 2] += .53*sign*pull
    elif kind == "turn":
        name = ("L", "U", "comb")[i % 3]
        # Right-angled inward corner. Nearest corner is at (-d,d).
        rad = rng.uniform(2.08, 2.8)
        d = .5*r
        a = (x < 0) & (y > 0)
        angle = u*np.pi/2
        facing = np.column_stack((np.sin(angle), -np.cos(angle)))
        ref[:, :2] = [-d, d] + rad*facing
        ref[:, 2] = angle
        q = ref.copy()
        size = rad-rng.uniform(-.18, .42)
        q[:, :2] -= size*bump[:, None]*facing
        q[:, 2] += sign*rng.uniform(.46, .92)*bump
    else:
        raise ValueError(kind)
    # Random independent wall segments in an adjacent band on the other
    # side of the nominal corridor. Place at face-distance >1 m from the
    # reference centreline. Never choose cells by testing solver outcomes.
    band = y < -3.2 if kind == "return" else y < (-2.1 if kind == "turn" else -1.9)
    if kind == "turn":
        band = (x > 4.05 + r/2) | (y < -4.05 - r/2)
    a |= band & (rng.random(a.shape) < .21)
    t = np.full(n, rng.uniform(3., 3.8) if kind != "return" else rng.uniform(5.6, 6.2))
    q[[0, -1]] = ref[[0, -1]]
    angle = rng.uniform(-np.pi, np.pi)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    origin = rng.uniform(-8., 8., size=2)
    for poses in (q, ref):
        poses[:, :2] = poses[:, :2]@R.T + origin
        poses[:, 2] += angle
    g = Grid(a, r, [*(origin - R@np.full(2, side*r/2)), angle]).setup()
    return g, (name, q, t, g.cloud(q)), coeff(ref, t), seed, size


def check_ref(g, sc, c):
    """Geometry, dynamics, join and endpoint certificates for known solutions."""
    from common11 import Fused, Plan, bc0, exact, limits
    from veto11 import finish, control
    name, q, t, _ = sc
    ep, bc, b = joints(c, t), bc0(q), partition(name)[0]
    if (np.max(abs(ep[0, -1]-bc[3:])) > 1e-7 or np.max(abs(ep[1, 0]-bc[:3])) > 1e-7
            or np.max(abs(ep[0, :-1]-ep[1, 1:])) > 1e-7):
        return "pva"
    if not np.all(limits(c, t)[0] == 1):
        return "dynamic"
    status, lower, upper, _ = Fused(g).review_trajectory(b, c, t)
    if status != "ok" or not lower >= .09:
        return "grid_" + status
    proof = exact.verify(g, b, c, t)
    if proof["code"] != 1:
        return "integer_" + proof["status"]
    r = dict(success=1, wrong=0, lower=lower, clearance=upper, integer_code=1, reason="ok")
    p = finish(g, sc, name, r, Plan(c, t), "joint")
    if p is not None:
        control(g, sc, name, "witness", r, p)
    return r["reason"]


def pack_job(job):
    split, k = job
    root = STORE / split
    part = root / f"batch{k}.json"
    if part.exists():
        rec = json.loads(part.read_text())
        if sha(root / f"ref{k}.npz") != rec["ref_sha"]:
            raise ValueError("reference digest mismatch")
        load(split, rec)
        return rec
    kind = KINDS[k//100]
    g, sc, c, seed, size = scene(split, kind, k % 100)
    reason = check_ref(g, sc, c)
    uid = f"{split}.{kind}.{seed}"
    fields = grid_fields(g)
    m = task_record(fields, g, sc, 0, uid=uid, seed=seed, perturb=float(size), map=uid,
                    dataset=kind, resolution=g.r, reference_reason=reason, reference_ok=int(reason=="ok"))
    rec = dict(key=k, tasks=[m], sha=store_npz(root / f"map{k}.npz", **fields),
               ref_sha=store_npz(root / f"ref{k}.npz", **{"0": c}))
    load(split, rec)
    dump(part, rec)
    return rec


def generate(split):
    if split == "unseen":
        from wc3hold13 import holdout
        return holdout()
    if split not in SEEDS:
        raise ValueError(split)
    from multiprocessing import Pool
    with Pool(6) as pool:
        records = pool.map(pack_job, [(split, k) for k in range(500)], chunksize=4)
    dump(STORE / split / "manifest.json", records)
    print(split, Counter((b["tasks"][0]["initial_code"], b["tasks"][0]["reference_reason"])
                         for b in records), flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        print(split, sha(prepare(split)), flush=True)
