"""A two-sided adjudication after the MAPF confirmation. Do not feed results to ranking."""

from span11 import corners
from retrospect11 import problems, folder
from protocol import *
from quick11 import lookup, Solid, now, ms
from ramp11 import ramps, stretch
from lift11 import restrict
from closure11 import check
from outer_length11 import IntegerCover, prove, quadrature


def pending():
    solved = {
        r["uid"]
        for r in read(folder / "span.csv")
        if r["kind"] == "window" and int(r["constructed"])
    }
    return {
        r["uid"]
        for r in read(folder / "report.csv")
        if r["kind"] == "window" and r["state"] == "unknown"
    } - solved


def reverse():
    remaining = pending()
    if min(quadrature()) <= 0:
        raise ValueError("length condition")
    atlas = {}
    book = []
    for i, g, selected in problems():
        for entry, ep, sc in selected:
            uid = entry["uid"]
            if uid not in remaining or entry["kind"] != "window":
                continue
            remaining.remove(uid)
            name = sc[0]
            if name not in atlas:
                atlas[name] = IntegerCover(
                    name, 48, 256, (0.0, -0.12) if name == "hook11" else None
                )
            tic = now()
            r, certificate = prove(g, sc, atlas[name], 6)
            r.update(uid=uid, ms=ms(tic), map=entry["map"], name=name)
            if r["excluded"]:
                f = "time_" + hashlib.sha256(uid.encode()).hexdigest() + ".npz"
                disk = io.BytesIO()
                np.savez_compressed(disk, **certificate)
                atomic(folder / f, disk.getvalue())
                with np.load(folder / f, allow_pickle=False) as data:
                    y = data["potential"]
                    assert (
                        y[0] == 0
                        and y[3] > data["cap"]
                        and (y[data["v"]] <= y[data["u"]] + data["w"]).all()
                    )
                r.update(file=f, sha=sha(folder / f))
            book.append(r)
        print(
            "negative", i, len(book), sum(int(b["excluded"]) for b in book), flush=True
        )
    assert not remaining
    write(folder / "time_bounds.csv", book)


def reconstruct(g, sc, path, timeline, beta):
    c, t = ramps(path, beta)
    z = stretch(c, t, sc[2])
    timeline.update(ramp_time=t.sum(), original_time=sc[2].sum())
    if z is None:
        return "time_law"
    c, t = z
    ok, detail = check(g, sc, c, t)
    timeline["original_check"] = int(ok)
    if not ok:
        # A representation change only. Split every piece of the *same*
        # polynomial, retain original boundaries, and run every check again.
        c, t = restrict(c, t, np.repeat(t / 8.0, 8))
        ok, detail = check(g, sc, c, t)
    timeline.update(detail)
    if not ok:
        return "verification"
    file = "ramp_" + hashlib.sha256(timeline["uid"].encode()).hexdigest() + ".npz"
    disk = io.BytesIO()
    np.savez_compressed(disk, c=c, t=t, path=path)
    atomic(folder / file, disk.getvalue())
    with np.load(folder / file, allow_pickle=False) as data:
        assert check(g, sc, data["c"], data["t"])[0]
    timeline.update(
        file=file,
        sha=sha(folder / file),
        hash=hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest(),
    )
    return "verified"


def positive():
    remaining = pending()
    excluded = {
        r["uid"] for r in read(folder / "time_bounds.csv") if int(r["excluded"])
    }
    book = []
    for i, g, selected in problems():
        for v, e, sc in selected:
            uid = v["uid"]
            if v["kind"] != "window" or uid not in remaining:
                continue
            remaining.remove(uid)
            r = dict(uid=uid, name=sc[0], map=v["map"], excluded=int(uid in excluded))
            s = Solid(partition(sc[0])[0], g, gate=1)
            start = now()
            z, path, info = lookup(s, corners(g, e), 2, 16, True, 1, 120000.0, 600000)
            r.update(ms=ms(start), code=z, **info)
            if z == -1:
                raise RuntimeError("diagnostic timed out")
            if path is None:
                reason = "node_limit" if z == -3 else "front"
            else:
                assert np.max(abs(path[[0, -1]] - e)) < 1e-10
                reason = reconstruct(g, sc, path, r, 0.025)
            if reason == "verified" and uid in excluded:
                raise ArithmeticError(
                    "positive path inconsistent with published negative proof"
                )
            book.append(dict(**r, reason=reason))
        print("positive", i, collections.Counter(r["reason"] for r in book), flush=True)
    assert not remaining
    write(folder / "time_witnesses.csv", book)


if __name__ == "__main__":
    pin()
    for action in sys.argv[1:]:
        {"negative": reverse, "positive": positive}[action]()
