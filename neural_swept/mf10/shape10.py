from net10 import *


def job(args):
    (i,) = args
    rows = []
    for sp in ("ID", "Scale", "Polygon"):
        sc, m = scene(sp, i, 54000000)
        if sp != "ID":
            # Same route and environment; only the body varies. No outcome filtering.
            sc = (sc[0], *scene("ID", i, 54000000)[0][1:])
        for key in ["B2", "B3", "B5", "C0", "C4", "C5", "C6"]:
            r, c = repair(sc, key, np.inf)
            rows.append(dict(shape=sp, idx=i, method=key, body=sc[0], **r))
    return rows


if __name__ == "__main__":
    warm()
    write(
        "shape",
        [
            r
            for group in runbatch("shape", [(i,) for i in range(100)], job)
            for r in group
        ],
    )
