"""Reproduce a public problem by manifest key or a synthetic test example."""

from public10 import *
from net10 import repair, sample

if __name__ == "__main__":
    geometry()
    d, f, i, key = sys.argv[1:5]
    if d == "test":
        sc, _ = sample(d, int(i))
        r, c = repair(sc, key, np.inf)
        print(r)
    else:
        job = next(t for t in spec() if t[0] == d and str(t[1]) == f)
        grid = dataset(*job[:2])[0].setup()
        path = O / "inputs" / ("_".join(map(str, job)) + ".pkl")
        meta, sc = next(
            (m, s) for m, s in pickle.loads(path.read_bytes()) if str(m["id"]) == i
        )
        print(meta)
        if sc is not None:
            row, c = repair(sc, key, np.inf)
            print(row)
            if c is not None:
                body = partition(sc[0])[0]
                gate = certify(grid, body, c, sc[2])
                print(gate)
                if gate[0] == "ok":
                    audit_grid(grid, body, c, sc[2])
