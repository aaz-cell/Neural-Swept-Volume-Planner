"""Paired effect of only the clearance envelope in the integer replay."""

from protocol import *


def compare():
    output = []
    for file in sorted((OUT / "dyadic").glob("*.csv")):
        path = OUT / "dyadic_axial" / file.name
        if not path.exists():
            raise RuntimeError("missing " + str(path))
        a = read(file)
        b = read(path)
        keys = ["uid", "coef_sha", "method", "grid_sha", "body_sha", "archive_sha"]

        def index(rows):
            r = {tuple(row[k] for k in keys): row for row in rows}
            assert len(r) == len(rows)
            return r

        x = index(a)
        y = index(b)
        assert x.keys() == y.keys()
        for (m,), group0 in group(a, "method").items():
            results = {}
            for name, batch in [
                ("sphere", group0),
                ("axis", [y[tuple(row[k] for k in keys)] for row in group0]),
            ]:
                results[name + "_unresolved"] = sum(j["status"] != "ok" for j in batch)
                for k in ["intervals", "pairs", "proof_ms"]:
                    values = [float(j[k]) for j in batch]
                    results[name + "_" + k] = np.mean(values)
                    results[name + "_max_" + k] = max(values)
            output.append(dict(tag=file.stem, method=m, n=len(group0), **results))
    write(OUT / "tables/tube_compare.csv", output)
    print(
        "Empirical totals with same maps, bodies and coefficients",
        sum(r["n"] for r in output),
    )
    print("Initial work limit 500k. Axial cap 10M, count above 500k is reported below.")
    overlap = [
        (r["tag"], r["method"]) for r in output if r["axis_max_intervals"] > 500000
    ]
    print("Geometric count above 500k", overlap)
    full = []
    for file in sorted((OUT / "dyadic").glob("*.csv")):
        full += read(OUT / "dyadic_axial" / file.name)
    print(
        "All-in intervals above 500k",
        sum(int(r["intervals"]) + int(r["dynamic"]) > 500000 for r in full),
    )


if __name__ == "__main__":
    compare()
