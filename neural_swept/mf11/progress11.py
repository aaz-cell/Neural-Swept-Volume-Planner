from protocol import *


def report(tag, ref=None):
    a = read(OUT / (tag + ".csv"))
    r = read(OUT / (ref + ".csv")) if ref else a
    return a, r


def paired(tag, ref=None, base="cut"):
    a, r = report(tag, ref)
    out = []
    b = {v["uid"]: v for v in r if v["method"] == base}
    for (m,), g in group(a, "method").items():
        keep = [v for v in g if v["uid"] in b]
        for name, h in list(group(keep, "dataset").items()) + [(("all",), keep)]:
            if not h:
                continue
            y = np.array([int(v["success"]) for v in h])
            x = np.array([int(b[v["uid"]]["success"]) for v in h])
            avg = lambda k: np.mean([float(v.get(k) or 0) for v in h])
            t = np.array([float(v["ms"]) for v in h])
            row = dict(
                tag=tag,
                base=base,
                dataset=name[0],
                method=m,
                N=len(h),
                y=int(y.sum()),
                x=int(x.sum()),
                win=int((y > x).sum()),
                loss=int((y < x).sum()),
                ms=t.mean(),
                p95=np.percentile(t, 95),
                queries=avg("queries"),
                steps=avg("steps"),
                active=avg("active"),
                area=avg("area_checks"),
                audit=avg("audit_ms"),
                wrong=sum(int(v.get("wrong") or 0) for v in h),
                reasons=json.dumps(collections.Counter(v["reason"] for v in h)),
            )
            out.append(row)
            if name[0] == "all":
                print(
                    m,
                    len(h),
                    row["y"],
                    row["x"],
                    row["win"],
                    row["loss"],
                    *(
                        round(row[k], 3)
                        for k in [
                            "ms",
                            "p95",
                            "queries",
                            "steps",
                            "active",
                            "area",
                            "audit",
                            "wrong",
                        ]
                    )
                )
    write(OUT / "progress" / (tag + "_vs_" + base + ".csv"), out)


if __name__ == "__main__":
    paired(*sys.argv[1:])
