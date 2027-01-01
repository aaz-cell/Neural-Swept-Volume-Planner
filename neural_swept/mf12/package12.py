"""Make a local review bundle. No vendor checkout, external map or frozen environment."""
import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path("results/mf12")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    files=set(Path("docs").glob("mf12_*.md"))
    files.update(p for p in Path("neural_swept/mf12").rglob("*") if p.is_file() and p.suffix in
                 (".py",".sh",".cpp",".hpp",".h",".json",".md"))
    for glob in ("figures/*", "smoke/*.csv", "oracle/*.csv", "oracle/decision.json",
                 "tables/identity.csv","replay/figures/*","replay/tables/*/summary.csv",
                 "replay/tables/dyadic_axial.csv","replay/tables/B4_vs_B2*.csv",
                 "replay/fresh/wc3/lock.json","replay/fresh/wc3/dedup.csv",
                 "freeze/seal.json","freeze/platform.json","logs/seal-final.log","logs/cli-*.log",
                 "implicit/*.json","implicit/*/*/invocations.csv","implicit/*/*/sample.csv",
                 "implicit/*/*/run.json","realtime/adapter_checks.json","realtime/curve_errors.json",
                 "realtime/demos/*/report.json","realtime/demos/*/metrics.json","realtime/demos/native.*",
                 "runs/mechanism/*/summary.csv","runs/mechanism/*/paired.csv",
                 "runs/benchmark/*/geometry_summary.csv"):
        files.update(p for p in ROOT.glob(glob) if p.is_file())
    batches={}
    for summary in ROOT.glob("tables/*/*/summary.csv"):
        table=summary.parent
        home=ROOT/"runs"/table.relative_to(ROOT/"tables")
        cfg=home/"protocol.json"
        if not cfg.exists():
            raise FileNotFoundError(cfg)
        files.add(cfg)
        if cfg.with_suffix(".sha256").exists():
            files.add(cfg.with_suffix(".sha256"))
        for item in ("summary.csv","paired.csv","failures.csv","initial.csv","repeats.csv","*_round0_uid.csv"):
            files.update(table.glob(item))
        with summary.open() as source:
            metrics=[r for r in csv.DictReader(source) if r["scope"]=="all" and r["split"]!="pilot"]
        if not metrics:
            continue
        assert not any(int(x["wrong"]) for x in metrics)
        batches[str(home)]=dict(protocol_sha256=sha(cfg),measured=sum(int(x["n"]) for x in metrics),
                              certified=sum(int(x["passed"]) for x in metrics),
                              archive_veto=sum(int(x["veto"]) for x in metrics),
                              splits=sorted(set(x["split"] for x in metrics)),
                              rounds=sorted(set(int(x["rep"]) for x in metrics)),
                              budgets=sorted(set(int(x["cap"]) for x in metrics)))
    assert len((ROOT/"logs/seal-final.log").read_text().splitlines())==5
    assert not list((ROOT/"runs").glob("**/*.alert"))
    for record in csv.DictReader((ROOT/"figures/cases.csv").open()):
        src=Path(record["archive"])
        assert src.is_file() and record["curve"] in src.with_suffix(".json").read_text()
        files.update((src,src.with_suffix(".json")))
    manifest=dict(base="602e6b693749c4eb253996a768fe1fb641fd1ed6",
                  release="Local MF12 measured evidence. No raw third-party datasets or compiled libraries.",
                  batches=batches, raw_shards_index_sha256=sha(ROOT/"tables/shards.csv"),
                  sha256={str(p):sha(p) for p in sorted(files)})
    index=Path("docs/mf12_evidence.json")
    index.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    bundle=ROOT/"mf12_evidence.zip"
    tmp=bundle.with_suffix(".partial")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=6) as out:
        for f in sorted(files|{index}):
            out.write(f)
    with ZipFile(tmp) as out:
        assert out.testzip() is None
        for name,h in manifest["sha256"].items():
            assert hashlib.sha256(out.read(name)).hexdigest()==h
    os.replace(tmp,bundle)
    print(bundle, len(files)+1, bundle.stat().st_size,sha(bundle))


if __name__=="__main__":
    main()
