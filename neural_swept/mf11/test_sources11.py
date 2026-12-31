"""Preflight the complete distribution, including old experiments with split names.

No project imports, no downloads, no hardware discovery. Run with python3 -I.
"""

import ast, json, re, subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC = {
    "paired_report11": "evidence budgets process",
    "portal_negative11": "review cross_bound split_graph",
    "barrier11": "verify tasks winding",
    "evidence11": "join tests verify",
    "span_original11": "rerun enlarged",
    "span11": "trial corners run",
    "baseplots11": "checks sealed witness",
    "paper11": "build",
    "restore11": "main",
    "reconstruct11": "test",
    "entry11": "",
    "after11": "run clear",
    "referral11": "handoff",
    "reserve_qp11": "tests attempt allowance",
    "reserve11": "bounds test run",
    "reserve_check11": "replay",
}


def check(folder, api):
    counts = Counter()
    methods = {}
    programs = {x.name for x in folder.iterdir() if x.is_file()}
    for file in sorted(folder.iterdir()):
        if not file.is_file():
            continue
        if file.suffix == ".py":
            source = file.read_bytes()
            obj = ast.parse(source, filename=str(file))
            compile(obj, filename=str(file), mode="exec")
            methods[file.stem] = {
                r.name
                for r in obj.body
                if isinstance(r, (ast.FunctionDef, ast.ClassDef))
            }
        if file.suffix == ".sh":
            subprocess.run(["bash", "-n", str(file)], check=True)
            for k in re.findall(
                r"\$F/([\w.-]+\.(?:sh|py|cpp|hpp|json))\b", file.read_text()
            ):
                if k not in programs:
                    raise FileNotFoundError((file, k))
        if file.suffix == ".json":
            json.loads(file.read_text())
        counts[file.suffix] += 1
    for name, minimum in api.items():
        if name not in methods or not set(minimum.split()).issubset(methods[name]):
            raise ValueError(("historical module shadowed", name, minimum))
    # The historical publication and new cold runs must call this arm by
    # the same name in the solver, trajectory audit and proof linkage.
    plan = (folder / "phases11.sh").read_text()
    audit = (folder / "late11.sh").read_text()
    expected = 'pinned dual_pilot "$F/ledger11.py" dual_pilot dev'
    link = ast.parse((folder / "noncontradiction11.py").read_bytes())
    labels = {n.value for n in ast.walk(link) if isinstance(n, ast.Constant)}
    if (
        plan.count(expected) != 1
        or audit.count(" cert_dev dual_pilot parity_dev") != 1
        or not {"dual_full", "dual_pilot", "dual_dev"}.issubset(labels)
    ):
        raise ValueError("dual development arm has inconsistent archive names")
    portable = json.loads((folder / "evidence11.json").read_text())
    kit = set(portable["programs"])
    if len(kit) != len(portable["programs"]) or not kit.issubset(programs):
        raise ValueError("portable source list")
    for k in kit:
        if not k.endswith(".py"):
            continue
        for ref in re.findall(
            r'["\']([\w.-]+11\.(?:py|json))["\']', (folder / k).read_text()
        ):
            if ref in programs and ref not in kit:
                raise ValueError(("isolated import missing", k, ref))
    return dict(counts), len(kit)


if __name__ == "__main__":
    print(check(ROOT, PUBLIC))
