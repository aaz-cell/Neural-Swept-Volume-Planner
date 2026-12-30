"""Validate the measured tables and package research outputs without third-party maps."""

from pathlib import Path
import csv
import hashlib
import json
import os
import zipfile

out = Path(os.getenv("MF9_OUT", "results/mf10"))
models = Path(os.getenv("MF10_MODEL", "models/mf10"))


def check():
    counts = dict(
        paired=7000,
        frozen_steps=5000,
        pinned=9170,
        public=26950,
        transfer=5895,
        shape=2100,
        regression=42700,
        training=378,
        front_audit=336,
        extra=5040,
    )
    for tag, n in counts.items():
        with (out / (tag + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == n, tag
        for r in rows:
            if r.get("success") == "1":
                assert (
                    r["reason"] == "ok"
                    and r["wrong"] == "0"
                    and float(r["lower"]) >= 0.09
                )
                if "grid_reason" in r:
                    assert r["grid_reason"] == "ok" and float(r["grid_lower"]) >= 0.09
    for suffix in ["png", "pdf", "svg"]:
        assert len(list((out / "figures").glob("Fig*." + suffix))) == 15
    assert len(list(models.glob("*.npz"))) == 21
    return counts


if __name__ == "__main__":
    counts = check()
    files = [
        (f, "results/mf10/" + str(f.relative_to(out)))
        for f in out.glob("*")
        if f.suffix in (".csv", ".json", ".log") and f.is_file()
    ]
    files += [
        (f, "results/mf10/figures/" + f.name)
        for f in (out / "figures").glob("*")
        if f.is_file()
    ]
    files += [(f, "models/mf10/" + f.name) for f in models.glob("*.npz")]
    files += [
        (f, "neural_swept/mf10/" + f.name)
        for f in Path(__file__).parent.glob("*")
        if f.is_file()
    ]
    files += [
        (f, str(f))
        for f in [
            *Path("docs").glob("neural_swept_mf10*.md"),
            Path("docs/neural_swept_paper_outline.md"),
        ]
    ]
    manifest = {}
    with zipfile.ZipFile(out / "mf10_report.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path, name in files:
            z.write(path, name)
            manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        z.writestr("checksums.json", json.dumps(manifest, indent=2))
    print("Checked", counts, len(files), "files")
