"""Additional prelocked out-of-map confirmation, with its own hash and CPU pool."""
import hashlib
import json
from pathlib import Path
import fresh12
import run12 as r
from protocol import sha, atomic


def main():
    load, batches = r.load, r.batches
    r.load = lambda s, rec: load(s, rec) if s == "pilot" else fresh12.load(s, rec)
    r.batches = lambda s: batches(s) if s == "pilot" else fresh12.batches(s)
    parents = {s: r.lock(s).name for s in ("benchmark", "hybrid")}
    r.CPUS = list(range(10))

    def lock(stage):
        stamp = dict(parent=parents[stage], method=r.spec(stage), rounds=3, budget_ms=35,
                     wc3=sha(fresh12.DATA/"wc3/lock.json"), runner=sha(__file__),
                     importer=sha(fresh12.__file__), maps=6, windows=130)
        raw = (json.dumps(stamp, sort_keys=True, indent=2)+"\n").encode()
        h = hashlib.sha256(raw).hexdigest()
        path = r.ROOT/"runs"/stage/h[:12]
        path.mkdir(exist_ok=True)
        if (path/"protocol.json").exists():
            assert (path/"protocol.json").read_bytes() == raw
        else:
            atomic(path/"protocol.json",raw)
            atomic(path/"protocol.sha256",(h+"  protocol.json\n").encode())
        print("wc3", stage, path, flush=True)
        return path

    r.lock = lock
    for stage in parents:
        r.run(stage, fresh12.SPLITS,[35],3,len(r.CPUS))
        from report12 import process
        process(lock(stage))


if __name__ == "__main__":
    main()
