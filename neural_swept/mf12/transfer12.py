"""MF11 external regression sets, run separately after the primary protocol."""
import run12 as r
from tasks12 import *
import external12
from protocol import sha, dump,atomic
import sys
def main():
    api=external12
    if len(sys.argv)>1:
        import importlib
        api=importlib.import_module(sys.argv[1])
    # No code changes to any frozen loader; separate worker module globals.
    orig_l,orig_b=r.load,r.batches
    r.load=lambda s,rec:orig_l(s,rec) if s=="pilot" else api.load(s,rec)
    r.batches=lambda s:orig_b(s) if s=="pilot" else api.batches(s)
    parent=r.lock
    def lock(k):
        path=parent(k)
        stamp=dict(parent=path.name,external={d:sha(api.DATA/d/"manifest.json") for d in api.SPLITS},
                   bridge=sha(api.__file__),runner=sha(__file__))
        h=hashlib.sha256(json.dumps(stamp,sort_keys=True).encode()).hexdigest()
        p=ROOT/"runs"/"external"/h[:12]
        dump(p/"protocol.json",stamp)
        print("external batch",p,flush=True)
        return p
    r.lock=lock
    r.run("benchmark",api.SPLITS,[35],1,32)
if __name__=="__main__": main()
