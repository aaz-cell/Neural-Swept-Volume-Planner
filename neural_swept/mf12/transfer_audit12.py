"""Additional integer and threshold replays for external and held-out maps."""
import audit12 as audit
from pathlib import Path
import json, sys, multiprocessing
from report12 import process
from protocol import write


def main(path):
    if (path/"wc3").exists():
        import fresh12 as api
    else:
        import external12 as api
    audit.load=api.load
    with multiprocessing.Pool(12) as pool:
        for split in api.SPLITS:
            inputs=api.batches(split)
            jobs=[(path,split,b) for b in inputs]
            for i,_ in enumerate(pool.imap_unordered(audit.check,jobs),1):
                if i%5==0:print(split,i,len(jobs),flush=True)
            data=[]
            for _,_,item in jobs:
                data+=json.loads((path/"quality"/split/f"{item['key']}.json").read_text())
            write(path/f"{split}_quality.csv",data)
            print("checked",split,len(data),flush=True)
    process(path)


if __name__=="__main__":
    for folder in sys.argv[1:]:
        main(Path(folder))
