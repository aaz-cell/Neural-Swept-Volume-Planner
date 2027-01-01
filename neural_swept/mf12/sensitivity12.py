"""One-sided probes on actual pilot contacts. Diagnostics only. Never tune triggers here."""
from bridge12 import rows, adjoint, query
from tasks12 import ROOT, batches, partition
from protocol import read, write, group
import json
import numpy as np


def main():
    root=ROOT/"oracle"
    tasks={v["uid"]:v for f in batches("pilot") for v in f["tasks"]}
    probes=[]
    for r in read(root/"counterfactual.csv"):
        d=json.loads(r["details"])
        if "valid" not in d: continue
        name=tasks[r["uid"]]["name"]
        b=partition(name)[0]
        R=np.linalg.norm(b,axis=1).max()
        with np.load(root/f"{r['uid']}_{r['step']}.npz") as data:
            c,t,J=(data[k] for k in ("c","t","J"))
        p=np.array(d["points"])[d["legal"]]
        z=np.array(d["returned"])
        for j,ok in enumerate(d["valid"]):
            if not ok: continue
            a=adjoint(rows(c,t,p[j:j+1],z[j:j+1]),J,R)[0]
            slope=np.linalg.norm(a)
            if slope<1e-10: continue
            # Perturb the scaled support sequence along the predicted ascent direction.
            v=J@(a.reshape(-1,3)/slope/[1.,1.,R])
            eps=.001
            l,u=[query(r["kind"],b,c+sign*eps*v,t,p[j:j+1])[0] for sign in (-1,1)]
            right=(u[0]-z[j,0])/eps
            left=(z[j,0]-l[0])/eps
            probes.append(dict(uid=r["uid"],iteration=r["step"],point=j,engine=r["kind"],
                               distance=z[j,0],pred=slope,plus=right,minus=left,
                               opposite=int(right<0),err=abs(right-slope),
                               time_jump=max(abs(l[1]-z[j,1]),abs(u[1]-z[j,1]))))
    write(root/"one_sided.csv",probes)
    for (e,),data in group(probes,"engine").items():
        print(e,len(data),sum(r["opposite"] for r in data),
              np.percentile([r["err"] for r in data],[50,90,99]),
              sum(r["time_jump"]>.1 for r in data))


if __name__=="__main__":
    main()
