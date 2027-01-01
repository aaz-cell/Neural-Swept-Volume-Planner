import ctypes as c
from pathlib import Path
import json

libdir=Path(__file__).resolve().parents[3]/'results/mf12/implicit'
p=c.POINTER(c.c_double)
callback=c.CFUNCTYPE(c.c_double,c.c_int,p,p)
run=c.CDLL(str(libdir/'libmf12_lmbm.so')).mf12_optimize
run.argtypes=[c.c_int,p,callback,c.c_int]
results=[]
for k in (1,2,4,8,16,40):
    x=(c.c_double*3)(2.,1.,0.)
    costs=[]
    @callback
    def objective(n,x,g):
        cost=0.
        for j in range(n):
            y=x[j]-j
            g[j]=(j+1)*y
            cost+=.5*(j+1)*y*y
        costs.append(cost)
        return cost
    status=run(3,x,objective,k)
    results.append(dict(maxiter=k,status=status,losses=costs,x=list(x)))
    print(k,status,len(costs),costs[-1],list(x))
assert costs[-1]<1e-5
(libdir/'lmbm.json').write_text(json.dumps(results,indent=2)+'\n')
