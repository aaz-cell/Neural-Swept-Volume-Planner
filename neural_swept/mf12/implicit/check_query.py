"""In-process geometry/test-only PVA conversions and analytic sanity tests."""
import os, json, ctypes as ct, time
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parents[3]/'results/mf12/implicit'
point=ct.POINTER(ct.c_double)
def load(lib,fn):
    op=getattr(ct.CDLL(str(out/lib)),fn)
    op.argtypes=[ct.c_int,point,ct.c_int,point,point,ct.c_int,point,ct.c_int,point]
    op.restype=ct.c_int
    return op

def invoke(op,poly,c,t,q,mode,cols=4,expected=0):
    def ptr(a):
        return np.require(a,dtype=np.float64,requirements='C').ctypes.data_as(point)
    r=np.empty((len(q),cols))
    ret=op(len(poly),ptr(poly),len(t),ptr(c),ptr(t),len(q),ptr(q),mode,ptr(r))
    assert ret==expected,ret
    return r

op=load('libmf12_implicit.so','mf12_query')
poly=np.array([[-.4,-.2],[.4,-.2],[.4,.2],[-.4,.2]])
c=np.zeros((1,6,3))
c[0,0]=[0.,0.,np.pi*.5]
c[0,1]=[1.,0.,0.]
t=np.array([1.])
q=np.array([[.5,.21],[.5,.58],[.5,-.59],[1.5,.12]])
record={'poly':poly.tolist(),'c':c.tolist(),'T':t.tolist(),'xy':q.tolist()}
for mode in (0,1):
    a=invoke(op,poly,c,t,q,mode)
    print('mode',mode,a)
    assert np.all(np.isfinite(a))
    assert np.all((0<=a[:,1])&(a[:,1]<=1))
    assert a[0,0] < 0
    assert np.max(abs(a[1:,0]-[.18,.19,.3]))<1e-5
    assert np.max(abs(a[1:,2:]-[[0,1],[0,-1],[1,0]]))<1e-6
    eps=1e-6
    fd=np.stack([(invoke(op,poly,c,t,q+e,mode)[:,0]-invoke(op,poly,c,t,q-e,mode)[:,0])/(2*eps) for e in eps*np.eye(2)],axis=1)
    err=abs(fd-a[:,2:])
    print('gradient error',err.max(axis=1))
    assert err[1:].max()<1e-6
    assert np.isnan(invoke(op,poly,c,t,[[np.nan,0]],mode)).all()
    assert np.isnan(invoke(op,poly,c,[300.],q,mode,expected=3)).all()
    times=[]
    for j in range(11):
        t0=time.perf_counter_ns()
        repeat=invoke(op,poly,c,t,np.tile(q,(12,1)),mode)
        times.append((time.perf_counter_ns()-t0)/1000/len(repeat))
        assert np.array_equal(np.tile(a,(12,1)),repeat)
    record[mode]={'d_t_g':a.tolist(),'fd_g':fd.tolist(),'err_g':err.tolist(),'median_us_per_point':float(np.median(times))}
(out/'queries.json').write_text(json.dumps(record,indent=2)+'\n')
op=load('trace/libpva.so','mf12_pva')
seed=126712
rng=np.random.default_rng(seed)
err=np.zeros(10)
rows=0
for n in (1,2,5,9,21):
    for _ in range(4):
        c=rng.normal(size=(n,6,3))
        t=rng.uniform(.3,1.5,n)
        starts=np.r_[0,np.cumsum(t)[:-1]]
        local=np.column_stack([np.full(n,1e-7),rng.random((n,9))*t[:,None],t-1e-7])
        local[0,0]=0
        ts=(starts[:,None]+local).reshape(-1)
        r=invoke(op,poly,c,t,np.stack([ts,ts],axis=-1),0,cols=10)
        target=np.empty_like(r)
        target[:,0]=t.sum()
        for k in range(3):
            deriv=np.polynomial.polynomial.polyder(c,k,axis=1)
            values=np.einsum('ntl,nld->ntd',local[:,:,None]**np.arange(deriv.shape[1]),deriv)
            target[:,1+k*3:4+k*3]=values.reshape(-1,3)
        err=np.maximum(err,np.abs(target-r).max(axis=0))
        rows+=len(ts)
print(rows,err)
assert np.max(err)<1e-9
(out/'pva.json').write_text(json.dumps({'seed':seed,'n_times':rows,'max_abs_T_P_V_A':err.tolist()},indent=2)+'\n')
