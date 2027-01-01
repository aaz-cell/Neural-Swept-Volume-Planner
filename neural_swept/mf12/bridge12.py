"""Only official library calls for SVSDF. Common fixed-time polynomial convention."""
import ctypes as ct
from functools import lru_cache
from time import perf_counter as clock
import numpy as np
from solid11 import arr,ptr,adjoint,control,NX,NY,SEG,YAW,TIME,DIST,OX,OY
from tasks12 import ROOT

INT, PTR=ct.c_int,ct.c_void_p
CALL=ct.CFUNCTYPE(ct.c_double,INT,PTR,PTR)
ENGINES=("implicit","realtime")

@lru_cache(None)
def native(engine):
    assert engine in ENGINES
    lib=ct.CDLL(str(ROOT/engine/f"libmf12_{engine}.so"),mode=ct.RTLD_LOCAL)
    lib.mf12_query.argtypes=[INT,PTR,INT,PTR,PTR,INT,PTR,INT,PTR]
    lib.mf12_query.restype=INT
    return lib

def query(engine,body,c,t,points,mode=1):
    b,c,t,p=map(arr,(body,c,t,points))
    if b.ndim!=2 or b.shape[1]!=2 or t.ndim!=1 or c.shape!=(len(t),6,3) or p.shape!=(len(p),2):
        raise ValueError("invalid ABI shape")
    out=np.empty((len(p),4))
    code=native(engine).mf12_query(len(b),ptr(b),len(t),ptr(c),ptr(t),len(p),ptr(p),mode,ptr(out))
    if code:raise ValueError((engine,"interface",code))
    return out

def rows(c,t,p,out):
    """Envelope derivative from the active time. Only valid on a stable single branch."""
    tau=out[:,1]
    if not np.isfinite(out).all() or np.any(tau< -1.e-7) or np.any(tau>sum(t)+1.e-7):
        raise ValueError("invalid upstream result")
    ix=np.minimum(np.searchsorted(t.cumsum(),tau),len(t)-1)
    u=tau-np.r_[0.,t.cumsum()][ix]
    power=u[:,None]**np.arange(6)
    a=np.einsum("ij,ijk->ik",power,c[ix])
    h=np.zeros((len(ix),13))
    h[:,SEG]=ix
    h[:,TIME]=u
    h[:,DIST]=out[:,0]
    h[:,NX:NY+1]=-out[:,2:]
    diff=p-a[:,:2]
    h[:,YAW]=diff[:,0]*h[:,NY]-diff[:,1]*h[:,NX]
    h[:,OX:OY+1]=p
    return h

@lru_cache(None)
def optimizer(engine):
    name = "lmbm" if engine=="implicit" else "lbfgs"
    lib=ct.CDLL(str(ROOT/engine/f"libmf12_{name}.so"),mode=ct.RTLD_LOCAL)
    return lib.mf12_optimize

def optimize(engine,x,f,steps):
    opt=optimizer(engine)
    opt.argtypes=[INT,PTR,CALL,INT]
    opt.restype=INT
    errors=[]
    def wrap(n,xp,gp):
        view=lambda p:np.ctypeslib.as_array((ct.c_double*n).from_address(p))
        g=view(gp)
        try:
            v,grad=f(view(xp))
            g[:]=grad
            if not np.isfinite(v) or not np.isfinite(g).all():
                raise ArithmeticError("invalid objective")
            return float(v)
        except Exception as e:
            if not errors:errors.append(e)
            g.fill(0.)
            return 1.e12
    rc=opt(len(x),ptr(x),CALL(wrap),steps)
    if errors:raise errors[0]
    return rc

def probes():
    from protocol import partition,coeff,write
    b=partition("rect")[0]
    t=np.array([2.])
    c=np.zeros((1,6,3))
    cases=[]
    def case(tag,c,t,p,d):cases.append((tag,c.copy(),t.copy(),np.array(p),d))
    case("static",c,t,[[.08,.16],[.09,.52],[.40,.12]],[-.14,.22,0.])
    c[0,1,0]=1.
    case("straight",c,t,[[1.,.13],[1.,.393],[1.,.389],[2.52,0]],[-.17,.093,.089,.12])
    u=np.vstack([c,c]);u[1,0,0]=2.;u[1,1,0]=-1.
    case("return",u,np.repeat(t,2),[[1.,.11],[1.,.53]],[-.19,.23])
    c[:]=0.
    c[0,0,2]=3.
    c[0,1,2]=np.pi
    case("spin",c,t,[[.31,.0],[.0,.6]],[-.19,.1])
    result=[]
    for engine in ENGINES:
        for tag,C,T,p,D in cases:
            for mode in [0,1]:
                tic=clock()
                z=query(engine,b,C,T,p,mode)
                dt=(clock()-tic)*1e6
                for point,(d,s,x,y),ref in zip(p,z,D):
                    result.append(dict(engine=engine,mode=mode,case=tag,p=point.tolist(),d=d,reference=ref,
                                       abs_err=abs(d-ref),ts=s,nx=x,ny=y,batch_us=dt))
    write(ROOT/"smoke/analytic.csv",result)
    # Derivatives on the sole smooth top edge at the centre time.
    # Include one sided values to expose direction switches for ties.
    T=np.array([1.,1.])
    C=coeff(np.array([[0.,-.42,0.],[1.,0.,0.],[2.,-.42,0.]]),T)
    J=control(T)
    checks=[]
    for engine in ENGINES:
        for edge,p in [("outside",[1.08,.52]),("inside",[1.08,.17]),("switch",[1.,0.])]:
            p=np.array([p])
            o=query(engine,b,C,T,p)
            analytic=adjoint(rows(C,T,p,o),J,1.)[0]
            for k in range(3):
                eps=1.e-3
                delta=J@(np.eye(3)[k:k+1]*eps)
                l,r=[query(engine,b,C+s*delta,T,p)[0,0] for s in [-1,1]]
                checks.append(dict(engine=engine,feature=edge,axis=k,derivative=analytic[k],left=(o[0,0]-l)/eps,
                                   right=(r-o[0,0])/eps,central=(r-l)/(2*eps) if edge=="outside" or edge=="inside" else None))
    write(ROOT/"smoke/derivative.csv",checks)
    print(result[:2],checks,flush=True)
if __name__=="__main__": probes()
