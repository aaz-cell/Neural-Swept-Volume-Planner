"""Independent checks & call tracing. Output library is isolated from timed runs."""
import ctypes as ct
import difflib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parent
R = F.parents[2] / 'results/mf12/realtime'
U = R.parent / 'vendor/realtime'
B = R / 'build/traced'
P = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
I = ct.c_int
NAMES = ['getTrueSDFofBsplineSweptVolume', 'getSDFofBsplineSweptVolume',
         'choiceBsplineTInit', 'gradientDescentBspline', 'getGradPrelAtTimeStampBspline',
         'getSDFAtTimeStampBspline', 'getSDF_DOTAtTimeStampBspline', 'GSIP']


def instrument():
    """Increment counters on entry in a separate build. Never modify vendor."""
    B.mkdir(exist_ok=True, parents=True)
    (B / 'swept_volume').mkdir(exist_ok=True)
    patch = []
    src = U / 'src/swept_volume/include/swept_volume/swept_volume_manager.hpp'
    for path, dst, ids in [(src, B / 'swept_volume'/src.name, (0,1,2,4,5,6,7)),
                           (R/'build/upstream_backend.inc', B/'upstream_backend.inc', (3,))]:
        text = raw = path.read_text()
        for i in ids:
            match = 'void initSet' if i == 7 else 'sv_manager::'+NAMES[i]
            start = text.index('{', text.index(match+'(')) + 1
            text = text[:start] + f'\n    ++entries[{i}];' + text[start:]
        patch.extend(difflib.unified_diff(raw.splitlines(True), text.splitlines(True),
                                          fromfile=path.name,tofile=dst.name))
        dst.write_text(text)
    (R / 'counters.patch').write_text(''.join(patch))
    (B / 'trace.cpp').write_text('static long entries[8];\n'
        'extern "C" __attribute__((visibility("default"))) long* counts(){return entries;}\n'
        '#include "query.cpp"\n' + """
extern "C" __attribute__((visibility("default")))
double sample(int n,const double*c,const double*t,int k,const double*u,double*out){
    Bspline curve(n,c,t);
    for(int i=0;i<k;++i){
        Eigen::Vector3d p,v;
        curve.getPosAndVel(u[i],p,v);
        Eigen::Map<Eigen::Vector3d>(out+6*i)=p;
        Eigen::Map<Eigen::Vector3d>(out+6*i+3)=v;
    }
    return curve.getTotalDuration();
}
""")
    subprocess.run(['g++','-std=c++17','-O3','-DNDEBUG','-DEIGEN_DONT_PARALLELIZE',
                    '-shared','-fvisibility=hidden','-fPIC','-I'+str(B),'-I'+str(F),
                    '-I'+str(F/'compat'),'-I'+str(U/'src/utils/include'),'-I/usr/include/eigen3',
                    str(B/'trace.cpp'), '-o',str(B/'trace.so')],check=True)


def load(path):
    lib=ct.CDLL(str(path))
    lib.mf12_query.argtypes=[I,P,I,P,P,I,P,I,P]
    lib.mf12_query.restype=I
    return lib


def pv_checks(tr):
    tr.sample.argtypes=[I,P,P,I,P,P]
    tr.sample.restype=ct.c_double
    rng=np.random.default_rng(120625)
    stats=dict(max_position=0.,max_velocity=0.,max_duration=0.,samples=0,seed=120625)
    for n in [1,2,5,10,20,50]:
        t=rng.uniform(.03,1.8,n)
        knots=np.r_[0.,np.cumsum(t)]
        c=rng.normal(size=(n,6,3))
        u=np.r_[knots,rng.uniform(0.,knots[-1],1024)]
        out=np.empty((len(u),6))
        duration=tr.sample(n,c,t,len(u),u,out)
        idx=np.minimum(n-1,np.searchsorted(knots[1:],u,side='right'))
        s=u-knots[idx]
        basis=s[:,None]**np.arange(6)
        p=np.einsum('ij,ijk->ik',basis,c[idx])
        v=np.einsum('ij,ijk->ik',basis[:,:-1]*np.arange(1,6),c[idx,1:])
        stats['max_position']=max(stats['max_position'],np.max(np.abs(p-out[:,:3])))
        stats['max_velocity']=max(stats['max_velocity'],np.max(np.abs(v-out[:,3:])))
        stats['max_duration']=max(stats['max_duration'],abs(duration-sum(t)))
        stats['samples']+=len(u)
    assert max(stats[k] for k in ('max_position','max_velocity','max_duration'))<1e-10,stats
    return stats


def main():
    instrument()
    tr=load(B/'trace.so')
    tr.counts.restype=ct.POINTER(ct.c_long)
    counts=np.ctypeslib.as_array(tr.counts(),shape=(len(NAMES),))
    lib=load(R/'libmf12_realtime.so')
    v=np.array([[-.2,-.1],[.2,-.1],[.2,.1],[-.2,.1]])
    c=np.zeros((2,6,3))
    c[0,0,0]=-1
    c[:,1,0]=1
    t=np.ones(2)
    def call(plugin,p,mode,footprint=v,curve=c,dt=t,expect=0):
        p=np.ascontiguousarray(np.atleast_2d(p),dtype=float)
        out=np.empty((len(p),4))
        ret=plugin.mf12_query(len(footprint),footprint,len(curve),curve,dt,len(p),p,mode,out)
        assert ret==expect,ret
        return out
    rows=[]
    for mode in [0,1]:
        for y in [.36,.04,-.04,-.36]:
            p=np.array([.016,y])
            counts.fill(0)
            result=call(lib,p,mode)
            np.testing.assert_array_equal(result,call(tr,p,mode))
            d,ts,gx,gy=result[0].tolist()
            grad=[(call(lib,p+eps,mode)[0,0]-call(lib,p-eps,mode)[0,0])/2e-5
                  for eps in 1e-5*np.eye(2)]
            rows.append(dict(mode=mode,query=p.tolist(),distance=d,time_s=ts,gradient=[gx,gy],
                             exact=abs(y)-.1,fd=grad,calls=dict(zip(NAMES,counts.tolist()))))
            assert counts[0]==mode and counts[7]==(mode and abs(y)<.1)
            assert counts[1]==counts[2]==counts[3]
            if not mode or abs(y)>.1:
                np.testing.assert_allclose([d,gx,gy],[abs(y)-.1,0,np.sign(y)],atol=1e-7)
    # Local-to-world gradient, time, orientation and endpoint conventions.
    theta=.61
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    shifted=c.copy()
    shifted[:,:,:2]=c[:,:,:2]@rot.T
    shifted[:,0,2]=theta
    for mode in [0,1]:
        d,ts,gx,gy=call(lib,rot@np.array([1.32,.0]),mode,curve=shifted)[0]
        np.testing.assert_allclose([d,ts,gx,gy],[.12,2.,*rot[:,0]],atol=2e-7)
    assert np.isnan(call(lib,[np.inf,0],1)).all()
    assert np.isnan(call(lib,[1.,.2],1,dt=np.array([100.,200.]),expect=3)).all()
    # Analytic convex minimizer establishes that adapter and callback are wired.
    opt=ct.CDLL(str(R/'libmf12_lbfgs.so')).mf12_optimize
    ptr=ct.POINTER(ct.c_double)
    sig=ct.CFUNCTYPE(ct.c_double,I,ptr,ptr)
    opt.argtypes=[I,P,sig,I]
    it=[]
    @sig
    def f(n,x,g):
        x=np.ctypeslib.as_array(x,shape=(n,))
        d=x-np.array([.12,2.34])
        np.ctypeslib.as_array(g,shape=(n,))[:]=d
        it.append(x.tolist())
        return .5*d@d
    x=np.zeros(2)
    rc=opt(2,x,f,20)
    np.testing.assert_allclose(x,[.12,2.34],atol=1e-6)
    report=dict(pv=pv_checks(tr),query=rows,lbfgs=dict(rc=rc,x=x.tolist(),eval=it))
    (R/'adapter_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
