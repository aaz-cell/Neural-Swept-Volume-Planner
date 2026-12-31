"""Continuous motion templates and per-neighborhood connectivity compression.
All timed runs include stencil construction, route retrieval and revalidation.
"""
from front11 import *
from flow11 import limits
tiles=ct.CDLL(str(OUT/'tiles11.so')).tile11
tiles.argtypes=[P]+[I]*5+[D,P,I,P]
tiles.restype=I

def attempt(g,task,name,f=4,k=16,together=False,cap=500.,record=None):
 start=now()
 ep=np.c_[g.world(np.array(task[1:3])),np.full(2,g.origin[2])]
 s=Solid(partition(name)[0],g,gate=2)
 r=collections.Counter()
 if s.query(ep,.1)[:,0].min()<SAFE:return finish(s,g,None,None,ep,r,'endpoint',start,cap)
 z=np.empty((65536,3));info=np.zeros(4)
 ids=[int(np.ravel_multi_index(q,g.a.shape)) for q in task[1:3]]
 code=tiles(s.handle,*ids,f,k,int(together),max(0.,cap-ms(start))*.001,ptr(z),len(z),ptr(info))
 r.update(expanded=int(info[0]),patterns=int(info[1]),templates=int(info[2]),links=int(info[3]),found=code,front_ms=ms(start))
 if code==-3:raise ValueError('inconsistent internal component')
 if code<=0:return finish(s,g,None,None,ep,r,{-1:'timeout',-2:'limit',0:'front'}[code],start,cap)
 p=z[:code].copy();p[:,2]=np.unwrap(p[:,2])
 assert np.allclose(p[[0,-1],:2],ep[:,:2],atol=1e-9,rtol=0.)
 d=np.abs(np.diff(p,axis=0))
 r['mixed_edges']=np.sum((d[:,2]>1.e-9)&((d[:,0]+d[:,1])>1.e-9)).item()
 if not together:assert r['mixed_edges']==0
 p=compact(p)
 c,t=profile(p)
 r.update(n=len(t),fit_ms=ms(start)-r['front_ms'])
 if np.any(limits(c,t)[0]!=1):return finish(s,g,None,None,ep,r,'bounds',start,cap)
 return finish(s,g,c,t,ep,r,'ok',start,cap,record)

def test():
 import steer11
 rng=np.random.default_rng(1131001);rows=[]
 # Uncompressed graph has exactly the same phase nodes in the interior.
 # Seal the outside with a ring. Do not compare free cells containing an
 # origin outside the solid to an unrestricted centre graph in penetration.
 for i in range(36):
  a=rng.uniform(size=(10,11))<rng.uniform(.15,.43)
  a[[0,-1]]=True;a[:,[0,-1]]=True
  a[1:4,1:4]=False;a[-4:-1,-4:-1]=False
  task=(i,[2,2],[7,8],0.)
  name=['rect','U','long'][i%3]
  g=Grid(a,1.,[-1.3,1.8,2*np.pi*rng.random()]).setup()
  for together in [False,True]:
   t0=attempt(g,task,name,4,8,together,5000.)
   t1=steer11.attempt(g,task,name,4,8,together,5000.)
   assert t0['reason']in ('ok','front') and t1['reason']in ('ok','front'),(t0,t1)
   assert t0['success']==t1['success'],(name,i,t0,t1)
   rows.append(dict(name=name,map=i,together=int(together),matched=t1['success'],**t0))
 print('small graphs',len(rows),sum(r['success'] for r in rows),'mixed',sum(r.get('mixed_edges',0) for r in rows))
 write(OUT/'tile_random.csv',rows)

def difficult(f,k,cap,scope):
 pin()
 neg={r['uid'] for tag in ('route_topology','atlas_24_128','atlas_48_256','atlas_96_512') for r in read(OUT/(tag+'.csv')) if r['blocked']=='1'}
 todo={r['uid'] for r in read(OUT/'route_front.csv') if r['method']=='turn' and r['reason']=='front' and r['uid']not in neg}
 if scope!='all':todo={x for x in todo if scope in x}
 print('diagnostic',len(todo),flush=True)
 rows=[]
 for j in old.spec():
  if not any(uid.startswith(f'{j[0]}.{j[1]}.') for uid in todo):continue
  g,tasks=prepare(j)
  for (m,_),task in zip(original(j),tasks):
   if key(m) not in todo:continue
   for together in np.random.default_rng(11+int(m['id'])).permutation([True,False]):
    rec={}
    r=attempt(g,task,m['name'],f,k,together,float(cap),rec)
    rows.append(dict(uid=key(m),name=m['name'],dataset=j[0],map=j[1],method='mixed' if together else 'separate',phase=f,angles=k,cap=cap,**r))
    print(m['id'],together,r['reason'],round(r['ms'],2),r['expanded'],flush=True)
    if r['success']:
     out=io.BytesIO();np.savez_compressed(out,**rec)
     atomic(OUT/'positive_routes'/f'tile{key(m)}_{f}_{k}_{cap}_{int(together)}.npz',out.getvalue())
 assert len(rows)==len(todo)*2
 write(OUT/f'tile_{f}_{k}_{cap}_{scope}.csv',rows)
 print(collections.Counter((x['name'],x['method'],x['reason'])for x in rows))
if __name__=='__main__':
 if len(sys.argv)==1:test()
 else:difficult(*map(int,sys.argv[1:4]),sys.argv[4] if len(sys.argv)>4 else 'all')
