"""Alternate protocol only: change the front-end path, rest knots and times."""
from route11 import *
graph=define('graph11',I,P,I,I,I,I,I,I,D,P,I,D,D,P)

def compact(p):
 # Only merge identical consecutive lattice increments. Do not take shortcuts.
 delta=np.diff(p,axis=0)
 split=np.max(abs(np.diff(delta,axis=0)),axis=1)>1e-10
 return p[np.r_[True,split,True]]

def profile(p):
 d=np.diff(p,axis=0)
 dist=np.linalg.norm(d[:,:2],axis=1);omega=abs(d[:,2])
 # Rest-to-rest s=10u^3-15u^4+6u^5. Actual peak s'=15/8, |s''|=10/sqrt(3).
 t=np.maximum.reduce([1.875*dist/1.20,1.875*omega/1.95,np.sqrt(5.774*dist/1.50),
                      np.sqrt(5.774*omega/4.30),np.full(len(dist),.6)])
 c=np.zeros((len(t),6,3))
 c[:,0]=p[:-1]
 c[:,3:]=(np.array([10.,-15.,6.])/t[:,None]**np.arange(3,6))[:,:,None]*d[:,None,:]
 return c,t

def search_front(s,task,yaw,scale,k,remaining,weight=1.):
 a,b=task[1:3]
 if remaining<=0:return -1,None,np.zeros(3)
 z=np.empty((65536,3));info=np.zeros(3)
 code=graph(s.handle,*a,*b,scale,k,yaw,ptr(z),len(z),remaining*.001,weight,ptr(info))
 if code<=0:return code,None,info
 p=z[:code][::-1].copy()
 p[:,2]=np.unwrap(p[:,2])
 return code,p,info

def replan(g,task,name,method='lattice',cap=500,record=None):
 start=now()
 reserve=method.startswith('reserve')
 if reserve:method=method[7:]
 velocity=method in ('flow','compactflow','shiftflow')
 if velocity:method={'flow':'turn','compactflow':'prefixpath','shiftflow':'shift'}[method]
 s=Solid(partition(name)[0],g,gate=2)
 v=collections.Counter()
 yaw=np.pi/2 if g.discs else g.origin[2]
 ep=np.c_[g.world(np.array(task[1:3])),[yaw,yaw]]
 if s.query(ep,.1)[:,DIST].min()<SAFE:
  return finish(s,g,None,None,ep,v,'endpoint',start,cap)
 if method=='halt':
  points,_=path10(g,task)
  if points is None:return finish(s,g,None,None,ep,v,'front',start,cap)
  p=np.c_[points,np.full(len(points),yaw)]
 elif method in ('lattice','still','fine','cascade','biased','shift','twist','shift16','turn','densepath','prefixpath','shortcut'):
  k=1 if method=='still' else 8
  scales=[1,2] if method=='fine' and g.r<.3 else [1]
  weight=2. if method in ('biased','cascade') else 1.
  stages=[(1,1),(1,8)] if method in ('cascade','turn','densepath','prefixpath','shortcut') else [(scale,k) for scale in scales]
  if method in ('shift','twist','shift16'):
   stages=[(1,1),(1,8)]
   if not g.discs and g.r>=.5:
    stages.append(dict(shift=(3,8),twist=(1,24),shift16=(3,16))[method])
  for scale,heading in stages:
   if scale>1 or heading>8:
    v['extended']=1
    weight=1.5
   if heading>1:v['turn_search']=1
   code,p,info=search_front(s,task,yaw,scale,heading,cap-ms(start),weight)
   v['expanded']+=int(info[0]);v['graph_edges']+=int(info[1]);v['stencils']+=int(info[2])
   v['refined']=int(scale>1)
   if code!=0:break
  if code<=0:
   return finish(s,g,None,None,ep,v,{-1:'timeout',0:'front',-2:'graph_limit'}[code],start,cap)
 else:raise KeyError(method)
 v['front_ms']=ms(start)
 tic=now()
 p=compact(p)
 if method in ('densepath','prefixpath','shortcut'):
  from reduce11 import shorten
  p,costs=shorten(s,p,method,max(0.,cap-ms(start)-.04*len(p)))
  v.update(costs);v['shortcut_ms']=ms(tic)
 c,t=profile(p)
 if velocity:
  from flow11 import connect,limits
  tt=now()
  c,info=connect(s,p,c,t,cap-ms(start)-.04*len(p),reserve=reserve)
  v.update(info)
  v['flow_ms']=ms(tt)
  if not (limits(c,t)[0]==1).all():return finish(s,g,None,None,ep,v,'dynamic_unresolved',start,cap)
 v.update(dict(n=len(t),turns=int((np.abs(np.diff(p[:,2]))>1.e-8).sum()),fit_ms=ms(tic)))
 return finish(s,g,c,t,ep,v,'ok',start,cap,record)

def test():
 rng=np.random.default_rng(110041)
 y=[]
 for g,scale in [(1.,1),(.15,1),(.15,2)]:
  for i in range(24):
   mask=rng.uniform(size=(21,19))<(.24 if g==1 else .02)
   a=np.array([3,3]);b=np.array([17,15])
   mask[:7,:7]=False;mask[-7:,-7:]=False
   grid=Grid(mask,g,[-1.3,.7,i*.22],g<.2).setup()
   name=('rect','jackal','U')[i%3] if g==1 else 'jackal'
   s=Solid(partition(name)[0],grid,gate=2)
   yaw=grid.origin[2]
   code,p,info=search_front(s,(i,a,b,0.),yaw,scale,8,2000.)
   assert code>=0
   if not code:continue
   ep=np.c_[grid.world([a,b]),[yaw,yaw]]
   c,t=profile(compact(p))
   assert valid_dynamics(c,t)
   assert np.all(classify(s,c,t)==1)
   w,v=full_audit(grid,s.body,c,t,ep)
   assert w=='ok',w
   y.append((v['dynamic'],v['join'],v['lower']))
 assert len(y)>25
 print("lattice plans",len(y),"worst dynamic and join",np.max(y,0)[:2],"min proof",np.min(y,0)[2])
if __name__=='__main__':test()
