"""Recorded trajectory and counterexample for the 90 mm occupied-area audit."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
import numpy as np

R=Path(__file__).resolve().parents[3]/'results/mf12/realtime/demos'
fig,axs=plt.subplots(2,2,figsize=(8,7),layout='constrained')
for i,d in enumerate(sorted(x for x in R.iterdir() if (x/'metrics.json').exists())[:2]):
    read=lambda key:json.loads((d/(key+'.json')).read_text())
    obs=np.array(read('map'))
    pose=np.array(read('poses'))
    m=read('metrics')
    ax,zoom=axs[i]
    vertices=obs[:,None,:]+np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*.05
    for a in (ax,zoom):
        a.add_collection(PolyCollection(vertices,facecolors='#444e5c'))
        a.set_aspect('equal')
        a.set_xlabel('World x (m)')
        a.set_ylabel('World y (m)')
    ax.plot(pose[:,1],pose[:,2],linewidth=1.6,color='#008278',label='Simulated centre')
    ax.scatter(*pose[0,1:3],c='#379e57',s=25,zorder=5,label='Start')
    ax.scatter(-2.26,7.76,marker='*',c='#db7406',s=48,zorder=5,label='Goal')
    ax.set(xlim=(-10,10),ylim=(-10,10),title=f'Run {i+1}    {m["plans"]} published splines')
    ax.legend(fontsize=6,loc='lower right')
    w=m['sampled_region_witness']
    px,py,yaw=w['pose']
    x,y=w['witness']
    ax.add_patch(Rectangle((x-1,y-1),2,2,ec='#ba2342',fc='none'))
    X,Y=np.meshgrid(np.linspace(x-1,x+1,480),np.linspace(y-1,y+1,480))
    r=.8*1.16665
    u=np.abs(np.cos(yaw)*(X-px)+np.sin(yaw)*(Y-py))
    v=np.cos(yaw)*(Y-py)-np.sin(yaw)*(X-px)+r
    s,c=np.sin(20),np.cos(20)
    sdf=np.where(c*u>s*v,np.hypot(u-s*r,v-c*r),np.abs(np.hypot(u,v)-r))-.2
    zoom.contourf(X,Y,sdf,[-5,0,.09],colors=['#008278','#bfe1d9'])
    zoom.contour(X,Y,sdf,[0,.09],colors=['#00675e','#00675e'],linestyles=['solid','dashed'])
    zoom.scatter(x,y,c='#ba2342',s=28,label='Occupied point')
    zoom.set(xlim=(x-1,x+1),ylim=(y-1,y+1),
             title=f"ArcShape witness at {w['time']:.2f} s    {1000*w['distance']:.1f} mm")
    zoom.legend(fontsize=7,loc='lower right')
fig.suptitle('Native Real-Time-SVSDF simulation   |   dashed contour: +90 mm',fontsize=13)
for ext in ['svg','pdf','png']:
    fig.savefig(R/('native.'+ext),dpi=210)
