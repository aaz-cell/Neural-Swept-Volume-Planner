"""Summarize unedited planner stdout and recorded trajectory topic by run.
A sampled negative witness can refute clearance. A positive sample cannot certify it.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[3]/'results/mf12/realtime'


def distribution(values):
    a=np.array(values,dtype=float)
    return dict(n=len(a),mean=a.mean(),median=np.median(a),p95=np.percentile(a,95),maximum=a.max())


def native_witness(poses,points,region=False):
    """Analytic ArcShape::getSDF at occupied cell centres, for rejection only."""
    ra,rb=1.16665*.8,.25*.8
    sx,sy=np.sin(20),np.cos(20)
    offsets=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*.0499 if region else np.zeros((1,2))
    neighbours=(points[:,None,:]+offsets[None,:,:]).reshape(-1,2)
    low=1e9
    witness=None
    for row in poses:
        ts,px,py,yaw=row[:4]
        q=neighbours-np.array([px,py])
        s,c=np.sin(yaw),np.cos(yaw)
        x=np.abs(c*q[:,0]+s*q[:,1])
        y=c*q[:,1]-s*q[:,0]+ra
        d=np.where(sy*x>sx*y,np.hypot(x-sx*ra,y-sy*ra),np.abs(np.hypot(x,y)-ra))-rb
        if d.min()<low:
            i=int(np.argmin(d))
            low=d[i]
            witness=dict(time=ts,pose=[px,py,yaw],occupied_cell_center=points[i//len(offsets)].tolist(),witness=neighbours[i].tolist(),distance=low)
    return witness


def run(d):
    report=json.loads((d/'report.json').read_text())
    log=re.sub(r'\x1b\[[0-9;]+m','',(d/'native.log').read_text())
    plans=json.loads((d/'plans.json').read_text())
    poses=json.loads((d/'poses.json').read_text())
    points=np.array(json.loads((d/'map.json').read_text()))
    timing=lambda k: [float(t)*1e3 for t in re.findall('all of '+k+r' time:(\d[.\d]+)',log)]
    codes=Counter(re.findall(r'result:\s+(-?\d+)',log))
    it=re.findall(r'Iteration (\d+): cost = \S+, step = \S+, line search tries = (\d+)',log)
    p=plans[0]
    q=np.array(p['ctrl'])
    end=(q[-3]+4*q[-2]+q[-1])/6
    report.update(run=d.name,front_ms=distribution(timing('front end')),
                  planner_ms=distribution(timing('plan')),optimizer_starts=log.count('L-BFGS Optimize start'),
                  optimizer_results=codes,iterations_logged=len(it),line_search_trials=sum(int(j) for _,j in it),
                  first_end=end.tolist(),first_end_dist_m=np.linalg.norm(end[:2]-[-2.26,7.76]),
                  first_ctrl=len(q),duration_first_s=p['knots'][-4]-p['knots'][3],
                  no_map_yet=log.count('No global map received yet'),map_samples=len(points),
                  sampled_native_witness=native_witness(poses,points),
                  sampled_region_witness=native_witness(poses,points,True),
                  first_position_threshold=.1,verified=False)
    (d/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    for folder in sorted((R/'demos').iterdir()):
        if (folder/'plans.json').exists() and json.loads((folder/'plans.json').read_text()):
            print(run(folder))
