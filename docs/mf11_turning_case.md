# 同一转角，为什么不能只在格心转向

**第 497 条真实查询提供了一个可解析的反例。** 原任务来自 [Moving AI 的静态图和场景包](https://movingai.com/benchmarks/mapf/index.html)，`warehouse-20-40-10-2-1.map`、`even-3` 的数据行 497（去除标题，索引从零开始）。U 形和叉形车体使用相同端点。取此例说明几何机制的依据是它们都实际使用偏移边，且两个归档的系数和时长完全相同。该例属于事后解释，不参与任何参数选择。

![相同角序列下，原地转向与边移动边转向的几何净空](../results/mf11/figures/16_crossing.png)

[动态回放](../results/mf11/figures/16_crossing.gif) · [矢量图](../results/mf11/figures/16_crossing.svg) · [逐姿态数值](../results/mf11/figures/16_crossing.csv)

## 几何反例

将十字路口中心 $(171.5,94.5)$ m 设为局部原点。栅格边长 1 m。中心周围 3×3 格中仅四个斜角被占据。固定格心时，原点到最近障碍角为 $\ell=\sqrt{1/2}$ m。设车体轮廓到参考点的最大半径为 $R$。由三角不等式，任意角度下净空都不小于 $\ell-R$。当一个最大半径顶点与最近角共线且指向它时恰好取等号。

U 形车体的顶点 $(0.5,-0.4)$ 在约 $-6.3402^\circ$ 时指向右下角，叉形顶点 $(0.495,-0.394)$ 的对应角度约 $-6.4816^\circ$。航向从 $0$ 连续变到 $-\pi/2$ 并固定参考点时一定经过该角度。两轮廓在这一路段的最小净空分别为 **66.794 和 74.445 mm**，均达不到 90 mm。加密采样或减慢转动并不能消除这一几何违反。该反例只排除该中心上的纯转向，不能排除移动中心的其他动作或其他路径。

## 同一窗口的真实输出

把 `junction_fresh.csv` 中的任务键 `even3.warehouse-20-40-10-2-1.map.497.U` 或最后改成 `fork11`，即可核对所有尝试。

| 方法 | U 形车体 | 叉形车体 |
|---|---|---|
| 原重构加外框 | 搜索失败 | 搜索失败 |
| 格心补救加外框 | 搜索失败 | 搜索失败 |
| 允许偏移，使用原共享检查 | 46.97 ms 超时拒绝 | 39.06 ms 超时拒绝 |
| 允许偏移，加入保守外框 | **32.13 ms 通过** | **28.46 ms 通过** |
| 通过轨迹的完整窗口验收下界 | 90.017 mm | 90.004 mm |
| 开始 4.207 s 的采样最小净空 | 95.775 mm | 101.775 mm |

两条通过轨迹都在原始窗口固定首末 PVA 和 45.6 s 总时长下，将 12 段重构为 17 段。实际执行偏移时，前 5 段的 801 个示意点中参考点距初始格心最大约 93.96 mm。图中绿线取自该归档的五次多项式。红线固定在初始中心、沿相同角序列计算，只是诊断性几何对照，不代表求解器曾返回红线。完整安全结论依据全时域验证和独立归档复核，图上的有限样本只用于说明。两个机器人共享相同的位姿轨迹，必须分别用各自的轮廓验证。同一地图上的两次成功不算两次独立的地图验证。

## 如何复算

在仓库根目录使用已安装依赖的 Python。需要 MAPF 地图压缩包和本次 `junction_fresh` 的轨迹归档，原始文件说明见[复现文档](mf11_reproduction.md)。这是针对固定归档的补充材料，若在另一台机器在线复测超时，应保留该次失败，不使用其他案例冒充这条。

```bash
F=neural_swept/mf11
export P="$(command -v python3)"
export MF11_OUT="$PWD/results/mf11"
source "$F/env.sh"
awk '/^```python$/ {p=1;next} /^```$/ {p=0} p' docs/mf11_turning_case.md | "$P" -
```

```python
import hashlib
import numpy as np
import junction11 as j
import draw11 as d
from protocol import OUT, partition, basis, write

world="warehouse-20-40-10-2-1.map"
j.shapes()
g,_=j.maps2.read_grid(world)
tag="junction_fresh"
u="even3."+world+".497."
arms={r["uid"][len(u):]:r for r in j.read(OUT/(tag+".csv"))
      if r["uid"].startswith(u) and r["method"]=="swing_box"}
bodies=["U","fork11"]
data={}
for n in bodies:
    r=arms[n]
    assert r["success"]=="1" and int(r["junction_shifts"])>=1
    with np.load(OUT/tag/r["archive"],allow_pickle=False) as src:
        c,t=(src[r["record"]+key]for key in ["_c","_t"])
    assert hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest()==r["coef_sha"]
    data[n]=partition(n)[0]
assert arms[bodies[0]]["coef_sha"]==arms[bodies[1]]["coef_sha"]
stop=np.cumsum(t)
x=np.linspace(0.,stop[4],801)
indices=np.minimum(np.searchsorted(stop,x,side="right"),4)
poses=(basis(x-np.r_[0.,stop][indices])[:,None,:]@c[indices])[:,0]
anchor=poses.copy()
anchor[:,:2]=c[0,0,:2]
dist={n:np.array([g.distances(b,q) for q in (anchor,poses)])*1000 for n,b in data.items()}
assert np.allclose(poses[[0,-1],2],(0.,-np.pi/2))
assert all(a[1].min()>=90. for a in dist.values())
origin=poses[0,:2]
ij=g.index(origin)
row,col=ij
sub=g.a[row-1:row+2,col-1:col+2]
assert g.r==1. and np.array_equal(sub,[[1,0,1],[0,0,0],[1,0,1]])
assert np.array_equal(g.world(ij),origin)
for name,b in data.items():
    v=b[b[:,0].argmax()]
    rad=np.linalg.norm(b,axis=1).max()
    assert v[1]<0. and abs(np.linalg.norm(v)-rad)<1.e-14
    w=-np.pi/4-np.arctan2(v[1],v[0])
    gap=np.sqrt(.5)-rad
    assert -np.pi/2<=w<=0. and gap<.090
    assert abs(g.distances(b,np.r_[origin,w][None])[0]-gap)<1.e-12
    print(name, gap, w*180/np.pi, np.min(dist[name],axis=1),
          float(arms[name]["lower"]),arms[name]["ms"])
print("Max offset in the samples (m)",np.linalg.norm(poses[:,:2]-origin,axis=1).max())
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,Polygon
from PIL import Image
import shapely as sh
from draw11 import INK,FOG,SEA,RUST,MUTED
from maps10 import rot

out=OUT/'figures'
out.mkdir(exist_ok=True)
write(out/'16_crossing.csv',[dict(turn_s=s,x_m=p[0],y_m=p[1],yaw_rad=p[2],
      centered_U_mm=dist['U'][0,i],actual_U_mm=dist['U'][1,i],
      centered_fork_mm=dist['fork11'][0,i],actual_fork_mm=dist['fork11'][1,i])
      for i,(s,p) in enumerate(zip(x,poses))])
fig=plt.figure(figsize=(9.4,7.8),dpi=112)
fig.text(.065,.955,'MF11     /     MOTION AT A CROSSING                                       WAREHOUSE  20–40–10–2–1     /     QUERY 497',
         color=SEA,weight='bold',size=9)
fig.text(.064,.906,'A small shift clears the inside corner',fontsize=19,weight='bold',color=INK)
fig.text(.066,.865,'U-shaped footprint, 1 m aisles. Both panels use the same yaw. Shading adds the 90 mm clearance to the walls.',color=MUTED,size=10)
chart=fig.add_axes([.104,.124,.807,.19])
chart.set(xlim=(0,x[-1]),ylim=(47,242),ylabel="Clearance (mm)",xticks=np.arange(5))
chart.set_yticks([60,90,130,170,210])
chart.grid(axis='y',color=FOG)
chart.axhspan(47,90,facecolor='#FCF2EB',alpha=.96)
chart.axhline(90,c=INK,lw=1.,ls=(0,(3,2)))
chart.set_xlabel('Time from start of the first turn (s)')
chart.text(x[-1]-.03,54,"Below the 90 mm requirement",fontsize=8.3,ha='right',color=RUST)
chart.set_title("Sampled clearance during the first turn",fontsize=11,loc='left')
cursor=chart.axvline(0,color=MUTED,lw=1,ls=':')
time_label=fig.text(.91,.327,'',size=10,ha='right',weight='bold',color=INK)
fig.text(.065,.032,'Red holds the center fixed for diagnosis. The green trajectory passed verification over the entire repair window.',color=MUTED,size=9)
artists=[]
for j,(path,color,panel) in enumerate([(anchor,RUST,'A    Fixed center'),(poses,SEA,'B    Verified translation and rotation')]):
    left=.066+.443*j
    ax=fig.add_axes([left,.418,.415,.36])
    ax.set(xlim=(-.83,.83),ylim=(-.83,.83),aspect='equal')
    ax.set_axis_off()
    ax.set_title(panel,color=color,fontweight='bold',size=11,loc='center',pad=9)
    for dy,dx in np.argwhere(sub)-1:
        x0,y0=dx-.5,dy-.5
        zone=sh.box(x0,y0,x0+1,y0+1).buffer(.09,quad_segs=64)
        ax.add_patch(Polygon(np.asarray(zone.exterior.coords),fc='#F1D5B8',ec='#E1AF85',lw=.7))
        ax.add_patch(Rectangle((x0,y0),1,1,fc='#425970',ec=INK,lw=.8))
    ax.axhline(0,c='#CDD8DE',lw=.7)
    ax.axvline(0,c='#CDD8DE',lw=.7)
    traj=path[:,:2]-origin
    polys=data['U']@rot(path[:,2]).transpose(0,2,1)+traj[:,None]
    for k in np.linspace(0,len(x)-1,12,dtype=int):
        ax.add_patch(Polygon(polys[k],fc='none',ec=color,alpha=.19,lw=.7))
    arm=Polygon(polys[0],fc=color,ec=INK,lw=1.1,alpha=.87)
    ax.add_patch(arm)
    ax.plot(*traj.T,color='white',lw=1.4,ls='--',zorder=3)
    axis=ax.plot([],[],color=INK,lw=1.7,zorder=4)[0]
    ax.plot(0,0,'+',ms=8,color=INK,zorder=5)
    dot=ax.scatter([],[],fc='white',ec=INK,s=31,zorder=6)
    val=fig.text(left+.2075,.387,'',size=10.7,weight='bold',color=color,ha='center')
    a=dist['U'][j]
    chart.plot(x,a,color=color,lw=2.,ls='--' if j==0 else '-')
    mark=chart.scatter([],[],s=42,fc=color,ec='white',zorder=5)
    artists.append((polys,path,traj,arm,dot,axis,a,mark,val))
def update(i):
    cursor.set_xdata([x[i],x[i]])
    time_label.set_text(f'{x[i]:.2f} s   /   {np.degrees(poses[i,2]):.1f}°')
    for polys,path,traj,arm,dot,axis,a,mark,val in artists:
        arm.set_xy(polys[i])
        dot.set_offsets(traj[i,None])
        axis.set_data(*np.stack([traj[i],traj[i]+.27*rot(path[i,2])[:,0]]).T)
        mark.set_offsets([[x[i],a[i]]])
        val.set_text(f'{a[i]:.1f} mm  ·  {"below target" if a[i]<90 else "at this pose"}')
# First local minimum. Show the actual stored turn, not interpolated keyframes.
key=np.argmin(dist['U'][0,:400])
update(key)
for fmt in ['pdf','svg','png']:
    fig.savefig(out/('16_crossing.'+fmt),dpi=222)
frames=[]
for i in np.unique(np.r_[np.arange(0,801,10),key]):
    update(i)
    fig.canvas.draw()
    img=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()).convert('P',palette=Image.Palette.ADAPTIVE)
    frames.extend([img]*(9 if i==key else 1))
frames[0].save(out/'16_crossing.gif',save_all=True,append_images=frames[1:],loop=0,duration=85)
plt.close(fig)

```
