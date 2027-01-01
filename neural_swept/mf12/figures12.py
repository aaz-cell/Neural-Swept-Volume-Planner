"""Figures show archived runs only, never an unverified path as an output."""
import sys
from tasks12 import *
from protocol import write
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titleweight":"bold","pdf.fonttype":42,"svg.fonttype":"none"})
palette=["#a14a25","#d6922e","#126981","#774c95","#007b59","#b75867","#495992"]
labels=["Implicit","Real-Time","MF11 fixed","Solid L-BFGS","MF11 gate","Implicit + R","Real-Time + R"]
PLOT=ROOT/"figures"
def save(fig,name):
    PLOT.mkdir(exist_ok=True)
    for suffix in ("png","pdf","svg"):
        fig.savefig(PLOT/(name+"."+suffix),dpi=210,bbox_inches="tight")
    plt.close(fig)
def curves(tb):
    a=read(tb/"summary.csv")
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    for i,key in enumerate(("original","hard")):
        rows=[r for r in a if r["scope"]=="all" and r["split"]==key and r["rep"]=="0" and int(r["cap"])]
        for j,label in enumerate(labels):
            v=sorted([(int(r["cap"]),100*float(r["rate"])) for r in rows if r["method"]==f"B{j}"])
            ax[i].plot(*zip(*v),c=palette[j],marker="o",ms=4,label=label,lw=1.5,ls="--" if j>=5 else "-")
        ax[i].axvline(35,c="#94a3b8",lw=.8,zorder=-1)
        ax[i].set(xticks=[10,20,35,50,100],xlabel="Budget (ms)",ylabel="Verified (%)",
                  title=["Published windows  /  n = 3050","Challenge  /  n = 500"][i])
        ax[i].grid(axis="y",alpha=.2)
    ax[1].legend(loc="center left",bbox_to_anchor=(1.,.5),frameon=False)
    save(fig,"01_budget")
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    for ax,key in zip(axes,("original","hard")):
        rows=sorted([r for r in a if r["scope"]=="all" and r["split"]==key and r["rep"]=="0" and int(r["cap"])==35],key=lambda r:r["method"])
        x=np.arange(7)
        base=np.zeros(7)
        for field,col,tag in [("sv_ms",palette[0],"Official queries"),("events_ms",palette[1],"Event scan"),
                              ("front_ms",palette[2],"Reseed"),("integer_ms",palette[3],"Integer proof"),
                              ("veto_ms",palette[4],"GEOS veto"),("mean","#c8d4dd","Remainder")]:
            v=np.array([float(r[field] or 0.) for r in rows])
            if field=="mean":v-=base
            ax.barh(x,v,left=base,color=col,label=tag)
            base+=v
        ax.set(yticks=x,yticklabels=labels,title=key.capitalize(),xlabel="Mean online time (ms)")
        ax.invert_yaxis()
    axes[-1].legend(frameon=False,bbox_to_anchor=(1,.9))
    save(fig,"02_time")
    pairs=read(tb/"paired.csv")
    fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
    r=[v for v in pairs if v["scope"]=="all" and v["cap"]=="35" and v["rep"]=="0" and v["split"]=="original" and v["arms"] in ["B2-B0","B2-B1","B2-B3","B4-B6","B4-B5"]]
    x=np.arange(len(r))
    for ax,m,t in zip(axes,["p110","jerk_xy","jerk_yaw"],["110 mm pass fraction","Squared jerk (m²/s⁵)","Yaw jerk (rad²/s⁵)"]):
        for i,p in enumerate("ab"):
            ax.barh(x+(i-.5)*.36,[float(v[p+"_"+m]) for v in r],height=.34,color=palette[i+1],label=["First","Second"][i])
        ax.set(yticks=x,yticklabels=[v["arms"].replace("-"," vs ") for v in r],title=t)
    axes[-1].legend(frameon=False,bbox_to_anchor=(1,.9))
    save(fig,"03_quality")
def cases_plot(tb,th):
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    events=[]
    for k,(a,b,title) in enumerate([("B2","B1","MF11 only"),("B1","B2","Real-Time only"),
                                     ("H3","H0","On-demand rescue"),("H0","H3","On-demand loss")]):
        folder=tb if a[0]=="B" else th
        allrows=read(folder/"hard_round0.csv")
        results={(r["uid"],r["method"]):r for r in allrows}
        rows=[v for v in allrows if v["method"]==a and int(v["success"]) and not int(results[v["uid"],b]["success"])]
        ax=axs.flat[k]
        if not rows:
            ax.text(.2,.5,"No such case");continue
        win=min(rows,key=lambda v:(results[v["uid"],b]["reason"]=="timeout",v["uid"]))
        uid=win["uid"]
        lose=results[uid,b]
        batch=next(r for r in batches("hard") if r["key"]==int(win["batch"]))
        g,[(m,sc)]=load("hard",batch)
        name,q,t0,_=sc
        body=partition(name)[0]
        d=ROOT/"runs"/folder.parent.name/folder.name/"hard/budget_35/0"
        path=(d/win["record"]).with_suffix(".npz")
        with np.load(path) as data:
            c,t=data[a+"_0_c"],data[a+"_0_t"]
        events.append(dict(uid=uid,accepted=a,rejected=b,reason=lose["reason"],accepted_ms=win["ms"],
            rejected_ms=lose["ms"],proof=win["lower"],curve=win["coef_sha"],archive=str(path),batch=m["seed"]))
        def xy(c,t):
            s=np.linspace(0,1,40)[None,:]*t[:,None]
            pos=np.einsum("ijk,ikl->ijl",s[:,:,None]**np.arange(6),c).reshape(-1,3)
            return np.column_stack((g.local(pos[:,:2]),pos[:,2]-g.origin[2]))-[g.size[0]/2,g.size[1]/2,0.]
        raw=xy(coeff(q,t0),t0);fixed=xy(c,t)
        ax.imshow(g.a,origin="lower",extent=[-g.size[0]/2,g.size[0]/2,-g.size[1]/2,g.size[1]/2],
                  cmap=mpl.colors.ListedColormap(["#f7fafc","#465570"]),interpolation="none")
        ax.plot(*raw[:,:2].T,"--",c=palette[0],lw=1.9,label="Input")
        ax.plot(*fixed[:,:2].T,c=palette[4],lw=1.8,label="Released")
        for x,y,ang in fixed[::max(1,len(fixed)//12)]:
            u,v=np.cos(ang),np.sin(ang)
            ax.add_patch(Polygon(body@np.array([[u,v],[-v,u]])+[x,y],ec=palette[4],fc="none",alpha=.47,lw=.8))
        ax.set(xlim=(-3.4,3.4),ylim=(-1.65,2.35),title=f"{title}   ·   {uid}",xlabel=f"{a} accepted    /    {b} {lose['reason']}")
        ax.set_aspect("equal")
    axs[0,0].legend(frameon=False,ncol=2,loc="upper left")
    write(PLOT/"cases.csv",events)
    save(fig,"04_cases")
    fig,ax=plt.subplots(figsize=(7.4,3.8),layout="constrained")
    rows=[r for r in read(th/"paired.csv") if r["scope"] not in ("all","feasible") and r["rep"]=="0" and r["split"]=="hard" and r["cap"]=="35" and r["arms"]=="H3-H0"]
    x=np.arange(len(rows))
    ax.barh(x,[int(r["wins"]) for r in rows],color=palette[4],label="Rescued")
    ax.barh(x,[-int(r["losses"]) for r in rows],color=palette[0],label="Lost")
    ax.set(yticks=x,yticklabels=[v["scope"] for v in rows],title="Conditional injection vs fixed-support MF11",xlabel="Paired changes per 100 tasks")
    ax.axvline(0,c="#1c2938",lw=.9)
    ax.legend(frameon=False)
    save(fig,"05_hybrid")
if __name__=="__main__":
    tb,th=map(Path,sys.argv[1:3]);curves(tb);cases_plot(tb,th)
