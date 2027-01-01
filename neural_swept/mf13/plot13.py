"""Render first-run MF13 paper figures from measured tables only.

Usage: python plot13.py results/mf13/tables results/mf13/figures
"""
import argparse
import collections
import csv
import gzip
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ORDER = ("B3", "B4", "C1", "C2", "C3", "QG", "QJ", "QX")
SPLIT = dict(original="Historical", hard="Challenge", ipa="IPA", confirm="Confirmation")
HARD = dict(edge="Grid edge", opposing="Opposing", deep="Deep", **{"return": "Revisit"}, turn="Turn")
COLORS = dict(zip(ORDER, ("#2167a1", "#202d43", "#ce5721", "#7843a0",
                          "#008579", "#a17616", "#c23a69", "#4157c9")))
MARK = dict(zip(ORDER, ("o", "s", "^", "D", "v", "X", "P", "p")))
LINE = dict(zip(ORDER, ("-", "-", "-", "--", "-.", "--", "-.", "-")))
GRID = "#dce4ec"
STEEL = "#53718a"
FIRE = "#b44b36"
TEAL = "#097f75"


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlepad": 9,
        "axes.titlesize": 10, "axes.labelsize": 9, "axes.labelpad": 6,
        "axes.edgecolor": "#9eafbf", "axes.labelcolor": "#25374a",
        "text.color": "#1a2a3e", "xtick.color": "#314e65", "ytick.color": "#314e65",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.axisbelow": True,
        "axes.linewidth": .65, "grid.linewidth": .6, "grid.color": GRID,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "mf13", "savefig.facecolor": "white", "savefig.bbox": "tight",
    })


def save(fig, out, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, pad_inches=.09)
    plt.close(fig)
    print(name, flush=True)


def read_tables(path):
    rows = {}
    with (path / "summary.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["repeat"]) != 0 or r["split"] not in SPLIT or r["method"] not in ORDER:
                continue
            key = (r["split"], int(float(r["budget"])), r["method"])
            if key in rows:
                raise ValueError(f"expected one batch per first-run summary {key}")
            rows[key] = r
    by_id = collections.defaultdict(dict)
    with gzip.open(path / "per_uid.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            m, s = r["method"], r["split"]
            if int(r["repeat"]) or float(r["budget"]) != 35 or m not in ORDER or s not in SPLIT:
                continue
            record = by_id[s, m]
            if r["uid"] in record:
                raise ValueError(("duplicate task", s, m, r["uid"]))
            record[r["uid"]] = {k:r[k] for k in ("dataset", "success", "reason", "jerk_xy", "jerk_yaw")}
    for (s, m), data in by_id.items():
        summary = rows[s, 35, m]
        if len(data) != int(summary["n"]) or sum(ok(r) for r in data.values()) != int(summary["passed"]):
            raise ValueError(("summary mismatch", s, m))
        if data.keys() != by_id[s, "B4"].keys():
            raise ValueError(("UID mismatch with B4", s, m))
    return rows, by_id


def ok(r):
    return int(r["success"]) == 1


def arms(rows, split):
    return [m for m in ORDER if (split, 35, m) in rows]


def groups(rows):
    return [s for s in SPLIT if arms(rows, s)]


def panels(rows):
    splits = groups(rows)
    if not splits:
        raise ValueError("missing 35 ms results")
    fig, axes = plt.subplots((len(splits)+1)//2, 2, squeeze=False, figsize=(9.2, 5.6))
    for ax in axes.flat[len(splits):]:
        ax.set_visible(False)
    fig.subplots_adjust(hspace=.61, wspace=.31, bottom=.19, top=.93, left=.09, right=.98)
    for s, ax in zip(splits, axes.flat):
        n = int(rows[s, 35, "B4"]["n"])
        ax.set_title(f"{SPLIT[s]}    /    {n:,} windows", loc="left")
        ax.grid(axis="y")
    return fig, zip(splits, axes.flat)


def lines_key(fig, methods):
    handles = [Line2D([], [], marker=MARK[m], color=COLORS[m], lw=1.55,
                      ls=LINE[m], ms=4.4, label=m) for m in ORDER if m in methods]
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", bbox_to_anchor=(.52, .012))


def budget(rows, out):
    fig, grid = panels(rows)
    methods = set()
    for s, ax in grid:
        ticks = sorted({b for k, b, _ in rows if k == s and b in (10, 20, 35, 50, 100)})
        for m in arms(rows, s):
            xs = [b for b in ticks if (s, b, m) in rows]
            values = [rows[s, b, m] for b in xs]
            if any(int(r["n"]) != int(rows[s, 35, m]["n"]) for r in values):
                raise ValueError("budget denominator changed")
            ys = [100*int(r["passed"])/int(r["n"]) for r in values]
            ax.plot(xs, ys, color=COLORS[m], marker=MARK[m], ms=4, ls=LINE[m], lw=1.35,
                    markeredgewidth=.3, markeredgecolor="white", alpha=.92)
            methods.add(m)
        ax.set(xticks=ticks, xlabel="Wall-clock budget (ms)", ylabel="Verified at 90 mm (%)")
        ax.axvline(35, c=STEEL, ls=":", lw=.8, zorder=-1)
        if len(ticks) == 1:
            ax.set_xlim(30, 40)
    lines_key(fig, methods)
    save(fig, out, "01_budget")


def margin(rows, out):
    fig, grid = panels(rows)
    for s, ax in grid:
        coords = []
        for m in arms(rows, s):
            r = rows[s, 35, m]
            if not r.get("p110"):
                continue
            x = float(r["ms"])
            y = 100*float(r["p110"])/int(r["n"])
            ax.scatter(x, y, c=COLORS[m], s=38, marker=MARK[m], alpha=.9,
                       linewidth=.35, edgecolor="white", zorder=4)
            coords.append((y, x, m))
        ax.set(xlabel="Mean online time, all attempts (ms)", ylabel="Certified at 110 mm (%)")
        if not coords:
            ax.text(.5, .5, "No margin audits", ha="center", transform=ax.transAxes)
            continue
        max_y = 1.1*max(max(y for y, _, _ in coords), 1.)
        xs = [x for _, x, _ in coords]
        span = max(max(xs)-min(xs), .3)
        ax.set_xlim(max(0., min(xs)-.13*span), max(xs)+.48*span)
        ax.set_ylim(-.05*max_y, max_y)
        # Monotone right-rail labels, no displacement of the actual points.
        coords.sort()
        for i, (y, x, m) in enumerate(coords):
            pos = max(xs)+.28*span, (.035+.9*i/max(1,len(coords)-1))*max_y
            ax.annotate(m, (x,y), xytext=pos, fontsize=8, va="center",
                        color=COLORS[m], fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=COLORS[m], lw=.6,
                                        alpha=.72, shrinkA=2, shrinkB=3))
    fig.subplots_adjust(bottom=.13)
    save(fig, out, "02_margin_time")


def jerk(rows, by_id, out):
    splits = [s for s in ("original", "hard", "ipa", "confirm") if arms(rows, s)]
    fig, axes = plt.subplots(len(splits), 2, squeeze=False, figsize=(9.2, 2.08*len(splits)+.68))
    fig.subplots_adjust(hspace=.58, wspace=.22, bottom=.123, top=.923, left=.09, right=.985)
    used = set()
    for i, s in enumerate(splits):
        methods = [m for m in ("B3","B4","C1","QX") if (s,m) in by_id and
                   any(r["jerk_xy"] for r in by_id[s,m].values())]
        if not methods:
            raise ValueError(f"missing jerk audits for {s}")
        used.update(methods)
        same = sorted(set.intersection(*[{u for u,r in by_id[s,m].items() if ok(r)} for m in methods]))
        if not same:
            raise ValueError(f"no common successes for {s}")
        for col, metric in enumerate(("jerk_xy","jerk_yaw")):
            ax = axes[i,col]
            for m in methods:
                x = np.sort([float(by_id[s,m][u][metric]) for u in same])
                if not np.isfinite(x).all() or min(x)<0:
                    raise ValueError((metric,s,m))
                y = np.arange(1,len(same)+1)*100./len(same)
                ax.step(x, y, where="post", c=COLORS[m], lw=1.3, alpha=.9, ls=LINE[m],
                        marker=MARK[m], markevery=(ORDER.index(m)*len(x)//64,max(1,len(x)//8)),
                        ms=2.45)
            # Inverse hyperbolic sine coordinates preserve zeros and show the complete long tail.
            ax.set_xscale("asinh", linear_width=.01)
            xmax=max(line.get_xdata().max() for line in ax.lines)
            ticks=[v for v in [0,.01,.1,1,10,100,1000] if v<=1.1*xmax]
            ax.set_xticks(ticks,labels=[f"{v:g}" for v in ticks])
            ax.set_xlim(left=-.001)
            ax.minorticks_off()
            ax.set(ylim=(-2,103), yticks=[0,25,50,75,100], ylabel="Cumulative (%)")
            if i == len(splits)-1:
                ax.set_xlabel(("Translation (m²/s⁵)", "Heading (rad²/s⁵)")[col])
            ax.grid(axis="both")
            ax.set_title(f"{SPLIT[s]}    /    {len(same):,} shared successes", loc="left")
    fig.text(.30, .988, "Integrated squared translation jerk", ha="center", va="top", fontweight="bold")
    fig.text(.77, .988, "Integrated squared heading jerk", ha="center", va="top", fontweight="bold")
    lines_key(fig, used)
    fig.text(.54,.064,"Horizontal axes use inverse hyperbolic sine scaling.",ha="center", fontsize=8)
    save(fig, out, "03_jerk")


def fallback(rows, out):
    splits = groups(rows)
    fig, axes = plt.subplots(1,2,figsize=(9.4,3.75))
    fig.subplots_adjust(wspace=.20, bottom=.22, top=.85, left=.08, right=.985)
    methods = [m for m in ORDER if any((s,35,m) in rows and int(rows[s,35,m]["fallback"]) for s in splits)]
    if not methods:
        raise ValueError("no fallback attempts")
    y = np.arange(len(methods))
    for j,(ax,den,title) in enumerate(zip(axes, ("n","fallback"), ("B4 entries / all attempts","Verified / B4 entries"))):
        for i,s in enumerate(splits):
            for k,m in enumerate(methods):
                r = rows.get((s,35,m))
                if not r or not int(r[den]):
                    continue
                value = 100*int(r["rescued" if j else "fallback"])/int(r[den])
                ax.scatter(value,k+(i-(len(splits)-1)/2)*.185,color=COLORS[ORDER[i]],
                           marker=MARK[ORDER[i]],s=34,label=SPLIT[s] if k==0 else None)
        ax.set(yticks=y,yticklabels=methods,xlabel="Rate (%)",ylim=(len(methods)-.48,-.52))
        ax.set_xlim(-.04*ax.get_xlim()[1],ax.get_xlim()[1]*1.05)
        ax.set_title(title, loc="left")
        ax.grid(axis="x")
    axes[0].set_ylabel("Serial method")
    fig.legend(handles=[Line2D([], [], marker=MARK[ORDER[i]], color=COLORS[ORDER[i]], lw=0, ms=5,
                               label=SPLIT[s]) for i,s in enumerate(splits)],
               ncol=len(splits), loc="lower center", bbox_to_anchor=(.52,.004))
    save(fig, out, "04_fallback")


def hard(rows, by_id, out):
    methods = arms(rows,"hard")
    if not methods:
        return
    data = np.zeros((len(methods),len(HARD)), int)
    for i,m in enumerate(methods):
        for j,k in enumerate(HARD):
            v = [r for r in by_id["hard",m].values() if r["dataset"]==k]
            if len(v) != 100:
                raise ValueError(f"unexpected count {k}: {len(v)}")
            data[i,j] = sum(ok(r) for r in v)
    fig,ax = plt.subplots(figsize=(7.9,.4*len(methods)+1.1),layout="constrained")
    colors=mpl.colors.LinearSegmentedColormap.from_list("verified",["#f8ebe2","#b4d9d2",TEAL,"#06485a"])
    ax.imshow(data,cmap=colors,aspect="auto",vmin=min(data.min(),99),vmax=100)
    ax.set(xticks=range(len(HARD)),xticklabels=list(HARD.values()),yticks=range(len(methods)),yticklabels=methods)
    ax.tick_params(axis="both",length=0,pad=7)
    ax.set_title("Verified within 35 ms    /    100 windows per challenge",loc="left",pad=13)
    for i,j in np.ndindex(data.shape):
        color="white" if (data[i,j]-data.min())/max(1,100-data.min())>.54 else "#183148"
        ax.text(j,i,str(data[i,j]),ha="center",va="center",fontweight="bold",color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig,out,"05_hard_groups")


def ipa(rows,by_id,out):
    methods = [m for m in arms(rows,"ipa") if m != "B4"]
    if not methods:
        return
    win, loss, late = [], [], []
    base = by_id["ipa","B4"]
    for m in methods:
        tested = by_id["ipa",m]
        win.append(sum(ok(r) and not ok(base[u]) for u,r in tested.items()))
        dropped = [r for u,r in tested.items() if not ok(r) and ok(base[u])]
        late.append(sum(r["reason"]=="timeout" for r in dropped))
        loss.append(len(dropped)-late[-1])
    x = np.arange(len(methods))
    fig, (ax, rt) = plt.subplots(1,2,figsize=(9.7,.37*len(methods)+1.48), width_ratios=[1.22,1.])
    fig.subplots_adjust(wspace=.19,bottom=.26,top=.87,left=.06,right=.985)
    ax.barh(x,win,.65,color=TEAL,label="New success")
    ax.barh(x,-np.array(late),.65,color=FIRE,label="Lost to timeout")
    ax.barh(x,-np.array(loss),.65,left=-np.array(late),color="#e4ad83",label="Other loss")
    ax.set_xlim(-1.32*max(max(np.add(late,loss)),1),1.30*max(max(win),1))
    ax.axvline(0,lw=.8,color="#1b2d41")
    ax.set(yticks=x,yticklabels=methods, xlabel="Windows gained (+) or lost (−)")
    ax.set_title("IPA    /    paired changes from B4",loc="left")
    for i,num in enumerate(win):
        ax.annotate(str(num),(num,i),xytext=(4,0),textcoords="offset points",va="center",fontsize=8)
        ax.annotate(str(-(loss[i]+late[i])),(-loss[i]-late[i],i),xytext=(-4,0),textcoords="offset points",
                    va="center",ha="right",fontsize=8)
    for i,m in enumerate(methods):
        r=rows["ipa",35,m]
        rt.plot([float(r["ms"]),float(r["p95_ms"])],[i,i],lw=1.2,c=STEEL)
        rt.scatter(float(r["ms"]),i,c=STEEL,s=25,label="Mean" if i==0 else None)
        rt.scatter(float(r["p95_ms"]),i,marker="D",facecolors="white",edgecolors=STEEL,s=23,
                   label="P95" if i==0 else None)
    rt.axvline(35,lw=1.05,c=FIRE,ls="--")
    rt.set_xlim(0,max(38,rt.get_xlim()[1]))
    rt.set(yticks=x,yticklabels=methods,xlabel="Time (ms)")
    rt.set_title("IPA    /    online latency, all attempts",loc="left")
    for a in (ax,rt):
        a.invert_yaxis()
        a.grid(axis="x")
    fig.legend(ncol=5,loc="lower center",bbox_to_anchor=(.5,.01))
    save(fig,out,"06_ipa")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path)
    parser.add_argument("figures",type=Path)
    args=parser.parse_args()
    rows,by_id=read_tables(args.tables)
    out=args.figures
    out.mkdir(exist_ok=True,parents=True)
    style()
    budget(rows,out)
    margin(rows,out)
    jerk(rows,by_id,out)
    fallback(rows,out)
    hard(rows,by_id,out)
    ipa(rows,by_id,out)


if __name__=="__main__":
    main()
