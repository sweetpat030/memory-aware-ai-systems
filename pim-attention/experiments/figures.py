"""Generate the experiment figures directly from sweep.csv."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from experiments.run import LENGTHS,RATES,ARCH

ROOT=Path("results")
FIG=ROOT/"figures"
FIG.mkdir(exist_ok=True)
with (ROOT/"sweep.csv").open() as f:
    data=list(csv.DictReader(f))
index={(r["group"],r["case"],r["requested"]):r for r in data}
names=["Central","Hybrid","Bank-local"]
ink="#132c43"
gray="#496278"
teal="#007d71"
ochre="#bf601c"
colors=[ink,ochre,teal]
plt.rcParams.update({"font.size":11,"text.color":ink,"axes.labelcolor":gray,
                     "xtick.color":gray,"ytick.color":gray,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#cad7df","axes.titleweight":"bold",
                     "axes.titlecolor":ink,"axes.titlepad":14,"axes.titlelocation":"left"})


def get(group,case,arch,key="ns"):
    return float(index[group,str(case),arch][key])


def base(a,key):
    return get("ablation","base",a,key)


def page(title,subtitle,h=5.4):
    fig=plt.figure(figsize=(12,h),facecolor="white")
    fig.text(.062,.92,title,fontsize=19,weight="bold")
    fig.text(.062,.852,subtitle,fontsize=11,color=gray)
    return fig


def finish(fig,name,note):
    fig.text(.062,.035,note,fontsize=9.2,color=gray)
    fig.savefig(FIG/(name+".png"),dpi=165,facecolor="white")
    plt.close(fig)


def clean(ax):
    ax.grid(axis="y",color="#dce5e9",lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)


def traffic():
    fig=page("The link gets quieter. The banks still read every row.",
             "Cold KV  /  single query  /  d = 128  /  eight banks  /  2 bytes per stored element")
    ax=fig.add_axes([.09,.24,.40,.49])
    for a,label,c in zip(ARCH,names,colors):
        ax.plot(range(6),[get("L",L,a,"link_bytes")/1024 for L in LENGTHS],'-o',label=label,color=c,lw=2)
    ax.set_yscale("log",base=2)
    ax.set_yticks([4,16,64,256,1024,4096,16384],["4","16","64","256","1,024","4,096","16,384"])
    ax.set_xticks(range(6),["128","512","2k","4k","16k","32k"])
    ax.set_xlabel("Context length (tokens)")
    ax.set_title("External traffic  /  KiB, log scale")
    clean(ax)
    ax.legend(ncol=3,loc="upper left",bbox_to_anchor=(-.06,-.25),frameon=False,fontsize=9)
    ax=fig.add_axes([.56,.22,.39,.52])
    ax.axis("off")
    ax.set(xlim=(0,1),ylim=(-.04,1))
    ax.set_title("Byte ledger at L = 4,096")
    rows=[("Internal KV",["internal"]),("External KV",["external_k","external_v"]),
          ("Scores",["logits"]),("Query on link",["physical_q"]),
          ("State + vector",["stats","partial_v"]),("Descriptors",["metadata"]),("Link total",["link_bytes"])]
    for i,(name,keys) in enumerate([("",[])]+rows):
        y=.95-i*.129
        if i==7:
            ax.axhspan(y-.05,y+.068,color="#e0f2ed")
        ax.text(0,y,name,va="center",weight="bold" if i==7 else "normal",fontsize=10)
        for j,a in enumerate(ARCH):
            s=names[j] if i==0 else f"{sum(base(a,k) for k in keys):,.0f}"
            ax.text([.52,.775,.995][j],y,s,ha="right",va="center",fontsize=10,color=colors[j],
                    weight="bold" if i in (0,7) else "normal")
    finish(fig,"traffic","Analytical byte counts. Internal reads and the local SRAM output use separate interfaces. Query delivery uses physical multicast.")


def latency():
    fig=page("The bottleneck moves from the link to local arithmetic",
             "Exposed latency after modeled pipeline overlap  /  L = 4,096  /  64 GB/s shared link")
    ax=fig.add_axes([.145,.31,.775,.45])
    pieces=[("External KV + scores",["external"],"#284861"),("Bank access",["bank_read"],"#83adc2"),
            ("Local compute",["local_compute"],teal),("Central compute",["central_compute"],"#8c80ab"),
            ("Return + merge",["return","merge"],ochre),("Setup + output",["control","request","finalize"],"#dfb069")]
    left=np.zeros(3)
    for label,keys,c in pieces:
        v=np.array([sum(base(a,"time_"+k+"_ns") for k in keys)/1000 for a in ARCH])
        ax.barh(range(3),v,left=left,height=.53,label=label,color=c)
        left+=v
    for i,x in enumerate(left):
        ax.text(x+.36,i,f"{x:.2f} µs",va="center",weight="bold")
    ax.set_xlim(0,max(left)*1.15)
    ax.set_yticks(range(3),names)
    ax.invert_yaxis()
    ax.grid(axis="x",color="#dce5e9")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(ncol=3,frameon=False,loc="upper left",bbox_to_anchor=(0,-.19),fontsize=10)
    finish(fig,"latency","Analytical estimates for a single head. Non-bottleneck stages contribute only fill and drain tails in the equal-wave pipeline model.")


def heat():
    fig=page("When does bank-local attention beat central execution?",
             "Cells show central time / bank-local time. Orange indicates a slowdown. A value of 1 means equal latency.",6.4)
    cmap=LinearSegmentedColormap.from_list("ratio",["#b34717","#fff4ec","#ecf6f2","#00675f"])
    for i,(group,xs,ys,title,xlabel,ylabel) in enumerate([
        ("grid",LENGTHS,RATES,"Local throughput vs. context","Context length (tokens)","GMAC/s per bank"),
        ("link_merge",[0,48,256,1024,4096,8192],[16,32,64,128,256,512],
         "External link vs. merge cost","Fixed cost per merge (ns)","Shared link (GB/s)")]):
        ax=fig.add_axes([.093+i*.49,.225,.37,.50])
        mat=np.array([[get(group,f"{y}_{x}","pim","speed") for x in xs] for y in ys])
        ax.imshow(np.log2(mat),cmap=cmap,norm=TwoSlopeNorm(0,-1.5,2),origin="lower",aspect="auto")
        for j,row in enumerate(mat):
            for k,v in enumerate(row):
                ax.text(k,j,f"{v:.2f}",va="center",ha="center",fontsize=10,
                        color="white" if v<.53 or v>2.6 else ink)
        ax.set_xticks(range(len(xs)),xs,fontsize=9)
        ax.set_yticks(range(len(ys)),ys,fontsize=10)
        ax.tick_params(length=0,pad=6)
        ax.set_xlabel(xlabel,labelpad=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title,fontsize=13)
    finish(fig,"break_even","Lab-8 analytic model  /  FP16-sized storage, cold KV. Color saturates below 0.35× and above 4×. A third option, hybrid, can beat both.")


def mapping():
    fig=page("Balancing live tokens helps only if placement is affordable",
             "Skewed trace  /  256 allocated blocks  /  1,156 live tokens  /  bank-local attention")
    ax=fig.add_axes([.09,.25,.44,.47])
    for i,layout in enumerate(["contiguous","stripe","aware"]):
        vals=list(map(int,index["mapping",layout,"pim"]["per_bank"].split("|")))
        ax.bar(np.arange(8)+.24*(i-1),vals,width=.22,color=colors[i],label=layout.title())
    ax.set_xticks(range(8))
    ax.set_title("Rows scanned by each bank")
    ax.set_xlabel("Bank ID")
    clean(ax)
    ax.legend(ncol=3,frameon=False,loc="upper left",bbox_to_anchor=(-.05,-.23),fontsize=9)
    ax=fig.add_axes([.615,.25,.325,.47])
    ax.set_title("One-time layout change")
    fixed=get("mapping","move_once","pim")-get("mapping","aware","pim")
    x=np.arange(1,65)
    for a,label,c in [("stripe","Keep striped",ink),("aware","Move once",teal)]:
        ax.plot(x,(get("mapping",a,"pim")+(fixed/x if a=="aware" else 0*x))/1000,color=c,lw=2,label=label)
    ax.set_ylim(0,36)
    ax.annotate("First win at step 28",(28,10),xytext=(31,25),arrowprops=dict(arrowstyle="->",color=gray),fontsize=9)
    clean(ax)
    ax.set_ylabel("Mean µs / step")
    ax.set_xlabel("Steps reusing this exact trace")
    ax.legend(ncol=2,frameon=False,loc="upper left",bbox_to_anchor=(-.07,-.23),fontsize=9)
    finish(fig,"mapping","Analytical latency. Steps 1–5 of the migration curve exceed the displayed range. Future activity and placement stability are assumed known.")


def summary():
    fig=page("Where should a decode step run?",
             "PIM-aware attention   /   Single head, 4,096 tokens, d = 128   /   Hypothetical Lab-8 architecture",7.2)
    for i,(head,body) in enumerate([
        ("01    PROBLEM","One query scans 2 MiB of K and V."),
        ("02    HYPOTHESIS","Local reductions save link time if the banks\\ncan compute and merge fast enough."),
        ("03    ARCHITECTURE","Central reads KV. Hybrid returns scores and V.\\nBank-local returns a scaled vector and two scalars."),
        ("04    EXPERIMENT","Hold the query, layout and precision fixed.\\nSweep bandwidth and bank throughput."),
        ("05    EVIDENCE","All three paths match the FP64 reference within\\ntolerance across 99 numerical comparisons."),
        ("06    TRADE-OFF","At 64 GB/s, local execution leads. A faster link\\nshifts the advantage to hybrid, then central.")]):
        y=.77-i*.119
        fig.text(.063,y,head,color=teal,weight="bold",fontsize=10)
        fig.text(.063,y-.018,body.replace("\\n","\n"),va="top",fontsize=10.5,linespacing=1.35)
    ax=fig.add_axes([.55,.305,.394,.42])
    vals=[64,128,256]
    for i,(a,c,lab) in enumerate(zip(ARCH,colors,names)):
        yy=[get("link",v,a)/1000 for v in vals]
        xx=np.arange(3)+.255*(i-1)
        ax.bar(xx,yy,.235,label=lab,color=c)
        for x,y in zip(xx,yy):
            ax.text(x,y+.45,f"{y:.1f}",ha="center",fontsize=9,color=c,weight="bold")
    ax.set_title("Estimated latency per query (µs)",fontsize=13)
    ax.set_ylim(0,38)
    ax.set_xticks(range(3),[f"{v} GB/s" for v in vals])
    clean(ax)
    ax.legend(ncol=3,frameon=False,loc="upper left",bbox_to_anchor=(-.05,-.15),fontsize=9.7)
    fig.text(.55,.135,"Bank-local traffic on the shared link",fontsize=10,color=gray)
    fig.text(.55,.085,f"{base('pim','link_bytes'):,.0f} bytes",weight="bold",fontsize=19,color=teal)
    fig.text(.746,.091,"including query and metadata",fontsize=9.4,color=gray)
    finish(fig,"research_summary","Evidence scope   /   CPU numerical checks and analytical latency estimates. No GPU, DRAM-PIM or board measurements.")


if __name__=="__main__":
    traffic()
    latency()
    heat()
    mapping()
    summary()
