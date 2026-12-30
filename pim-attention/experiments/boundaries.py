"""Bracket crossings for the default configuration. No hardware calibration."""
from math import ceil
from experiments.run import ARCH, write
from models.cost import estimate, BASE


def compare(axis,value):
    c=dict(BASE,**{axis:value})
    costs={a:estimate(c,a)["ns"] for a in ARCH}
    return min(costs,key=costs.get),costs


def main():
    rows=[]
    # Refine only these empirically bracketed changes of winner. No claim about
    # unsampled intervals. Under this fluid model rates vary continuously.
    for axis,lo,hi in [("link",64,128),("link",128,256),("local_mac",2,4),
                       ("local_mac",8,12),("merge_ns",1024,4096)]:
        first=compare(axis,lo)[0]
        last=compare(axis,hi)[0]
        assert first!=last
        for _ in range(30):
            mid=(lo+hi)/2
            if compare(axis,mid)[0]==first:
                lo=mid
            else:
                hi=mid
        a,x=compare(axis,lo)
        b,y=compare(axis,hi)
        assert a==first and b==last and abs(x[a]-x[b])<.001
        rows.append(dict(axis=axis,low=lo,high=hi,left=a,right=b,**x))
        print(axis,round(lo,4),a,"to",b)
    write("crossings.csv",rows)
    # Break-even if we switch from the existing striped layout at this step.
    from experiments.run import skew
    def cost(layout,mode,migrate=False):
        return estimate(dict(BASE,layout=layout,migrate=migrate),mode,skew(BASE))["ns"]
    step=cost("aware","pim")
    move=cost("aware","pim",True)-step
    for a in ARCH:
        print("switch from",a,"stripe to pim aware, first lower cost at",
              ceil(move/(cost("stripe",a)-step)),"steps")


if __name__=="__main__":
    main()
