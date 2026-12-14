"""Fit a two-harmonic comparison function for subsequent uniform verification."""
from decimal import Decimal as D, localcontext
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent

def trig(x):
    u,v=D(1),x
    co,si=u,v
    for i in range(1,64):
        u*=-x*x/((2*i)*(2*i-1))
        v*=-x*x/((2*i)*(2*i+1))
        co+=u
        si+=v
    return co,si

def solve(row):
    a=[r[:] for r in row]
    n=len(a)
    for k in range(n):
        p=max(range(k,n),key=lambda j:abs(a[j][k]))
        a[k],a[p]=a[p],a[k]
        a[k]=[x/a[k][k] for x in a[k]]
        for j in range(n):
            if j!=k:
                a[j]=[x-a[j][k]*y for x,y in zip(a[j],a[k])]
    return [r[-1] for r in a]

with localcontext() as ctx:
    ctx.prec=65
    m=1024
    dref=D("6.9219669747001871")
    pi=D("3.141592653589793238462643383279502884197169399375105820974944592")
    ls=[]
    for row in json.loads((HERE/"samples1024.json").read_bytes())["rows"].values():
        x=sum(map(D,row["r_minus_M"]))/2-dref
        # Real positive correction after depth M+56 is negligible. The
        # constant/comparison polynomial will be independently certified.
        y0=sum(map(D,row["scaled_finite_mean"]))/2-D(2)**(-56)
        y=-y0.ln()/D(2).ln()-x
        c,s=trig(2*pi*x)
        ls.append(([D(1),c,s,c*c-s*s,2*c*s],y))
    normal=[[sum(a[i]*a[j] for a,y in ls) for j in range(5)]
            +[sum(a[i]*y for a,y in ls)] for i in range(5)]
    co=[x.quantize(D("1e-23")) for x in solve(normal)]
    err=max(abs(y-sum(x*z for x,z in zip(co,a))) for a,y in ls)
    out={"dref":str(dref),"terms":["constant","cos1","sin1","cos2","sin2"],
         "coefficients":[str(x) for x in co],"input_max_residual":str(err)}
    (HERE/"samples-fit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(json.dumps(out,indent=2))
