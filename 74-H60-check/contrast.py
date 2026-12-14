"""Enclose phase diagnostics by taking centered even differences of the original free energy.

The mesh is rational in N, with two centers a quarter of an approximate oscillation
apart. No fitted remainder or extrapolation is used for the reported intervals.
"""
from argparse import ArgumentParser
from fractions import Fraction as Q
from math import ceil, comb, factorial, log
from pathlib import Path
import json
import runpy

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / "59-H47-check" / "verify.py"))
LOG2 = tuple(Q(n,1 << 160) for n in BASE["log_atanh"](1,3))

def ln_rational(x):
    a,b=BASE["log_dyadic"](x.numerator,0)
    c,d=BASE["log_dyadic"](x.denominator,0)
    return Q(a-d,1 << 160),Q(b-c,1 << 160)

def log_coefficient():
    n=60
    term=Q(2**(n+1),factorial(n+1))
    partial=sum(Q(2**k,factorial(k)) for k in range(n+1))
    return partial/2,(partial+term/(1-Q(2,n+2)))/2

def enclose(N, backend):
    height=ceil(2.56*float(N)+4*log(float(N))+106)
    bits=height+145
    lo,hi,exponent=BASE["free_energy_interval"](N*N,height,bits,backend)
    assert lo>0
    a,_=BASE["log_dyadic"](lo,exponent)
    _,b=BASE["log_dyadic"](hi,exponent)
    tf= -Q(b,1 << 160)/LOG2[1], -Q(a,1 << 160)/LOG2[0]
    return tf,height,bits

def decimal(interval,places):
    return [BASE["decimal_bound"](x,places,i==1) for i,x in enumerate(interval)]

def difference(values,order):
    assert order%2==0 and len(values)==order+1
    lower=upper=Q(0)
    for j,(lo,hi) in enumerate(values):
        coeff=Q((-1)**(j+order//2)*comb(order,j),2**order)
        if coeff<0:
            lo,hi=hi,lo
        lower+=coeff*lo
        upper+=coeff*hi
    return lower,upper

def calculate(n,backend,holdout=False):
    rows={}
    residual={}
    beta=log_coefficient()
    offset=Q(1,20) if holdout else Q(0)
    indices=range(-8,9,2) if holdout else range(-8,10)
    for j in indices:
        N=n+Q(j,10)+offset
        tf,H,bits=enclose(N,backend)
        ln=ln_rational(N)
        # The linear term (4 pi/5) N is annihilated in every reported contrast.
        residual[j]=tf[0]-beta[1]*ln[1],tf[1]-beta[0]*ln[0]
        rows[str(N)]={"height":H,"bits":bits,"t_F":decimal(tf,27)}
    contrasts={}
    for c in ([0] if holdout else [0,1]):
        cd={}
        for order in [2,4,6,8]:
            vals=[residual[j] for j in range(c-order,c+order+1,2)]
            cd[str(order)]=decimal(difference(vals,order),25)
        contrasts[str(n+Q(c,10)+offset)]=cd
    return {"base_N":n,"samples":rows,"normalized_difference":contrasts}

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("centers",type=int,nargs="*",default=[20,40,80])
    parser.add_argument("--gmp",action="store_true")
    parser.add_argument("--holdout",action="store_true",help="Evaluate a third independent center base_N+1/20.")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    backend=None
    if args.gmp:
        backend=runpy.run_path(str(ROOT/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not backend.gmp:
            parser.error("GMP unavailable")
    BASE["selfcheck"]()
    assert all(difference([(Q(j**d),Q(j**d)) for j in range(9)],8)==(0,0) for d in range(8))
    out={"mesh":"1/5","centers":"base_N+1/20" if args.holdout else "base_N, base_N+1/10","rows":[]}
    for n in args.centers:
        row=calculate(n,backend,args.holdout)
        out["rows"].append(row)
        print(n, row["normalized_difference"],flush=True)
        if args.output:
            args.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")

