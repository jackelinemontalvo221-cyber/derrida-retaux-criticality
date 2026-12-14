"""Compare centered laws and filter smooth finite-height drift in phase certificates."""
import argparse
import json
import runpy
from fractions import Fraction as Q
from pathlib import Path

ROOT=Path(__file__).resolve().parent
helper=runpy.run_path(str(ROOT.parent/"59-H47-check"/"verify.py"))["decimal_bound"]


def number(pair):
    return tuple(map(Q,pair))


def display(pair,places=16):
    return [helper(x,places,up) for up,x in enumerate(pair)]


def mul(c,pair):
    a,b=(c*x for x in pair)
    return min(a,b),max(a,b)


def diff(a,b):
    return a[0]-b[1],a[1]-b[0]


def absr(x):
    lo,hi=x
    return max(lo,-hi,0),max(abs(lo),abs(hi))


def plus(a,b):
    return a[0]+b[0],a[1]+b[1]


def distances(A,B):
    a,b=[list(map(number,row["tails"])) for row in (A,B)]
    d=[absr(diff(x,y)) for x,y in zip(a,b)]
    mean1,mean2=number(A["mean"]),number(B["mean"])
    # W1 is the sum of differences of tails in absolute value. Past the
    # displayed window, bound this by the sum of the two integrated tails.
    excess=max(0,mean1[1]-sum(x[0] for x in a))+max(0,mean2[1]-sum(x[0] for x in b))
    w=[sum(x[0] for x in d),sum(x[1] for x in d)+excess]
    # Include atoms 0,...,K, then group the remainder in one bin for a
    # lower bound. Upper bound the discarded absolute sum by both tails.
    prev1=prev2=(Q(1),Q(1))
    dt=[]
    for t,u in zip(a,b):
        dt.append(absr(diff(diff(prev1,t),diff(prev2,u))))
        prev1,prev2=t,u
    tv=[(sum(x[0] for x in dt)+d[-1][0])/2,
        (sum(x[1] for x in dt)+a[-1][1]+b[-1][1])/2]
    return {"W1":display(w),"TV":display(tv)}


def interpolation_contrast(index,M,phase,offsets):
    assert len(set(offsets))==len(offsets)
    out=number(index[M,phase]["residual"])
    for a in offsets:
        w=Q(1)
        for b in offsets:
            if a!=b:
                w *= (phase-b)/(a-b)
        out=plus(out,mul(-w,number(index[M+a,Q(0)]["residual"])))
    return display(out,19)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    index={}
    for f in args.inputs:
        for row in json.loads(f.read_text(encoding="utf-8"))["rows"]:
            index[row["M"],Q(row["theta"])]=row
    principal=sorted({m for m,ph in index if ph==Q(1,2)})
    phases=sorted({ph for m,ph in index})
    comparisons=[]
    for m in principal:
        if m*2 not in principal: continue
        for ph in phases:
            old=index.get((m,ph)); new=index.get((2*m,ph))
            if old and new:
                comparisons.append({"M_pair":[m,2*m],"theta":str(ph),
                    "by_offset":{k:distances(v,new["shape"][k]) for k,v in old["shape"].items()}})
    diffs=[]
    for m in principal:
        for ph in phases:
            if ph==0 or (m,ph) not in index: continue
            c={"M":m,"theta":str(ph)}
            for off in [[0,1],[-1,0,1,2],[-2,-1,0,1,2,3]]:
                if all((m+x,Q(0)) in index for x in off):
                    c["degree"+str(len(off)-1)]=interpolation_contrast(index,m,ph,off)
            diffs.append(c)
    result={"true_phase_distances":comparisons,"R_minus_local_integer_phase_polynomial":diffs,
            "interpretation":"The contrast is R(M+theta) minus the Lagrange interpolant through integer-phase residues in the same neighborhood. It cancels polynomial drift up to the stated degree. Intervals are finite-parameter certificates; they do not bound interpolation error for a general smooth drift as M tends to infinity."}
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for z in comparisons:
        if z["theta"] in ("0","1/2"):
            print(z["M_pair"],z["theta"],z["by_offset"]["0"])
    for z in diffs:
        if z["theta"]=="1/2": print(z)


if __name__=="__main__":
    main()

