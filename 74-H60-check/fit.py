"""Resolve two finite contrast readings into cos and sin of the true free-energy phase."""
import argparse
import json
from fractions import Fraction as Q
from math import comb,factorial,isqrt
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
base=runpy.run_path(str(HERE/"contrast.py"))
decimal=base["decimal"]
M=10**36

def bounded(low,high):
    return Q((low*M).__floor__(),M),Q((high*M).__ceil__(),M)

def plus(u,v):
    return bounded(u[0]+v[0],u[1]+v[1])

def minus(u,v):
    return bounded(u[0]-v[1],u[1]-v[0])

def product(u,v):
    w=[a*b for a in u for b in v]
    return bounded(min(w),max(w))

def divide(u,v):
    assert v[0]*v[1]>0
    return product(u,(1/v[1],1/v[0]))

def atan_inverse(q):
    a=sum(Q((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(35))
    return a-Q(1,71*q**71),a

PI=minus(product((16,16),atan_inverse(5)),product((4,4),atan_inverse(239)))

def basis_at(t):
    u,v=map(Q,t)
    midpoint=(u+v)/2
    quadrant=round(4*midpoint)
    angle=product((2*(midpoint-Q(quadrant,4)),)*2,PI)
    z=Q(round((angle[0]+angle[1])/2*10**24),10**24)
    err=4*(v-u)+max(abs(z-angle[0]),abs(z-angle[1]))+Q(1,factorial(33))
    assert abs(z)<1
    c=sum((-1)**j*z**(2*j)/factorial(2*j) for j in range(17))
    s=sum((-1)**j*z**(2*j+1)/factorial(2*j+1) for j in range(16))
    c,s=((c,s),(-s,c),(-c,-s),(s,-c))[quadrant%4]
    return bounded(c-err,c+err),bounded(s-err,s+err)

def row_basis(row,center):
    pair=[(0,0),(0,0)]
    for j in range(9):
        key=str(center+Q(j-4,5))
        cs=basis_at(row["samples"][key]["t_F"])
        coeff=Q((-1)**j*comb(8,j),256)
        pair=[plus(val,product((coeff,coeff),trig)) for val,trig in zip(pair,cs)]
    return pair

def fitted(row):
    n=Q(row["base_N"])
    c=n+Q(1,10)
    x,y=row_basis(row,n)
    u,v=row_basis(row,c)
    h0=tuple(map(Q,row["normalized_difference"][str(n)]["8"]))
    h1=tuple(map(Q,row["normalized_difference"][str(c)]["8"]))
    det=minus(product(x,v),product(y,u))
    return (divide(minus(product(v,h0),product(y,h1)),det),
            divide(minus(product(x,h1),product(u,h0)),det),det)

def norm(a,b):
    low,high=plus(product(a,a),product(b,b))
    assert low>0
    return Q(isqrt((low*M*M).__floor__()),M),Q(isqrt((high*M*M).__ceil__())+1,M)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    data=[]
    for f in sorted(HERE.glob("contrasts*.json")):
        data.extend(json.loads(f.read_text())["rows"])
    hold=json.loads((HERE/"holdout.json").read_text())["rows"]
    hold={r["base_N"]:r for r in hold}
    out=[]
    for row in sorted(data,key=lambda e:e["base_N"]):
        n=row["base_N"]
        a,b,det=fitted(row)
        entry={"base_N":n,"cosine":decimal(a,20),"sine":decimal(b,20),
               "amplitude":decimal(norm(a,b),20),"determinant":decimal(det,12)}
        if n in hold:
            rr=hold[n]
            c=n+Q(1,20)
            x,y=row_basis(rr,c)
            forecast=plus(product(a,x),product(b,y))
            real=tuple(map(Q,rr["normalized_difference"][str(c)]["8"]))
            entry["withheld_center"]=str(c)
            entry["observed_minus_prediction"]=decimal(minus(real,forecast),22)
        out.append(entry)
    print(json.dumps(out,indent=2))
    if args.output:
        args.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")

