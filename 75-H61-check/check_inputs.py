"""Rational checks for every transcendental input used by the high-order certificates."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
import hashlib,json,runpy

HERE=Path(__file__).resolve().parent
api=runpy.run_path(str(HERE/"high.py"))
base=api["h"]["OLD"]

def exp_bounds(x, scale):
    # For x<=2 the positive remainder after term j is no more than
    # first omitted term/(1-2/(j+2)).
    j=0
    partial=term=Q(1)
    while True:
        nxt=term*x/(j+1)
        if j>=3 and 2*nxt*(scale<<50)<1:
            return partial,partial+nxt/(1-Q(2,j+2))
        j+=1
        term=nxt
        partial+=term

def log_bounds(s):
    L=190
    x,y=base["log_dyadic"](s.numerator,0,L),base["log_dyadic"](s.denominator,0,L)
    return Q(x[0]-y[1],1<<L),Q(x[1]-y[0],1<<L)

def verify(path):
    data=json.loads(path.read_text(encoding="utf8"))
    assert data['profile_sha256']==hashlib.sha256(api['profile'].read_bytes()).hexdigest()
    rows=data['rows']
    for row in rows:
        m=row["M"]
        physical=[]
        for s in map(Q,row["s_lo_hi"]):
            for scale in (1<<(m+56+80+32),1<<(m+62+96+32),1<<140):
                for x in (Q(2),2/s):
                    l,u=api["elm"](x,"exp",scale)
                    a,b=exp_bounds(x,scale)
                    assert Q(l,scale)<=a<=b<=Q(u,scale)
            l,u=api["elm"](s,"ln",1<<140)
            a,b=log_bounds(s)
            assert Q(l,1<<140)<=a<=b<=Q(u,1<<140)
            e_lo,e_hi=exp_bounds(Q(2),1<<140)
            assert a>0 and e_lo>3
            physical.append((s+(e_lo-3)*a/2-m,s+(e_hi-3)*b/2-m))
        archived_lo,archived_hi=map(Q,row['r_minus_M'])
        assert archived_lo<=physical[0][0]<=physical[1][1]<=archived_hi
    print("all exponential and logarithm enclosures verified by rational series",path.name,flush=True)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("files",nargs="+",type=Path)
    a=p.parse_args()
    for f in a.files:verify(f)

