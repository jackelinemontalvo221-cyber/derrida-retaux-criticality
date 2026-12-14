"""Certified H31 first profile and its derivative moment for all n from 8192."""
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"exit-runtime"))
from flint import arb, ctx

def bounds_f():
    ctx.prec=100
    caps=[".65","1.22","2.67","1.23","4.51","2.20","6.10"]
    for k in range(64*512):
        y=arb(k).union(arb(k+1))/512
        z=2+arb(".9989")*y
        f=(1/z+2/z**2+2/z**3)/2
        df=(1/z**2+4/z**3+6/z**4)/2
        ddf=(2/z**3+12/z**4+24/z**5)/2
        w=(1+(y+arb(".0021"))/2)**4*(-arb(".9989")*y).exp()
        for val,cap in zip([f,f+df,f+2*df+ddf,y*(f+df),y**2*(f+2*df+ddf),1,y],caps):
            assert val*w<arb(cap), (k,cap,val*w)
    # For y>=64 each factor y^r(1+(y+.0021)/2)^4 exp(-.9989y)
    # is decreasing for r<=2, and each rational in z is decreasing.

def ceiling(x):
    scale=10**12
    return Q(-(-x.numerator*scale//x.denominator),scale)

def run(n):
    bounds_f()
    init=json.loads((HERE/"tail-initial.json").read_bytes())
    env=json.loads((HERE/"critical-envelope.json").read_bytes())
    z=Q(init["normalized_shape_error"])
    a_lim=Q(".0021")
    norm=Q(env["forever_bound"])
    assert norm<=Q("1.34")
    for i in range(1000,n):
        ahi=1/(496+Q(".496")*(i-1000))
        alo=1/(497+Q(".505")*(i-1000))
        Y=min(norm,Q(".65")+z)
        force=(102*Y**2+30*Y+12)/(1-Q(".504")*a_lim)**2
        z=ceiling((1-Q(".456")*alo)*z+force*ahi**2)
    cap=Q((z*1000).__ceil__(),1000)
    ahi=1/(496+Q(".496")*(n-1000))
    Y=min(norm,Q(".65")+cap)
    force=(102*Y**2+30*Y+12)/(1-Q(".504")*a_lim)**2
    assert ahi*force<=Q(".456")*cap
    moment_error=ceiling((Q(2,3)+2*ahi)*cap+Q("1.14")*ahi)
    result=dict(n=n,z=str(z),uniform_z=str(cap),moment_center="-1/4",
                moment_error=str(moment_error),moment_range=[
                str(-Q(1,4)-moment_error),str(-Q(1,4)+moment_error)])
    (HERE/f"tail-shape-{n}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 8192)
