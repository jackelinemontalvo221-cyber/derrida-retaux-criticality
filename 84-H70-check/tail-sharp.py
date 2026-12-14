"""Uniform discrete convolution bounds for the signed reference F and its error."""
import json
import sys
from fractions import Fraction as Q
from pathlib import Path
from math import factorial

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"exit-runtime"))
from flint import arb,ctx

def kernels():
    ctx.prec=96
    a=arb(".0021")
    for i in range(64*512):
        y=arb(i).union(arb(i+1))/512
        z=2+y
        log=(z/2).log()
        R=(1/z+2/z**2+2/z**3)/2
        I1=arb(5)/8+log/2-1/z-1/(2*z*z)
        M1=(y+2*log+1-2/z)/2
        M2=((z*z-4)/2+2*y+2*log)/2
        I2=z*I1-M1
        I3=(z*z*I1-2*z*M1+M2)/2
        I=[I1,I2,I3]
        upper=[((j+1)*a).exp()*(I[j]+arb(5)/8*a*y**j/factorial(j)) for j in range(3)]
        eta=a*y/(2*(1-a))
        lower=[(1-eta)*I1,(1-eta)*(I2-a*I1)]
        w=(1+(y+a)/2)**4*(-y).exp()
        for v,c in zip(upper,["1.73","3.90","7.40"]):
            assert v*w<arb(c),(i,v*w,c)
        intervals=[lower[j].lower().union(upper[j].upper()) for j in range(2)]
        h=w*abs(R-2*intervals[0]+intervals[1])
        assert h<arb("1.66"),(i,h)
    # W exp(-y) y^j decreases for all y>=64 and j<=3.
    for j in range(4):
        tail=(1+(64+a)/2)**4*(-64+j*a).exp()*arb(5)/8*64**j/factorial(j)
        assert tail<arb(".000001")

def up(v):
    return Q(-(-10**14*v.numerator//v.denominator),10**14)

def force(z):
    # While z<=.075 we have |site|<.70, x-2theta positive and <=2.42a².
    # w/D <=1.002; cost in unscaled fourth order.
    shift=Q("1.002")*(Q("4.20")+Q("39.1")*z)
    quadratic=Q("1.95")*(Q(".65")+z)*(Q("1.66")+43*z)
    return (12+shift+quadratic)/(1-Q(".504")*Q(".0021"))**2

def run():
    kernels()
    z=Q(1,50)
    maximum=z
    for n in range(1000,131072):
        hi=1/(496+Q(".496")*(n-1000))
        lo=1/(497+Q(".505")*(n-1000))
        assert z<Q(".075")
        z=up((1-Q(".456")*lo)*z+force(z)*hi**2)
        maximum=max(z,maximum)
        if n+1 in [8192,16384,32768,65536,131072]:
            cap=Q((z*10000).__ceil__(),10000)
            assert force(cap)*hi<Q(".456")*cap
            result=dict(n=n+1,z_finite=str(z),uniform_z=str(cap),
                        maximal_finite_z=str(maximum),force=str(up(force(cap))))
            print(result)
            (HERE/f"tail-sharp-{n+1}.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    run()
