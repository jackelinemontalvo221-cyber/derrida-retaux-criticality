"""Certify the low h coefficients of the *exact rational polynomial* in profile8.json.
The canonical logarithmic clock is enclosed with exact rational interval arithmetic.
All spatial powers produced by products, translations and endpoint sums are retained.
"""
from fractions import Fraction as Q
from pathlib import Path
from math import comb,factorial
import json
from decimal import Decimal,localcontext,ROUND_CEILING

def plus(p,v):
    return [(p[j] if j<len(p) else 0)+(v[j] if j<len(v) else 0) for j in range(max(len(p),len(v)))]
def sc(p,c):return [x*c for x in p]
def der(p,l):return [p[j]*(factorial(j)//factorial(j-l)) for j in range(l,len(p))] or [Q(0)]
def conv(p,v,l):
    if l==0:
        out=[Q(0)]*(len(p)+len(v))
        for i,pi in enumerate(p):
            for j,vj in enumerate(v):
                out[i+j+1]+=pi*vj/Q((i+j+1)*comb(i+j,i))
        return out
    if l==1:return sc(plus(sc(p,v[0]),sc(v,p[0])),Q(1,2))
    if l%2:return [Q(0)]
    A=[Q(0)]
    for j in range(l):
        d1,d2=der(p,j),der(v,l-1-j)
        A=plus(A,sc(plus(sc(d1,d2[0]),sc(d2,-d1[0])),(-1)**(l-1-j)*comb(l-1,j)))
    return sc(A,BERN[l]/factorial(l))
BERN={2:Q(1,6),4:Q(-1,30),6:Q(1,42),8:Q(-1,30),10:Q(5,66)}
class I:
    """Outward dyadic endpoint intervals, denominator fixed to avoid oversized rationals."""
    S=1<<224
    def __init__(self,a=0,b=None):
        if isinstance(a,I):self.l,self.u=a.l,a.u;return
        if b is None:b=a
        self.l=(Q(a)*self.S).__floor__();self.u=(Q(b)*self.S).__ceil__()
    @classmethod
    def raw(cls,x,y):
        a=object.__new__(cls);a.l=x;a.u=y
        return a
    def __add__(self,b):
        b=I(b);return I.raw(self.l+b.l,self.u+b.u)
    __radd__=__add__
    def __neg__(self):return I.raw(-self.u,-self.l)
    def __sub__(self,b):return self+-I(b)
    def __rsub__(self,b):return I(b)+-self
    def __mul__(self,b):
        b=I(b);pr=(self.l*b.l,self.l*b.u,self.u*b.l,self.u*b.u)
        return I.raw(min(pr)//self.S,-((-max(pr))//self.S))
    __rmul__=__mul__
    def mag(self):return Q(max(abs(self.l),abs(self.u)),self.S)
def mult(a,b,m):
    return [sum((a[i]*b[k-i] for i in range(k+1) if i<len(a) and k-i<len(b)),I()) for k in range(m+1)]
def power(a,p,m):
    v=[I(1)]+[I()]*m
    for _ in range(p):v=mult(v,a,m)
    return v
def zshift_exp(p,j):
    out=[Q(0)]
    for l in range(j+1):out=plus(out,sc(der(p,l),Q(2**(j-l),factorial(l)*factorial(j-l))))
    return out
def polynorm(p,B):return sum(abs(v)*B**j for j,v in enumerate(p))
def up(x):
    with localcontext() as c:
        c.prec=9;c.rounding=ROUND_CEILING
        return str(Decimal(x.numerator)/Decimal(x.denominator))
def run():
    data=json.loads((Path(__file__).parent/'profile8.json').read_text())
    P=[list(map(Q,p)) for p in data['coefficients']]
    B=Q(9,8);order=len(P)-1;mmax=order+1
    e2=sum(Q(2**j,factorial(j)) for j in range(110))
    e2hi=e2+Q(2**110,factorial(110))/(1-Q(2,111))
    c=I((e2-3)/2,(e2hi-3)/2)
    q=[I(1),I(-1)]
    for n in range(2,mmax+1):
        logq=I(0)
        for j in range(1,n):
            logq+=power([I()]+q[1:],j,n-1)[-1]*Q((-1)**(j-1),j)
        q.append(-c*logq)
    inv=[I(1)]
    for n in range(1,mmax+1):inv.append(-sum(q[i]*inv[n-i] for i in range(1,n+1)))
    C=[[Q(0)] for _ in range(mmax)]
    for i,p in enumerate(P):
        for j,v in enumerate(P):
            for l in range(mmax-i-j):
                C[i+j+l]=plus(C[i+j+l],conv(p,v,l))
    bounds={}
    for m in range(1,mmax+1):
        rhs=[Q(0)]
        for i,p in enumerate(P[:m+1]):rhs=plus(rhs,zshift_exp(p,m-i))
        rhs=plus(rhs,sc(C[m-1],4))
        for i,v in enumerate(C[:m]):rhs=plus(rhs,sc(zshift_exp(v,m-1-i),-2))
        tgt=[I() for _ in range(max(len(rhs),len(P[-1])+m))]
        for i,p in enumerate(P[:m+1]):
            d=m-i;ip=power(inv,i+2,d)
            ex=[sc(power([I()]+inv[1:],l,d),Q(2**l,factorial(l))) for l in range(d+1)]
            for j,pj in enumerate(p):
                for l in range(d+1):
                    tgt[j+l]+=sum(ip[b]*ex[l][d-b] for b in range(d+1))*pj
                ip=mult(ip,inv,d)
        residual=plus(tgt,sc(rhs,-1))
        bounds[m]=up(sum(I(x).mag()*B**j for j,x in enumerate(residual)))
    # u1(z)=4+(5-beta)z+two primitives of u1'' in the origin coordinate.
    # Truncation in powers of z-1 at degree D-2; compare rational stored coefficients.
    d=len(P[1])-1
    gx=[Q(-96*(-2)**j,factorial(j+5)) for j in range(d-1)]
    shift0=[sum(gx[i]*comb(i,j)*(-1)**(i-j) for i in range(j,len(gx))) for j in range(len(gx))]
    exactpoly=[I(4),I(8-e2hi,8-e2)]+[I(v/Q((j+1)*(j+2))) for j,v in enumerate(shift0)]
    delta=[e-I(a) for e,a in zip(exactpoly,P[1])]
    # For real z in [0,2], |1-z|<=1. The g'' Taylor remainder is geometric.
    unused=d-1
    gpp_tail=Q(96*2**unused,factorial(unused+5))/(1-Q(2,unused+6))
    errs=[]
    for l in range(3):
        diff=sum(v.mag()*Q(factorial(j),factorial(j-l))*2**(j-l) for j,v in enumerate(delta) if j>=l)
        errs.append(up(diff+gpp_tail*Q(2**(2-l),factorial(2-l))))
    radii=[Q(9,8),Q(3,2),Q(2),Q(9,4),Q(5,2),Q(3)]
    norms={str(z):[up(polynorm(p,z)) for p in P] for z in radii}
    return {'B':str(B),'clock_c_interval_precision':'224 binary fractional digits','low_h_coeff_norms':bounds,'exact_u1_minus_poly_C0_C1_C2_on_0_2':errs,'coefficient_norms':norms}
if __name__=='__main__':
    result=run()
    print(json.dumps(result,indent=2))
    (Path(__file__).parent/'verified-low.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')

