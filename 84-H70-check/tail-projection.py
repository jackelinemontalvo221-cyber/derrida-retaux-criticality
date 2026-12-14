"""Certified quadratic projection of the H6 critical recursion."""
from fractions import Fraction as F
from decimal import Decimal, localcontext
from math import comb, factorial
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
SCALE = 10**45

def floorq(x):
    return F(x.numerator*SCALE//x.denominator,SCALE)

def ceilq(x):
    return -floorq(-x)

class I:
    def __init__(self, l, h=None):
        if isinstance(l, I):
            self.l,self.h=l.l,l.h
            return
        self.l,self.h=floorq(F(l)),ceilq(F(l if h is None else h))
    def __add__(self,b):
        b=I(b)
        return I(self.l+b.l,self.h+b.h)
    __radd__=__add__
    def __neg__(self):
        return I(-self.h,-self.l)
    def __sub__(self,b):
        return self+(-I(b))
    def __rsub__(self,b):
        return I(b)+(-self)
    def __mul__(self,b):
        b=I(b)
        a=[x*y for x in (self.l,self.h) for y in (b.l,b.h)]
        return I(min(a),max(a))
    __rmul__=__mul__
    def inv(self):
        assert self.l*self.h>0
        return I(1/self.h,1/self.l)
    def __truediv__(self,b):
        return self*I(b).inv()
    def __rtruediv__(self,b):
        return self.inv()*b
    def __pow__(self,n):
        u=I(1)
        for _ in range(n): u=u*self
        return u

class Jet:
    def __init__(self,v,d=0,e=0):
        if isinstance(v,Jet):
            self.v,self.d,self.e=v.v,v.d,v.e
        else:
            self.v,self.d,self.e=I(v),I(d),I(e)
    def __add__(self,b):
        b=Jet(b)
        return Jet(self.v+b.v,self.d+b.d,self.e+b.e)
    __radd__=__add__
    def __neg__(self):
        return Jet(-self.v,-self.d,-self.e)
    def __sub__(self,b):
        return self+(-Jet(b))
    def __rsub__(self,b):
        return Jet(b)+(-self)
    def __mul__(self,b):
        b=Jet(b)
        return Jet(self.v*b.v,self.v*b.d+self.d*b.v,self.v*b.e+self.d*b.d+self.e*b.v)
    __rmul__=__mul__
    def __truediv__(self,b):
        b=Jet(b)
        p=self.v/b.v
        q=(self.d-p*b.d)/b.v
        return Jet(p,q,(self.e-q*b.d-p*b.e)/b.v)
    def __rtruediv__(self,b):
        return Jet(b)/self
    def __pow__(self,n):
        u=Jet(1)
        for _ in range(n): u=u*self
        return u

def bounds(a,s):
    g=1-a*a/(2-2*a+a*a)
    u=a*s
    th=g*a*(F(1,2)+u)
    t=1-th
    w=2*(1-a)/(2-a)
    D=1-w*a*(1+u)
    dm=g*(F(1,2)+u)/t
    h=a*(dm-F(1,2))
    x=a/(1-a)
    T0=t*t*(1+x)
    T1=-2*th*t*(1+x)+t*t*x
    T2=2*th*th*(1+x)-4*th*t*x
    co2=g*T0-1
    co1=g*(2*h*T0+T1)
    co0=g*(h*h*T0+h*T1+((2-a)*T1+T2)/4)
    nonlin=a*a*t**3/(2*(2-a)*D)
    vW=1+t*(1-a)+t*t*(1-a)*(2-a)/4
    v2W=1+t*(2-a)+t*t*(6-6*a+a*a)/4
    source=a*g*g/(t*t)*(u*u-F(1,4))*vW +g/(2*t*t)*th*th*v2W
    base=dm-F(1,2)-g*(1+h)**2*u+source
    # -log(t): Taylor coefficients of orders zero and one cancel
    base2=base.e+F(3,4)*(-t.e/t.v+t.d*t.d/(2*t.v*t.v))
    return base2,co0.e,co1.e,co2.e,nonlin.e

def moment_file(n):
    return json.loads((HERE/f"critical-moments-{n}.json").read_bytes())

def norm_bootstrap():
    f=moment_file(1000)
    a0=F(f['a'][0],f['scale'])
    y=F(1277330441,10**12)/a0
    assert y<=F(635,1000) and 1/F(f['a'][1],f['scale'])>=496
    for n in range(1000,5000):
        a=1/(496+F(496,1000)*(n-1000))
        coef=max(0,F(56,100)+(F(-456,1000)+(103*y+31)*a)*y)
        y=ceilq(y+a*coef/(1-F(504,1000)*a))
        assert y<F(3,2)
    a=1/(496+F(496,1000)*4000)
    assert F(56,100)+(F(-456,1000)+(103*F(3,2)+31)*a)*F(3,2)<0

def decimal_fun(x,func):
    with localcontext() as c:
        c.prec=65
        y=getattr(Decimal(x.numerator)/Decimal(x.denominator),func)()
        return I(F(y)-F(1,10**56),F(y)+F(1,10**56))

def getJ(n):
    data=moment_file(n)
    s=data['scale']
    iv=lambda bounds:I(*[F(x,s) for x in bounds])
    a=iv(data['a'])
    mu=1/a
    G=iv(data['f'][0])
    B=a*G
    # Positive factorial moments of X, via moments of X-1.
    poly=[1]
    p=[I(1)]
    for j in range(1,5):
        poly=[(poly[k]*(2-j) if k<len(poly) else 0)+(poly[k-1] if k else 0)
              for k in range(len(poly)+1)]
        p.append(sum(iv(data['f'][i])*coef for i,coef in enumerate(poly))/(factorial(j)*B))
    dif=[p[j]-mu*(mu-1)**(j-1) for j in range(1,5)]
    k0=a*a*dif[1]
    k1=a*a*dif[2]-2*a*(1-a)*dif[1]
    k2=a*a*dif[3]-2*a*(1-a)*dif[2]+(1-a)**2*dif[1]
    z=((1-a/2)**2*k0+(a-a*a/4)*k1+a*a*k2/2)/a
    l=I(decimal_fun(2*mu.l,"ln").l,decimal_fun(2*mu.h,"ln").h)
    return mu+z+F(3,4)*l-F(n,2),a

def zinf():
    # midpoint quadrature for exp(-y)/(2+y) up to 32. |f''|<=5/4.
    N=4096
    h=F(32,N)
    rat=decimal_fun(-h,"exp")
    term=decimal_fun(-h/2,"exp")
    val=I(0)
    for i in range(N):
        val+=term/(2+(F(i)+F(1,2))*h)
        term=term*rat
    val=val*h
    err=F(32)*h*h*F(5,4)/24
    return -F(5,8)-(val+I(-err,err+decimal_fun(F(-32),"exp").h/34))/4

def run(n):
    norm_bootstrap()
    j,am=getJ(n)
    z=zinf()
    ahigh=am.h
    a=Jet(I(0,ahigh),1)
    lows=[]; highs=[]
    for i in range(32):
        s=Jet(I(F(-3,2)+F(3*i,32),F(-3,2)+F(3*(i+1),32)))
        base,d0,d1,d2,nonlin=bounds(a,s)
        e=base+d0*I(-1,1)+d1*I(F(-3,2),F(3,2))+d2*I(-3,3)+nonlin*I(0,1)
        lows.append(e.l); highs.append(e.h)
    lo,hi=min(lows),max(highs)
    ma=ahigh**2+ahigh/F(496,1000)
    ci=j-z+I(min(0,lo)*ma,max(0,hi)*ma)
    fmt=lambda x:[str(F((x.l*10**12).__floor__(),10**12)),str(F((x.h*10**12).__ceil__(),10**12))]
    data={"n":n,"joint_clock":fmt(j),"projection_limit":fmt(z),
          "increment_divided_by_a_squared":fmt(I(lo,hi)),"C_mu":fmt(ci)}
    print(json.dumps(data,indent=2))
    (HERE/f"tail-projection-{n}.json").write_text(json.dumps(data,indent=2)+"\n")

if __name__=="__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 8192)
